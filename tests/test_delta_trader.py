import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from data.delta_client import DeltaClientError
from data.delta_settings import load_settings
from data.delta_trader import DeltaTestnetTrader, TradeRefused


class Resp:
    def __init__(self, result, status=200):
        self.status_code, self._r = status, result
        self.headers = {}

    def json(self):
        return {"success": self.status_code < 400, "result": self._r, "error": None if self.status_code < 400 else "bad"}


class FakeSession:
    def __init__(self, positions=(), orders=(), ltp=100.0):
        self.calls, self.positions, self.orders, self.ltp = [], list(positions), list(orders), ltp

    def get(self, url, params=None, headers=None, timeout=None):                       # public ticker (DeltaClient)
        return Resp({"symbol": "BTCUSD", "close": self.ltp, "mark_price": self.ltp, "funding_rate": 0, "oi_contracts": 1, "oi": 1,
                     "oi_value_usd": 1, "spot_price": self.ltp, "quotes": {"best_bid": self.ltp - .05, "best_ask": self.ltp + .05},
                     "timestamp": 1_700_000_000_000_000})

    def request(self, method, url, params=None, data=None, headers=None, timeout=None):
        self.calls.append((method, url, params, data, headers))
        if url.endswith("/positions"):
            return Resp(self.positions)
        if url.endswith("/orders") and method == "GET":
            return Resp(self.orders)
        return Resp({"id": 42})


def plan(side="LONG", **kw):
    d = dict(side=side, strategy="t", time=0, entry=100.0, sl=99.0 if side == "LONG" else 101.0,
             tp1=102.0 if side == "LONG" else 98.0, contracts=3, leverage=2.0)
    d.update(kw)
    return SimpleNamespace(**d)


def trader(sess, env="testnet", tmp_path=None):
    s = load_settings(environment=env)
    return DeltaTestnetTrader(s, session=sess, api_key="k", api_secret="sec",
                              clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc), audit_path=tmp_path / "a.jsonl")


def test_production_is_refused(tmp_path):
    with pytest.raises(TradeRefused):
        trader(FakeSession(), "production", tmp_path)


def test_requires_manual_confirmation(tmp_path):
    sess = FakeSession()
    with pytest.raises(TradeRefused):
        trader(sess, tmp_path=tmp_path).place_bracket(plan())
    assert sess.calls == []


def test_places_bracket_order_signed_and_audited(tmp_path):
    sess = FakeSession()
    res = trader(sess, tmp_path=tmp_path).place_bracket(plan(), confirmed=True)
    assert res == {"id": 42}
    method, url, _, data, headers = sess.calls[-1]
    body = json.loads(data)
    assert (method, body["side"], body["size"], body["order_type"]) == ("POST", "buy", 3, "market_order")
    assert body["bracket_stop_loss_price"] == "99.0" and body["bracket_take_profit_price"] == "102.0"
    assert "testnet.deltaex.org" in url and len(headers["signature"]) == 64 and headers["api-key"] == "k"
    assert (tmp_path / "a.jsonl").read_text().count("place_bracket") == 1


@pytest.mark.parametrize("kw", [dict(positions=[{"size": 1}]), dict(orders=[{"id": 1}])])
def test_one_position_at_a_time(tmp_path, kw):
    sess = FakeSession(**kw)
    with pytest.raises(TradeRefused):
        trader(sess, tmp_path=tmp_path).place_bracket(plan(), confirmed=True)
    assert not any(c[0] == "POST" for c in sess.calls)


def test_leverage_cap_bad_stop_and_price_drift(tmp_path):
    t = trader(FakeSession(), tmp_path=tmp_path)
    for bad in (plan(leverage=10), plan(sl=101.0), plan(contracts=0)):
        with pytest.raises(TradeRefused):
            t.place_bracket(bad, confirmed=True)
    with pytest.raises(TradeRefused, match="moved"):
        trader(FakeSession(ltp=105.0), tmp_path=tmp_path).place_bracket(plan(), confirmed=True)


def test_missing_keys_and_close(tmp_path):
    s = load_settings(environment="testnet")
    t = DeltaTestnetTrader(s, session=FakeSession(), api_key="", api_secret="", audit_path=tmp_path / "a.jsonl")
    with pytest.raises(DeltaClientError):
        t.place_bracket(plan(), confirmed=True)
    sess = FakeSession(positions=[{"size": -2}])
    trader(sess, tmp_path=tmp_path).close_position(confirmed=True)
    body = json.loads(sess.calls[-1][3])
    assert body["side"] == "buy" and body["size"] == 2 and body["reduce_only"] is True
    with pytest.raises(TradeRefused):
        trader(sess, tmp_path=tmp_path).close_position()


# ---- live (production) gates ----
def _live(tmp_path, monkeypatch, flag="1", cap=None):
    monkeypatch.setenv("TRADEDESK_LIVE_ORDERS", flag)
    if cap:
        monkeypatch.setenv("TRADEDESK_LIVE_MAX_CONTRACTS", cap)
    return trader(FakeSession(), "production", tmp_path)


def test_production_needs_live_flag(tmp_path, monkeypatch):
    for flag in ("0", ""):
        with pytest.raises(TradeRefused):
            _live(tmp_path, monkeypatch, flag)


def test_live_contract_cap(tmp_path, monkeypatch):
    t = _live(tmp_path, monkeypatch)
    assert t.live
    with pytest.raises(TradeRefused, match="live cap"):
        t.place_bracket(plan(contracts=3), confirmed=True)


def test_live_kill_switch(tmp_path, monkeypatch):
    t = _live(tmp_path, monkeypatch, cap="5")
    kill = t.s.path("data/crypto/KILL")
    kill.parent.mkdir(parents=True, exist_ok=True)
    kill.write_text("x")
    try:
        with pytest.raises(TradeRefused, match="kill switch"):
            t.place_bracket(plan(contracts=1), confirmed=True)
    finally:
        kill.unlink()
