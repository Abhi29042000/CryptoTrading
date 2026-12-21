"""Delta client: pagination, timestamp boundaries, retry/backoff, read-only guarantee. All HTTP is mocked."""
import logging

import pandas as pd
import pytest

from data import delta_client as dc
from data import retry as retry_mod
from data.delta_settings import load_settings
from tests.delta_fakes import FakeResp, FakeSession, NOW, NOW_TS, candle_rows, candle_server, ok, ticker_payload

S = load_settings()
RES = 900


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(retry_mod, "_sleep", waits.append)
    return waits


def client(session: FakeSession, **kw) -> dc.DeltaClient:
    return dc.DeltaClient(S, session=session, api_key="", api_secret="", clock=lambda: NOW, **kw)


# ------------------------------------------------------------------ pagination
def test_pagination_splits_into_chunks_of_at_most_2000_and_merges():
    sess = FakeSession({"/history/candles": candle_server()})
    start = NOW_TS - NOW_TS % RES - 4499 * RES                      # 4500 slots -> 3 requests (2000 + 2000 + 500)
    df = client(sess).ohlcv("15m", start=start)
    calls = sess.calls
    assert len(calls) == 3
    for c in calls:
        p = c["params"]
        assert (p["end"] - p["start"]) // RES + 1 <= S.exchange.max_candles_per_request
    # chunks are contiguous: no gap and no overlap between consecutive requests
    assert [calls[i + 1]["params"]["start"] - calls[i]["params"]["end"] for i in range(2)] == [RES, RES]
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert len(df) == 4499                                           # 4500 slots minus the forming 05:30 candle
    assert df.index[0] == pd.Timestamp(start, unit="s", tz="UTC")


def test_pagination_dedupes_rows_returned_by_two_pages():
    def overlapping(p):                                               # server repeats the boundary candle on every page
        rows = candle_rows(int(p["start"]), int(p["end"]), RES)
        return ok(rows + rows[:1])
    start = NOW_TS - NOW_TS % RES - 2500 * RES
    df = client(FakeSession({"/history/candles": overlapping})).ohlcv("15m", start=start)
    assert df.index.is_unique and len(df) == 2500


# ------------------------------------------------------------------ timestamp boundaries
def test_time_is_open_time_utc_and_forming_candle_is_dropped():
    sess = FakeSession({"/history/candles": candle_server()})
    df = client(sess).ohlcv("15m", bars=10)
    assert str(df.index.tz) == "UTC" and df.index.name == "time"
    assert df.index[-1] == pd.Timestamp("2026-12-21 05:15:00", tz="UTC")    # 05:30 candle closes 05:45 > now 05:44:58
    assert df.index[-1] + pd.Timedelta(minutes=15) <= pd.Timestamp(NOW)     # every kept candle has fully closed
    assert list(df.columns) == dc.OHLCV and len(df) == 10


def test_candle_is_kept_the_moment_it_closes():
    later = pd.Timestamp("2026-12-21 05:45:00", tz="UTC").to_pydatetime()      # exactly open+resolution
    sess = FakeSession({"/history/candles": lambda p: ok(candle_rows(int(p["start"]), int(p["end"]), RES, now_ts=int(later.timestamp())))})
    df = dc.DeltaClient(S, session=sess, api_key="", api_secret="", clock=lambda: later).ohlcv("15m", bars=3)
    assert df.index[-1] == pd.Timestamp("2026-12-21 05:30:00", tz="UTC")


def test_end_is_clamped_to_now_so_no_future_placeholders_are_requested():
    sess = FakeSession({"/history/candles": candle_server()})
    client(sess).ohlcv("15m", bars=5, end=NOW_TS + 10 * 86400)
    assert all(c["params"]["end"] <= NOW_TS for c in sess.calls)


def test_start_and_end_are_inclusive_on_open_time():
    sess = FakeSession({"/history/candles": candle_server()})
    t0 = 1797825600                                                  # 15m aligned
    rows = client(sess).candles_raw("BTCUSD", "15m", t0, t0)
    assert [r["time"] for r in rows] == [t0]
    rows = client(sess).candles_raw("BTCUSD", "15m", t0, t0 + RES)
    assert [r["time"] for r in rows] == [t0, t0 + RES]


def test_unaligned_start_is_floored_to_candle_open():
    sess = FakeSession({"/history/candles": candle_server()})
    client(sess).candles_raw("BTCUSD", "15m", 1797825600 + 400, 1797825600 + 2000)
    assert sess.calls[0]["params"]["start"] == 1797825600


def test_null_volume_and_unknown_resolution():
    df = dc.DeltaClient.normalise([dict(time=1797825600, open=1, high=2, low=0.5, close=1.5, volume=None)], RES, None)
    assert df.volume.iloc[0] == 0.0
    with pytest.raises(ValueError):
        S.resolution_seconds("7m")


# ------------------------------------------------------------------ other public endpoints
def test_ticker_parses_funding_oi_and_microsecond_timestamp():
    t = client(FakeSession({"/tickers/BTCUSD": ok(ticker_payload())})).ticker()
    assert t.funding_rate_pct == pytest.approx(0.0055) and t.oi_contracts == 936361 and t.mark_price == pytest.approx(45581.6)
    assert t.exchange_time == pd.Timestamp(1797831895861325, unit="us", tz="UTC").to_pydatetime()
    assert t.best_bid == 45579.5


def test_orderbook_frames():
    ob = client(FakeSession({"/l2orderbook/BTCUSD": ok({"buy": [{"price": "45538.5", "size": 5}], "sell": [{"price": "45539", "size": 3}]})})).orderbook()
    assert ob["bids"].price.iloc[0] == 45538.5 and ob["asks"]["size"].iloc[0] == 3


# ------------------------------------------------------------------ retry / backoff / errors
def test_retries_5xx_then_succeeds(no_sleep):
    sess = FakeSession({"/tickers/BTCUSD": [FakeResp(503), FakeResp(502), ok(ticker_payload())]})
    assert client(sess).ticker().ltp == 45580.0 and len(sess.calls) == 3
    assert len([w for w in no_sleep if w > 0.5]) == 2            # exponential backoff waits (pacing sleeps are tiny)


def test_429_waits_for_rate_limit_reset_header(no_sleep):
    sess = FakeSession({"/tickers/BTCUSD": [FakeResp(429, headers={"X-RATE-LIMIT-RESET": "4000"}), ok(ticker_payload())]})
    client(sess).ticker()
    assert 4.0 in no_sleep


def test_4xx_is_not_retried():
    sess = FakeSession({"/tickers/BTCUSD": [FakeResp(400, {"success": False, "error": "bad symbol"})]})
    with pytest.raises(dc.DeltaClientError):
        client(sess).ticker()
    assert len(sess.calls) == 1


def test_gives_up_after_configured_attempts():
    sess = FakeSession({"/tickers/BTCUSD": [FakeResp(500)] * 10})
    with pytest.raises(dc.DeltaServerError):
        client(sess).ticker()
    assert len(sess.calls) == S.http.retry_attempts


# ------------------------------------------------------------------ read-only + secrets
def test_only_get_is_allowed():
    c = client(FakeSession())
    for verb in ("POST", "PUT", "DELETE", "PATCH"):
        with pytest.raises(dc.ReadOnlyViolation):
            c._request(verb, "/orders")


def test_keys_are_never_logged_or_in_repr(caplog):
    secret, key = "S3CRET-VALUE-XYZ", "KEY-VALUE-ABC"
    sess = FakeSession({"/wallet/balances": [FakeResp(500), ok([{"asset": "USD"}])], "/tickers/BTCUSD": ok(ticker_payload())})
    c = dc.DeltaClient(S, session=sess, api_key=key, api_secret=secret, clock=lambda: NOW)
    with caplog.at_level(logging.DEBUG):
        c.balances()
        c.ticker()
    text = caplog.text + repr(c) + str(c)
    assert secret not in text and key not in text
    assert sess.calls[0]["headers"]["api-key"] == key and "signature" in sess.calls[0]["headers"]
    assert "api-key" not in sess.calls[-1]["headers"]               # public calls are unsigned


def test_signed_call_without_keys_fails_clearly():
    with pytest.raises(dc.DeltaClientError):
        client(FakeSession()).balances()


# ------------------------------------------------------------------ market loader, cache, freshness banner
def _market_session():
    return FakeSession({"candles:BTCUSD": candle_server(), "candles:OI:": candle_server(base=900.0),
                        "candles:FUNDING:": lambda p: ok(candle_rows(int(p["start"]), int(p["end"]), 3600, base=0.01))})


def test_load_market_caches_then_serves_cache_on_failure(tmp_path):
    c = client(_market_session())
    m = dc.load_market(c, "15m", bars=200, cache_dir=tmp_path)
    assert m.source == "live" and len(m.df) == 200
    assert {"oi", "funding_pct"} <= set(m.df.columns) and m.fetched_at == NOW
    broken = FakeSession({"candles:": FakeResp(500)})
    m2 = dc.load_market(client(broken), "15m", bars=200, cache_dir=tmp_path)
    assert m2.source == "cache" and m2.warning and len(m2.df) == 200


def test_freshness_banner():
    df = dc.DeltaClient.normalise(candle_rows(1797825600, 1797830100, RES), RES, None)
    fresh = dc.MarketLoad(df, NOW, "live", "15m")
    assert dc.freshness_banner(fresh, NOW) is None
    old = dc.MarketLoad(df, NOW - pd.Timedelta(hours=3), "live", "15m")
    assert "fetched" in dc.freshness_banner(old, NOW)
    lagging = dc.freshness_banner(fresh, NOW + pd.Timedelta(hours=3))
    assert lagging and "last closed candle" in lagging


# ------------------------------------------------------------------ live updates: forming candle, staleness, polling
def test_forming_candle_is_returned_for_drawing_but_not_in_the_closed_frame():
    c = client(FakeSession({"/history/candles": candle_server()}))
    f = c.forming_candle("15m")
    assert f.name == pd.Timestamp("2026-12-21 05:30:00", tz="UTC") and f.high >= f.low
    assert f.name not in c.ohlcv("15m", bars=5).index          # the signal frame never contains it


def test_forming_candle_none_when_exchange_has_no_current_bar():
    assert client(FakeSession({"/history/candles": lambda p: ok([])})).forming_candle("15m") is None


def test_stale_when_last_candle_open_is_older_than_two_timeframes():
    df = dc.DeltaClient.normalise(candle_rows(1797825600, 1797830100, RES), RES, None)       # last open 05:15
    load = dc.MarketLoad(df, NOW, "live", "15m")
    assert dc.freshness_banner(load, NOW) is None                                              # 29m58s old: normal for a closed bar
    assert dc.freshness_banner(load, pd.Timestamp("2026-12-21 05:45:30", tz="UTC").to_pydatetime())   # >30 min: stale
    assert dc.freshness_banner(load, pd.Timestamp("2026-12-21 05:44:00", tz="UTC").to_pydatetime()) is None


def test_poll_interval_is_30_to_60_seconds():
    assert 30 <= S.live.poll_seconds <= 60
    import yaml
    from data import delta_settings as ds
    raw = yaml.safe_load(ds.DEFAULT_YAML.read_text(encoding="utf-8"))
    raw["live"]["poll_seconds"] = 5
    with pytest.raises(ValueError):
        ds.parse(raw)


def test_signals_are_evaluated_once_per_closed_candle_not_on_every_poll():
    import crypto_app
    state: dict = {}
    t1, t2 = pd.Timestamp("2026-12-21 05:15", tz="UTC"), pd.Timestamp("2026-12-21 05:30", tz="UTC")
    assert crypto_app.is_new_bar(state, "k", ("x", t1)) is True       # first poll after the close of the 05:15 bar
    assert crypto_app.is_new_bar(state, "k", ("x", t1)) is False      # 30 s later: same last closed bar -> no re-evaluation
    assert crypto_app.is_new_bar(state, "k", ("x", t2)) is True       # next bar closed
