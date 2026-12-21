"""Alert text, live-price validation rules and delivery channels."""
import io
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from alerts import channels, format as fmt
from alerts.validate import chase_limit, validate_setup
from data import delta_settings as ds
from strategy import risk_crypto as rc

S = ds.load_settings()
CANDLE_CLOSE = pd.Timestamp("2026-03-10 10:15", tz="UTC")


def plan(side="LONG", **kw):
    pos = SimpleNamespace(side=side, time=pd.Timestamp("2026-03-10 10:00", tz="UTC"), entry=kw.get("entry", 64_250.0),
                          sl=kw.get("sl", 63_900.0), tp1=kw.get("tp1", 64_900.0), tp2=kw.get("tp2", 65_300.0), rr=1.9, score=4.0,
                          strategy="trend_pullback", reasons=["bullish engulfing at EMA20 + support 64,200", "uptrend", "funding neutral"])
    return rc.plan_trade(pos, 5_000, 2, S)


# ------------------------------------------------------------------ alert text
def test_alert_message_matches_the_requested_format():
    txt = fmt.format_alert(plan(), atr=400.0, symbol="BTCUSD", timeframe="15m", candle_close=CANDLE_CLOSE, usd_inr=88.0,
                           risk_pct=1.0, max_chase_atr=0.3)
    lines = txt.splitlines()
    assert lines[0] == "BTCUSD 15m | LONG (trend_pullback) | candle closed 10:15 UTC"
    assert lines[1] == "Entry 64,250 (limit near; skip if price > 64,370) | SL 63,900 | TP1 64,900 | TP2 65,300"
    assert lines[2].startswith("RR 1.9 | Size 0.") and " BTC " in lines[2] and "| Leverage 2x |" in lines[2]
    assert "Liq ~ " in lines[2] and "Risk 1% ($" in lines[2] and "/ ₹" in lines[2]
    assert lines[3] == "Why: bullish engulfing at EMA20 + support 64,200; uptrend; funding neutral"
    assert lines[4] == "Valid until: next candle close. Place the stop-loss on the exchange."
    assert len(lines) == 5


def test_short_alert_uses_below_for_the_chase_limit():
    p = plan("SHORT", entry=64_250, sl=64_600, tp1=63_600, tp2=63_200)
    txt = fmt.format_alert(p, 400.0, "BTCUSD", "15m", CANDLE_CLOSE, 88.0, 1.0, 0.3)
    assert "skip if price < 64,130" in txt and "SHORT (trend_pullback)" in txt


def test_risk_amount_in_usd_and_inr():
    p = plan()
    txt = fmt.format_alert(p, 400.0, "BTCUSD", "15m", CANDLE_CLOSE, 88.0, 1.0, 0.3)
    assert f"${p.risk_usd:,.2f} / ₹{p.risk_usd * 88:,.0f}" in txt


def test_invalidated_and_heartbeat_and_problem_texts():
    row = dict(side="LONG", strategy="breakout", signal_time="2026-03-10T10:00:00+00:00")
    inv = fmt.format_invalidated(row, "price 1 is already at/below the stop 2", "BTCUSD", "15m")
    assert inv.startswith("INVALIDATED BTCUSD 15m | LONG (breakout)") and "Do not enter" in inv and "already at/below the stop" in inv
    hb = fmt.format_heartbeat("BTCUSD", "15m", 64_000.0, CANDLE_CLOSE, 1, 3, 0, 4)
    assert "no setup in the last 4h" in hb and "worker alive" in hb and "trades today 1/3" in hb
    assert fmt.format_problem("api_failure", "BTCUSD", "15m", "3 consecutive failures").startswith("DATA/API FAILURE")
    assert fmt.format_problem("stale", "BTCUSD", "15m", "x").startswith("STALE DATA")


# ------------------------------------------------------------------ validation against the live price
ARGS = dict(entry=100.0, sl=95.0, tp1=110.0, atr=10.0, max_chase_atr=0.3)       # long chase limit = 103


@pytest.mark.parametrize("price, expect", [(100.0, None), (102.9, None), (103.0, None), (103.1, "ATR above entry"),
                                           (95.0, "at/below the stop"), (94.0, "at/below the stop"),
                                           (110.0, "reached TP1"), (111.0, "reached TP1"), (96.0, None)])
def test_long_validation(price, expect):
    r = validate_setup("LONG", price=price, **ARGS)
    assert (r is None) if expect is None else (expect in r)


@pytest.mark.parametrize("price, expect", [(100.0, None), (97.0, None), (96.9, "ATR below entry"),
                                           (105.0, "at/above the stop"), (90.0, "reached TP1"), (104.0, None)])
def test_short_validation(price, expect):
    r = validate_setup("SHORT", entry=100.0, sl=105.0, tp1=90.0, atr=10.0, max_chase_atr=0.3, price=price)
    assert (r is None) if expect is None else (expect in r)


def test_chase_limit_value_and_bad_side():
    assert chase_limit("LONG", 100, 10, 0.3) == 103 and chase_limit("SHORT", 100, 10, 0.3) == 97
    with pytest.raises(ValueError):
        validate_setup("FLAT", 1, 1, 1, 1, 1, 0.3)


def test_default_chase_limit_is_a_third_of_an_atr_from_config():
    assert S.worker.max_chase_atr == 0.3


# ------------------------------------------------------------------ channels
def notifier(**flags):
    cfg = ds.Alerts(**{"terminal": True, "sound": True, "desktop": True, "telegram": True, "banner_minutes": 60, **flags})
    log = {"out": [], "beep": 0, "desktop": [], "tg": []}
    n = channels.Notifier(cfg, out=log["out"].append, beep=lambda: log.__setitem__("beep", log["beep"] + 1),
                          desktop=lambda t, x: log["desktop"].append((t, x)), telegram=log["tg"].append, telegram_configured=True)
    return n, log


def test_all_channels_receive_an_alert():
    n, log = notifier()
    res = n.send("alert", "hello")
    assert res == {"terminal": True, "sound": True, "desktop": True, "telegram": True}
    assert "hello" in log["out"][0] and log["beep"] == 1 and log["desktop"][0][1] == "hello" and log["tg"] == ["hello"]


def test_each_channel_can_be_switched_off_and_heartbeat_is_quiet():
    n, log = notifier(sound=False, desktop=False, telegram=False)
    assert n.send("alert", "x") == {"terminal": True}
    n, log = notifier()
    res = n.send("heartbeat", "x")
    assert "sound" not in res and "desktop" not in res and log["beep"] == 0 and log["tg"] == ["x"]


def test_telegram_needs_credentials(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    cfg = ds.Alerts(terminal=True, sound=False, desktop=False, telegram=True, banner_minutes=60)
    sent = []
    n = channels.Notifier(cfg, out=lambda t: None, telegram=sent.append)
    assert n.send("alert", "x") == {"terminal": True} and sent == []


def test_a_failing_channel_never_blocks_the_others():
    cfg = ds.Alerts(terminal=True, sound=True, desktop=True, telegram=True, banner_minutes=60)
    out = []

    def boom(*a):
        raise RuntimeError("token=SECRET")

    n = channels.Notifier(cfg, out=out.append, beep=boom, desktop=boom, telegram=boom, telegram_configured=True)
    res = n.send("alert", "x")
    assert res["terminal"] is True and res["sound"] is False and res["desktop"] is False and res["telegram"] is False and out


def test_terminal_print_survives_a_console_that_cannot_encode_the_rupee_sign(monkeypatch):
    buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", buf)
    channels._safe_print("Risk 1% ($50 / ₹4,400)")                        # would raise UnicodeEncodeError with plain print()
    buf.flush()
    assert b"Risk 1%" in buf.buffer.getvalue()
