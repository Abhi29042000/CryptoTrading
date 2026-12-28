"""The SETUP FORMING text explains what the engine calculated. Its numbers must agree with the real confirmation rules,
and it must never hand out an entry or a target."""
import pandas as pd
import pytest

from alerts.format import AlertContext, format_setup_forming
from data import delta_settings as ds
from strategy import crypto_engine as ce
from strategy import engine
from strategy.crypto_engine import SignalOutcome

S = ds.load_settings()
T = pd.Timestamp("2026-01-01 00:00", tz="UTC")


def _ctx(rows):
    idx = pd.date_range("2026-01-01", periods=len(rows), freq="15min", tz="UTC")
    d = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    d["atr"], d["vwap"], d["ema20"], d["adx"], d["vwap_crosses"] = 10.0, 95.0, 95.0, 28.4, 3
    d.attrs["atr_clamp"] = (1.0, 3.0)
    return d


def _trigger(side):
    long = side == "LONG"
    return engine.Position(side, T, 100.0, 90.0 if long else 110.0, 130.0 if long else 70.0, 130.0 if long else 70.0, 3.0,
                           3.5 if long else -3.5, "momentum", reasons=["6-bar thrust up", "volume above average"], trail=10.0)


def _confirms(side, close):
    """Does a next candle closing at `close` pass the REAL confirmation rules?"""
    if side == "LONG":
        rows = [(98, 101, 97, 100), (100.0, max(100.0, close) + 0.5, 99.5, close)]
    else:
        rows = [(102, 103, 99, 100), (100.0, 100.5, min(100.0, close) - 0.5, close)]
    pos, _why = ce._confirm(_ctx(rows), _trigger(side), 1, S)
    return pos is not None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_limit_is_exactly_where_confirmation_flips(side):
    limit = ce._explain_forming(_ctx([(98, 101, 97, 100)]), _trigger(side), 0, S)["limit"]
    good, bad = (limit - 0.4, limit + 0.4) if side == "LONG" else (limit + 0.4, limit - 0.4)
    assert _confirms(side, limit) is True          # "at or below / at or above" - the boundary itself passes
    assert _confirms(side, good) is True
    assert _confirms(side, bad) is False


def test_explain_numbers():
    x = ce._explain_forming(_ctx([(98, 101, 97, 100)]), _trigger("LONG"), 0, S)
    assert x["stop"] == 90 and x["trigger_close"] == 100 and x["vwap"] == 95 and x["ema20"] == 95
    assert x["limit"] == pytest.approx(106.0)                      # tighter of: stop+3 ATR = 120, and the 1.5R limit = 106
    assert x["adx"] == 28.4 and x["crosses"] == 3 and x["adx_min"] == S.strategy.chop.adx_min
    s = ce._explain_forming(_ctx([(98, 101, 97, 100)]), _trigger("SHORT"), 0, S)
    assert s["limit"] == pytest.approx(94.0)


def _text(side="LONG"):
    x = ce._explain_forming(_ctx([(98, 101, 97, 100)]), _trigger(side), 0, S)
    o = SignalOutcome("forming", "momentum", side, trigger_time=T, next_close=T + pd.Timedelta(minutes=30), explain=x)
    return format_setup_forming(o, AlertContext("BTCUSD", "15m", "Asia/Kolkata"))


def test_forming_text_shows_why_and_the_checks():
    t = _text("LONG")
    assert "Why it triggered: 6-bar thrust up; volume above average (score +3.5)." in t
    assert "close bullish and above the trigger close 100" in t
    assert "stay above VWAP 95 and EMA20 95" in t and "never trade down to 90" in t and "at or below 106" in t
    assert "ADX 28.4 (needs" in t and "3 VWAP crosses today" in t
    s = _text("SHORT")
    assert "close bearish and below the trigger close 100" in s and "stay below" in s and "never trade up to 110" in s
    assert "at or above 94" in s


def test_forming_text_never_gives_a_target_or_calls_itself_tradeable():
    for side in ("LONG", "SHORT"):
        t = _text(side)
        assert "130" not in t                                       # the trigger's target (long); the short's is 70
        assert side == "LONG" or " 70" not in t
        assert "TP" not in t and "Entry" not in t and "Size" not in t
        assert " | LONG" not in t and " | SHORT" not in t          # only CONFIRMED uses these
        assert "no entry, stop or target exists until the candle confirms" in t


def test_text_unchanged_without_explain():
    o = SignalOutcome("forming", "momentum", "LONG", trigger_time=T, next_close=T + pd.Timedelta(minutes=30))
    t = format_setup_forming(o, AlertContext("BTCUSD", "15m", "UTC"))
    assert t.count("\n") == 2 and "Why it triggered" not in t


def test_forming_text_gives_the_trigger_candles_close_time_not_its_open_time():
    o = SignalOutcome("forming", "momentum", "LONG", trigger_time=T, next_close=T + pd.Timedelta(minutes=30))   # opened 00:00 UTC
    t = format_setup_forming(o, AlertContext("BTCUSD", "15m", "UTC"))
    assert "Trigger candle closed 00:15 UTC" in t and "about 00:30 UTC" in t
