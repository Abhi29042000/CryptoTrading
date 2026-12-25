import dataclasses

import pandas as pd

from data import delta_settings as ds
from strategy import crypto_engine as ce
from strategy import engine

S = ds.load_settings()


def _ctx(rows):
    """rows: (open, high, low, close) ... ; indicator columns are set by hand so only the confirmation rules are under test."""
    idx = pd.date_range("2026-01-01", periods=len(rows), freq="15min", tz="UTC")
    d = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    d["atr"], d["vwap"], d["ema20"] = 10.0, 95.0, 95.0
    d.attrs["atr_clamp"] = (1.0, 3.0)
    return d


def _trigger(side="LONG"):
    return engine.Position(side, pd.Timestamp("2026-01-01", tz="UTC"), 100.0, 90.0 if side == "LONG" else 110.0,
                           130.0 if side == "LONG" else 70.0, 130.0 if side == "LONG" else 70.0, 3.0, 3.5, "momentum", reasons=["x"], trail=10.0)


def test_confirmed_long_enters_at_confirmation_close_with_same_stop_and_target():
    ctx = _ctx([(98, 101, 97, 100), (100, 106, 99, 105)])
    pos, why = ce._confirm(ctx, _trigger(), 1, S)
    assert pos is not None, why
    assert pos.entry == 105 and pos.sl == 90 and pos.tp1 == 130 and pos.trail == 10.0 and pos.time == ctx.index[1]
    assert abs(pos.rr - 25 / 15) < 0.01 and any("Confirmed" in r for r in pos.reasons)


def test_rejections():
    cases = {
        "bearish": [(98, 101, 97, 100), (104, 105, 99, 100.5)],          # closes down
        "no follow-through": [(98, 101, 97, 100), (99, 101, 98, 99.5)],   # up body but not past trigger close
        "stop touched": [(98, 101, 97, 100), (100, 106, 89, 105)],
        "extended": [(98, 101, 97, 100), (100, 124, 99, 123)],             # 33 from stop > 3 ATR
        "target too close": [(98, 101, 97, 100), (100, 129, 99, 128)],     # only 2 pays < 1.5R (and stretched)
    }
    for name, rows in cases.items():
        pos, why = ce._confirm(_ctx(rows), _trigger(), 1, S)
        assert pos is None and why, name


def test_indicator_must_agree():
    ctx = _ctx([(98, 101, 97, 100), (100, 106, 99, 105)])
    ctx["vwap"] = 110.0                                                    # price below VWAP -> not confirmed for a long
    pos, why = ce._confirm(ctx, _trigger(), 1, S)
    assert pos is None and "VWAP" in why


def test_short_mirror():
    ctx = _ctx([(102, 103, 99, 100), (100, 101, 94, 95)])
    ctx["vwap"], ctx["ema20"] = 105.0, 105.0
    pos, why = ce._confirm(ctx, _trigger("SHORT"), 1, S)
    assert pos is not None, why
    assert pos.side == "SHORT" and pos.entry == 95 and pos.sl == 110


def test_config_default_requires_confirmation_and_can_be_disabled():
    assert S.strategy.require_confirmation is True
    off = dataclasses.replace(S, strategy=dataclasses.replace(S.strategy, require_confirmation=False))
    assert off.strategy.require_confirmation is False
