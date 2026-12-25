import pandas as pd

from data.delta_settings import load_settings
from strategy import crypto_sim as sim
from strategy import risk_crypto as rc
from strategy.engine import Position

S = load_settings(environment="production")


def _plan(trail):
    pos = Position("LONG", pd.Timestamp("2026-01-01", tz="UTC"), 100.0, 98.0, 110.0, 110.0, 5.0, 3.5, "momentum", reasons=["t"], trail=trail)
    p = rc.plan_trade(pos, 100_000, 2, S)
    assert p, getattr(p, "reason", "")
    return p


def _bars(rows):
    idx = pd.date_range("2026-01-01 00:15", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_plan_carries_trail_distance():
    assert _plan(1.0).trail_distance == 1.0
    assert _plan(0.0).trail_distance == 0.0


def test_trailing_stop_ratchets_and_exits_in_profit():
    bars = _bars([(100, 101, 99.5, 100.5), (100.5, 104, 100.2, 103.8), (103.8, 104, 102.0, 102.5), (102.5, 103, 102, 102.8)])
    t = sim.simulate_trade(_plan(1.0), bars, S, final=True)
    assert t.status == "closed" and t.exit_reason == "TRAIL"
    assert t.exit_index == 2 and t.gross_pnl > 0           # stop ratcheted to ~103 on bar 1, hit on bar 2


def test_trailing_never_loosens_and_initial_stop_still_works():
    bars = _bars([(100, 100.5, 97.5, 98.0), (98, 98.5, 97, 97.5)])
    t = sim.simulate_trade(_plan(1.0), bars, S, final=True)
    assert t.exit_reason == "SL" and t.gross_pnl < 0


def test_fixed_stop_plans_unchanged():
    bars = _bars([(100, 111, 99.9, 110.5), (110, 111, 109, 110)])
    t = sim.simulate_trade(_plan(0.0), bars, S, final=True)
    assert t.exit_reason in ("TP2", "BE/SL", "SL")           # old TP1/TP2 path, no TRAIL tag
    assert t.exit_reason != "TRAIL"
