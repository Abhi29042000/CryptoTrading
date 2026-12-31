"""Stage 3a: the dynamic-exit simulator (crypto_sim.DynamicExits) and the causal exit builder (trend_follow_exits).

Hand-made candles with numbers worked out on paper. Settings are pinned (tests/golden_helpers.pinned_settings), never read from delta.yaml.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import golden_helpers as g
from data.delta_settings import TrendFollow
from strategy import engine, risk_crypto as rc
from strategy.crypto_sim import DynamicExits, simulate_trade
from strategy.trend_follow_exits import exit_arrays

S = g.pinned_settings()
SLIP = S.backtest.slippage_bps / 1e4
ENTRY, STOP = 50_000.0, 49_500.0                      # 500 points of risk


def candles(rows, start="2026-03-01 00:00"):
    idx = pd.date_range(start, periods=len(rows), freq="15min", tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=100.0)


def plan(side="LONG", entry=ENTRY, sl=STOP, tp1=None, tp2=None, capital=5000.0, lev=2.0):
    long = side == "LONG"
    r = abs(entry - sl)
    sgn = 1 if long else -1
    pos = engine.Position(side, pd.Timestamp("2026-03-01", tz="UTC"), entry, sl, tp1 if tp1 else entry + sgn * 1.5 * r,
                          tp2 if tp2 else entry + sgn * 6 * r, 1.5, sgn * 4.0, "trend_follow", 0, ["test"])
    p = rc.plan_trade(pos, capital, lev, S)
    assert isinstance(p, rc.TradePlan), p
    return p


def dyn(path, flags=None, max_bars=288, partial=0.0):
    n = len(path)
    return DynamicExits(np.asarray(path, float), np.asarray(flags if flags is not None else [""] * n, dtype=object), max_bars, partial)


def run(p, rows, path, flags=None, **kw):
    c = candles(rows)
    final = kw.pop("final", True)
    return simulate_trade(p, c, S, final=final, entry_mode=kw.pop("entry_mode", "next_open"),
                          dynamic=dyn(path, flags, **kw)), c


# ------------------------------------------------------------------------------------------ entry and the plain stop
def test_entry_is_the_first_candles_open_plus_slippage_even_if_a_limit_mode_is_passed():
    p = plan()
    for mode in ("next_open", "limit"):
        t, _ = run(p, [(50_040, 50_100, 49_900, 50_050)] * 3, [STOP] * 3, entry_mode=mode, final=False)
        assert t.entry_price == pytest.approx(50_040 * (1 + SLIP)) and t.status == "open"


def test_initial_stop_hit_loses_about_one_r():
    p = plan()
    t, c = run(p, [(50_000, 50_100, 49_900, 50_050), (50_050, 50_100, 49_400, 49_450)], [STOP, STOP])
    assert (t.status, t.exit_reason, t.exit_index, t.exit_time) == ("closed", "SL", 1, c.index[1])
    assert t.legs[-1]["price"] == pytest.approx(STOP * (1 - SLIP))                  # market exit: adverse slippage on the stop price
    assert -1.3 < t.r_multiple < -0.9
    assert t.net_pnl == pytest.approx(t.gross_pnl - t.fees - t.funding)


def test_a_gap_through_the_stop_fills_at_the_open_not_the_stop():
    p = plan()
    t, _ = run(p, [(50_000, 50_100, 49_900, 50_000), (49_200, 49_300, 49_100, 49_250)], [STOP, STOP])
    assert t.exit_reason == "SL" and t.legs[-1]["price"] == pytest.approx(49_200 * (1 - SLIP))
    assert t.r_multiple < -1.5


# ------------------------------------------------------------------------------------------ the trailing stop
def test_trailing_stop_locks_in_profit_and_is_labelled_trail():
    p = plan()
    rows = [(50_000, 50_300, 49_950, 50_250), (50_250, 51_200, 50_200, 51_100), (51_100, 51_300, 50_900, 51_250), (51_250, 51_300, 50_650, 50_700)]
    path = [STOP, 50_000, 50_700, 50_900]                  # ratcheting up; the last candle trades down through 50,900
    t, _ = run(p, rows, path)
    assert (t.exit_reason, t.exit_index) == ("TRAIL", 3)
    assert t.legs[-1]["price"] == pytest.approx(50_900 * (1 - SLIP)) and t.r_multiple > 0.5


def test_stop_beats_a_target_touched_in_the_same_candle():
    p = plan(tp2=50_900)
    t, _ = run(p, [(50_000, 51_000, 49_400, 50_000)], [STOP], final=True)
    assert t.exit_reason == "SL", "pessimistic: if both are touched the stop is assumed first"


def test_far_target_cap_closes_everything_as_a_limit_order():
    p = plan()
    t, _ = run(p, [(50_000, 50_100, 49_900, 50_050), (50_050, p.tp2 + 10, 50_000, p.tp2)], [STOP, STOP])
    assert t.exit_reason == "TP2" and t.legs[-1]["price"] == pytest.approx(p.tp2) and t.r_multiple > 5.0


# ------------------------------------------------------------------------------------------ indicator exits (next open)
@pytest.mark.parametrize("reason", ["ST_FLIP", "EMA_X"])
def test_indicator_exit_seen_at_a_close_executes_at_the_next_open(reason):
    p = plan()
    rows = [(50_000, 50_200, 49_900, 50_100), (50_100, 50_400, 50_050, 50_300), (50_350, 50_360, 50_200, 50_250), (50_240, 50_250, 50_100, 50_150)]
    t, c = run(p, rows, [STOP] * 4, flags=["", reason, "", ""])
    assert (t.exit_reason, t.exit_index, t.exit_time) == (reason, 2, c.index[2])
    px = 50_350 * (1 - SLIP)                                                         # the OPEN of the candle after the flagged close
    assert t.legs[-1]["price"] == pytest.approx(px)
    assert t.gross_pnl == pytest.approx((px - t.entry_price) * p.contracts * p.contract_value)


def test_a_flag_on_the_last_candle_waits_for_the_next_one_when_running_live_and_closes_at_data_end_in_a_backtest():
    p = plan()
    rows = [(50_000, 50_200, 49_900, 50_100), (50_100, 50_400, 50_050, 50_300)]
    live, _ = run(p, rows, [STOP] * 2, flags=["", "ST_FLIP"], final=False)
    assert live.status == "open", "no candle exists yet in which to exit"
    done, _ = run(p, rows, [STOP] * 2, flags=["", "ST_FLIP"], final=True)
    assert done.status == "closed" and done.exit_reason == "DATA_END"


# ------------------------------------------------------------------------------------------ partial take-profit
def test_partial_take_profit_then_breakeven_floor_then_trail():
    p = plan(tp1=50_750)
    assert p.contracts >= 2
    rows = [(50_000, 50_100, 49_950, 50_050), (50_050, 50_800, 50_000, 50_700), (50_700, 50_720, 49_990, 50_050)]
    t, _ = run(p, rows, [STOP, STOP, STOP], partial=0.5)
    assert [l["reason"] for l in t.legs] == ["TP1", "TRAIL"], t.legs
    half = max(1, int(np.floor(p.contracts * 0.5)))
    assert t.legs[0]["contracts"] == half and t.legs[0]["price"] == pytest.approx(50_750)          # limit fill at the level, no slippage
    assert t.legs[1]["contracts"] == p.contracts - half
    assert t.legs[1]["price"] == pytest.approx(t.entry_price * (1 - SLIP)) and t.status == "closed"   # stop floored at the entry fill


def test_a_stop_in_the_same_candle_cancels_the_partial():
    p = plan(tp1=50_750)
    t, _ = run(p, [(50_000, 50_800, 49_400, 49_500)], [STOP], partial=0.5)
    assert [l["reason"] for l in t.legs] == ["SL"]


def test_one_contract_cannot_be_split():
    p = plan(capital=100.0)
    assert p.contracts == 1
    t, _ = run(p, [(50_000, 50_100, 49_950, 50_050), (50_050, 50_800, 50_000, 50_700), (50_700, 50_720, 49_100, 49_200)], [STOP] * 3, partial=0.5)
    assert all(l["reason"] != "TP1" for l in t.legs)


# ------------------------------------------------------------------------------------------ time stop, paper mode, validation
def test_time_stop_uses_the_strategys_own_max_bars_not_the_global_one():
    p = plan()
    rows = [(50_000, 50_100, 49_900, 50_000 + k) for k in range(300)]
    t, _ = run(p, rows, [STOP] * 300, max_bars=288)
    assert (t.exit_reason, t.exit_index) == ("TIME", 287) and t.bars_held == 288 and S.backtest.max_bars_in_trade == 96
    t2, _ = run(p, rows, [STOP] * 300, max_bars=10)
    assert (t2.exit_reason, t2.exit_index) == ("TIME", 9)


def test_paper_resimulation_is_deterministic_and_extends_the_result():
    """The journal re-runs the simulation on a growing candle list; the closed trade must equal the one-shot result."""
    p = plan()
    rows = [(50_000, 50_300, 49_950, 50_250), (50_250, 51_200, 50_200, 51_100), (51_100, 51_300, 50_900, 51_250), (51_250, 51_300, 50_650, 50_700)]
    path = [STOP, 50_000, 50_700, 50_900]
    full, _ = run(p, rows, path)
    for k in (1, 2, 3):
        part, _ = run(p, rows[:k], path[:k], final=False)
        assert part.status == "open" and part.exit_reason is None
    last, _ = run(p, rows, path, final=False)
    assert (last.status, last.exit_reason, last.net_pnl) == (full.status, full.exit_reason, full.net_pnl)


def test_array_lengths_must_match_the_candles():
    p = plan()
    with pytest.raises(ValueError):
        simulate_trade(p, candles([(1, 2, 0.5, 1)] * 3), S, dynamic=dyn([STOP] * 2))


def test_short_trade_mirrors_the_long():
    p = plan("SHORT", entry=ENTRY, sl=50_500.0)
    rows = [(50_000, 50_050, 49_800, 49_850), (49_850, 49_900, 48_900, 49_000), (49_000, 49_350, 48_950, 49_300)]
    t, _ = run(p, rows, [50_500, 50_500, 49_300])
    assert (t.exit_reason, t.exit_index) == ("TRAIL", 2) and t.legs[-1]["price"] == pytest.approx(49_300 * (1 + SLIP)) and t.r_multiple > 0.4
    stop, _ = run(p, [(50_000, 50_600, 49_900, 50_550)], [50_500])
    assert stop.exit_reason == "SL" and -1.3 < stop.r_multiple < -0.9


def test_the_existing_simulator_path_is_untouched_when_dynamic_is_none():
    """Same call with and without the new keyword must be identical (the golden test covers whole backtests; this is the direct check)."""
    p = plan()
    c = candles([(50_000, 50_300, 49_950, 50_250), (50_250, 51_200, 50_200, 51_100), (51_100, 51_300, 49_400, 49_500)])
    a = simulate_trade(p, c, S, final=True, entry_mode="next_open")
    b = simulate_trade(p, c, S, final=True, entry_mode="next_open", dynamic=None)
    assert (a.exit_reason, a.net_pnl, a.exit_index, a.fees) == (b.exit_reason, b.net_pnl, b.exit_index, b.fees)


# ------------------------------------------------------------------------------------------ exit_arrays (causal)
def frame(n=12):
    idx = pd.date_range("2026-03-01", periods=n, freq="15min", tz="UTC")
    f = pd.DataFrame(index=idx)
    f["st_line"] = [90, 91, 92, 93, 95, 94, 96, 97, 97.5, 98, 98.5, 99.0][:n]
    f["st_dir"], f["st_flip"] = 1.0, 0.0
    f["ema_f"], f["ema_s"] = 101.0, 100.0
    return f


def test_stop_path_uses_the_previous_bars_supertrend_and_never_loosens():
    f = frame()
    cfg = TrendFollow()
    d = exit_arrays(f, signal_pos=2, side="LONG", initial_stop=92.5, cfg=cfg)           # entry candle = row 3
    assert len(d.stop_path) == len(f) - 3
    # path[j] = max(initial, running max of st_line at rows 3..(3+j-1)): rows 3,4,5,6.. = 93,95,94,96,97,...
    assert d.stop_path.tolist() == [92.5, 93, 95, 95, 96, 97, 97.5, 98, 98.5]
    assert (np.diff(d.stop_path) >= 0).all()
    assert exit_arrays(f, 2, "LONG", 99.5, cfg).stop_path.max() == 99.5, "an initial stop above the Supertrend stays"


def test_trailing_can_be_switched_off_and_a_flipped_supertrend_is_ignored_by_the_trail():
    f = frame()
    flat = exit_arrays(f, 2, "LONG", 92.5, TrendFollow(trail_supertrend=False))
    assert set(flat.stop_path.tolist()) == {92.5}
    f2 = frame()
    f2.loc[f2.index[5]:, "st_dir"] = -1.0                       # trend turned down at row 5: its line is on the wrong side of price
    f2.loc[f2.index[5]:, "st_line"] = 120.0
    p = exit_arrays(f2, 2, "LONG", 92.5, TrendFollow()).stop_path
    assert p.max() <= 95, "a downtrend Supertrend line (120) must not become a long's stop"


def test_exit_flags_supertrend_flip_and_ema_cross_back():
    f = frame()
    f.loc[f.index[6], "st_flip"] = -1.0                          # flipped DOWN at row 6: exit for a long
    f.loc[f.index[8], "st_flip"] = +1.0                          # flipped UP: not an exit for a long
    f.loc[f.index[9], "ema_f"] = 99.0                            # EMA7 crosses back under EMA21 at row 9 (row 8 was above)
    d = exit_arrays(f, 2, "LONG", 92.5, TrendFollow())
    assert {r: d.exit_flags[r - 3] for r in range(3, 12) if d.exit_flags[r - 3]} == {6: "ST_FLIP", 9: "EMA_X"}
    both = frame()
    both.loc[both.index[6], "st_flip"] = -1.0
    both.loc[both.index[6], "ema_f"] = 99.0
    both.loc[both.index[5], "ema_f"] = 101.0
    assert exit_arrays(both, 2, "LONG", 92.5, TrendFollow()).exit_flags[3] == "ST_FLIP", "a Supertrend flip wins when both happen"
    off = exit_arrays(f, 2, "LONG", 92.5, TrendFollow(exit_on_st_flip=False, exit_on_ema_cross=False))
    assert not any(off.exit_flags)


def test_short_side_arrays_and_config_passthrough():
    f = frame()
    f["st_line"] = 200 - f["st_line"]
    f["st_dir"] = -1.0
    f["ema_f"], f["ema_s"] = 99.0, 100.0
    f.loc[f.index[7], "st_flip"] = +1.0                          # flipped UP = against a short
    f.loc[f.index[9], "ema_f"] = 101.0                           # EMA7 crosses back above (row 8 was below)
    cfg = TrendFollow(partial_tp=True, tp_partial_pct=0.4, max_bars_in_trade=50)
    d = exit_arrays(f, 2, "SHORT", 107.5, cfg)
    assert d.stop_path.tolist()[:4] == [107.5, 107, 105, 105] and (np.diff(d.stop_path) <= 0).all()
    assert {r: d.exit_flags[r - 3] for r in range(3, 12) if d.exit_flags[r - 3]} == {7: "ST_FLIP", 9: "EMA_X"}
    assert (d.max_bars, d.partial_fraction) == (50, 0.4)
    assert exit_arrays(f, 2, "SHORT", 107.5, TrendFollow()).partial_fraction == 0.0


def test_no_candles_after_the_signal_gives_empty_arrays():
    d = exit_arrays(frame(), 11, "LONG", 90.0, TrendFollow())
    assert len(d.stop_path) == 0 and len(d.exit_flags) == 0
