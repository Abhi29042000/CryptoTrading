"""Stage 3b: the trend_follow backtest. Loosened filters are used only to make a synthetic series trade often enough to test the
mechanics; no result here says anything about profitability."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import golden_helpers as g
from data import synthetic
from strategy import trend_follow as tf
from strategy import trend_follow_backtest as tb
from strategy.backtest_crypto import run_backtest_crypto
from strategy.crypto_sim import simulate_trade
from strategy.trend_follow_exits import exit_arrays

N = 9000


@pytest.fixture(scope="module")
def df():
    d = synthetic.make_btc(N, freq="15min", seed=5)
    d.index = pd.date_range("2026-01-01", periods=N, freq="15min", tz="UTC")
    return d


@pytest.fixture(scope="module")
def s():
    base = g.pinned_settings()
    loose = dataclasses.replace(base.trend_follow, adx_min=10.0, vol_mult=0.5, use_macd=False, max_ext_atr=3.0, signal_window=3)
    return dataclasses.replace(base, trend_follow=loose)


@pytest.fixture(scope="module")
def res(df, s):
    return tb.run_trend_follow(df, s, 5000.0, 2.0)


def test_there_are_trades_to_test(res):
    assert len(res.trades) >= 5, "the loosened synthetic setup should trade; if not, the invariants below prove nothing"


def test_trade_invariants(res, df):
    t = res.trades
    assert (t.exit_time >= t.entry_time).all() and (t.entry_time > t.signal_time).all()
    nxt = df.open.shift(-1)
    sig_next_open = nxt.reindex(t.signal_time).to_numpy()
    assert t.entry_time.tolist() == [x + pd.Timedelta(minutes=15) for x in t.signal_time], "entry is the candle AFTER the signal"
    slip = 2.0 / 1e4
    side = np.where(t.side == "LONG", 1, -1)
    assert np.allclose(t.entry.to_numpy(), sig_next_open * (1 + side * slip)), "entry = next candle's open + slippage"
    assert (np.sign(t.R) == np.sign(t.net_pnl)).all() or (t.R * t.net_pnl >= 0).all()
    assert np.allclose(t.net_pnl, t.gross_pnl - t.fees - t.funding)
    assert (t.bars <= 288).all()


def test_only_one_position_at_a_time_and_a_signal_on_the_exit_candle_is_allowed(res):
    t = res.trades.sort_values("entry_time")
    # the next trade may be SIGNALLED on the previous trade's exit candle (its entry is then the candle after the exit)
    assert (t.signal_time.iloc[1:].to_numpy() >= t.exit_time.iloc[:-1].to_numpy()).all()
    assert (t.entry_time.iloc[1:].to_numpy() > t.exit_time.iloc[:-1].to_numpy()).all()


def test_run_backtest_crypto_delegates_to_the_same_function(df, s, res):
    again = run_backtest_crypto(df, "trend_follow", s, 5000.0, 2.0)
    pd.testing.assert_frame_equal(again.trades.reset_index(drop=True), res.trades.reset_index(drop=True))


def test_the_backtest_uses_the_live_signal_function(res):
    assert res.rejections.get("signal_mismatch", 0) == 0


def test_candle_by_candle_replay_gives_the_same_signals(df, s, res):
    """The live worker evaluates one candle at a time on a window ending at that candle. Replaying a slice of the series that way
    must reproduce the backtest's signals (given the same warm-up history)."""
    ctx = tb.make_ctx(df)
    full = tf.frame_for(ctx, s)
    cand = np.flatnonzero((full.L_signal | full.S_signal).to_numpy())
    assert len(cand)
    lo = int(cand[0]) - 5
    hi = min(lo + 700, len(ctx) - 1)
    replay = []
    for i in range(lo, hi):
        win = ctx.iloc[: i + 1].copy()
        out = tf.detail(win, i, s)
        replay += [i] if out and out[0].stage == "confirmed" else []
    expect = [int(c) for c in cand if lo <= c < hi]
    assert replay == expect


def test_short_simulation_slice_equals_full_candle_simulation(df, s):
    ctx = tb.make_ctx(df)
    f = tf.frame_for(ctx, s)
    cfg = s.trend_follow
    s_eff = tf.effective_settings(s)
    from strategy import risk_crypto as rc
    done = 0
    for i in np.flatnonzero((f.L_signal | f.S_signal).to_numpy())[:12]:
        i = int(i)
        o = tf.detail(ctx, i, s)[0]
        plan = rc.evaluate(o.position, 5000.0, 2.0, ctx.index[i], [], [], 0, s_eff, day_start_capital=5000.0)
        if not plan:
            continue
        outs = []
        for end in (i + 1 + cfg.max_bars_in_trade + 2, len(ctx)):
            after = ctx.iloc[i + 1: end]
            sim = simulate_trade(plan, after, s, final=True, entry_mode="next_open", dynamic=exit_arrays(f, i, plan.side, plan.sl, cfg, len(after)))
            outs.append((sim.exit_reason, sim.exit_index, round(sim.net_pnl, 6)))
        assert outs[0] == outs[1]
        done += 1
    assert done >= 3


def test_trading_only_inside_the_start_end_window(df, s):
    ctx = tb.make_ctx(df)
    a, b = ctx.index[5000], ctx.index[7000]
    r = tb.run_trend_follow(df, s, 5000.0, 2.0, start=a, end=b)
    if len(r.trades):
        assert r.trades.signal_time.min() >= a and r.trades.signal_time.max() < b


def test_no_signal_before_the_warmup_is_complete(df, s):
    ctx = tb.make_ctx(df)
    t0 = tb.first_valid_bar(ctx, s)
    assert t0 - ctx.index[0] >= pd.Timedelta(hours=4 * s.trend_follow.htf_warmup_bars)
    r = tb.run_trend_follow(df, s, 5000.0, 2.0)
    assert r.trades.empty or r.trades.signal_time.min() >= t0


def test_requested_leverage_is_clamped_to_the_strategy_cap(df, s):
    cap = tf.effective_leverage(s, 50.0)
    assert cap == min(s.trend_follow.max_leverage, s.risk.max_leverage) and cap <= 3.0
    a = tb.run_trend_follow(df, s, 5000.0, 50.0)
    b = tb.run_trend_follow(df, s, 5000.0, cap)
    assert (a.trades.leverage <= cap + 1e-9).all()
    pd.testing.assert_frame_equal(a.trades.reset_index(drop=True), b.trades.reset_index(drop=True))


def test_every_candidate_signal_bar_is_reported_as_confirmed_by_detail(df, s):
    """Regression: a long window expiring on the same bar as a short signal used to hide the short signal (decide() returned the
    long's not_confirmed). Every bar the vectorised frame marks as a signal must be 'confirmed' through the live function."""
    ctx = tb.make_ctx(df)
    f = tf.frame_for(ctx, s)
    cand = np.flatnonzero((f.L_signal | f.S_signal).to_numpy())
    assert len(cand) > 20
    for i in cand:
        out = tf.detail(ctx, int(i), s)
        want = "LONG" if f.L_signal.iloc[i] else "SHORT"
        assert out[0].stage == "confirmed" and out[0].side == want, (ctx.index[i], out[0].stage, out[0].side)


# ---------------------------------------------------------------------------------------------- helpers
def test_longest_losing_streak():
    assert tb.longest_losing_streak(pd.Series([1, -1, -2, 0, 3, -1, 2, -1, -1, -1, -1, 5])) == 4
    assert tb.longest_losing_streak(pd.Series([1, 2])) == 0 and tb.longest_losing_streak(pd.Series([], dtype=float)) == 0


def test_metrics_row(res):
    m = tb.metrics(res, 5000.0, 90.0, 8000, 900)
    t = res.trades
    assert m["trades"] == len(t) and m["win_rate"] == round((t.net_pnl > 0).mean() * 100, 1)
    assert m["expectancy_R"] == round(float(t.R.mean()), 3)
    assert m["exposure_pct"] == round(float(t.bars.sum()) / 8000 * 100, 1)
    assert ("FEWER THAN 100" in m["warning"]) == (len(t) < 100)
    empty = dataclasses.replace(res, trades=t.iloc[0:0])
    assert tb.metrics(empty, 5000.0, 90.0, 8000, 900)["trades"] == 0


def test_monthly_and_regimes(res, df, s):
    mo = tb.monthly(res)
    assert mo.trades.sum() == len(res.trades) and abs(mo.net_usd.sum() - res.trades.net_pnl.sum()) < 0.01 * len(mo) + 0.01
    ctx = tb.make_ctx(df)
    reg = tb.regimes(ctx, s)
    assert set(reg.dropna().unique()) <= {"up", "down", "sideways"}
    assert reg.iloc[: 4 * 200 * 4].isna().all(), "no regime until the 4h EMA200 exists"
    br = tb.by_regime(res, reg)
    assert br.trades.sum() <= len(res.trades) and list(br.index) == ["up", "down", "sideways"]


def test_ablation_has_one_row_per_variant_and_default_matches_the_main_run(df, s, res):
    ab = tb.ablation(df, s, 5000.0, 2.0)
    assert len(ab) == len(tb.ABLATIONS)
    row = ab.iloc[0]
    assert row.trades == len(res.trades) and row.total_R == round(float(res.trades.R.sum()), 1)


def test_walk_forward_blocks_do_not_overlap(df, s):
    w = tb.walk_forward(df, s, 5000.0, 2.0)
    assert w["start"] < w["split"] < w["end"]
    tr, te = w["train_result"].trades, w["test_result"].trades
    if len(tr):
        assert tr.signal_time.max() < w["split"]
    if len(te):
        assert te.signal_time.min() >= w["split"]


def test_resample_entry_tf_uses_complete_bins_only(df):
    h = tb.resample_entry_tf(df.iloc[:-3], 3600)
    assert h.index[-1] + pd.Timedelta(hours=1) <= df.index[-4] + pd.Timedelta(minutes=15)
    assert (h.high >= h[["open", "close"]].max(axis=1)).all()
