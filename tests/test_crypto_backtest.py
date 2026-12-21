"""Trade simulator + crypto backtest: fills, fees, slippage, funding, gates, stats, walk-forward."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from data import delta_settings as ds
from strategy import backtest_crypto as bc
from strategy import crypto_sim as sim
from strategy import risk_crypto as rc

S = ds.load_settings()
TAKER, MAKER = S.fees.rate("taker"), S.fees.rate("maker")
CV = 0.001


def settings(**sections):
    raw = yaml.safe_load(ds.DEFAULT_YAML.read_text(encoding="utf-8"))
    for sec, over in sections.items():
        raw[sec].update(over)
    return ds.parse(raw)


def pos(side="LONG", entry=50_000.0, sl=49_000.0, tp1=51_500.0, tp2=53_000.0, t="2026-03-10 06:45"):
    return SimpleNamespace(side=side, time=pd.Timestamp(t, tz="UTC"), entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=1.5, score=4.0,
                           strategy="breakout", reasons=["test"])


def bars(rows, start="2026-03-10 07:00", freq="15min", funding=None):
    """rows: (open, high, low, close). Index = candle OPEN times (UTC)."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1000.0
    if funding is not None:
        df["funding_pct"] = funding
    return df


def plan0(side="LONG", **kw):
    return rc.plan_trade(pos(side, **kw), 10_000, 2, S, slippage_bps=0)


# ------------------------------------------------------------------ fills
def test_tp1_then_tp2_pnl_and_fees_exact():
    p = plan0()
    rows = [(50_000, 50_100, 49_900, 50_050), (50_050, 51_600, 50_000, 51_500), (51_500, 53_100, 51_400, 53_000)]
    t = sim.simulate_trade(p, bars(rows), S, slippage_bps=0)
    n1 = p.contracts // 2
    n2 = p.contracts - n1
    assert t.status == "closed" and t.exit_reason == "TP2" and t.exit_index == 2 and t.entry_price == 50_000
    assert t.gross_pnl == pytest.approx((n1 * 1_500 + n2 * 3_000) * CV)
    expected_fees = p.contracts * CV * 50_000 * TAKER + n1 * CV * p.tp1 * MAKER + n2 * CV * p.tp2 * MAKER      # entry taker, targets maker
    assert t.fees == pytest.approx(expected_fees)
    assert t.r_multiple == pytest.approx(t.net_pnl / p.risk_usd) and t.r_multiple > 2


def test_stop_out_with_no_slippage_or_funding_is_exactly_minus_one_r():
    p = plan0()
    t = sim.simulate_trade(p, bars([(50_000, 50_050, 48_900, 49_000)]), S, slippage_bps=0)
    assert t.exit_reason == "SL" and t.exit_time == pd.Timestamp("2026-03-10 07:00", tz="UTC")
    assert t.r_multiple == pytest.approx(-1.0, rel=1e-6)                 # sizing budgeted fees, so the stop-out is -1R


def test_stop_is_assumed_first_when_stop_and_target_share_a_bar():
    p = plan0()
    t = sim.simulate_trade(p, bars([(50_000, 53_500, 48_900, 51_000)]), S, slippage_bps=0)
    assert t.exit_reason == "SL" and t.net_pnl < 0


def test_gap_through_stop_fills_at_the_open_not_the_stop():
    p = plan0()
    t = sim.simulate_trade(p, bars([(50_000, 50_100, 49_900, 50_000), (48_500, 48_600, 48_300, 48_400)]), S, slippage_bps=0)
    assert t.exit_reason == "SL" and t.legs[-1]["price"] == 48_500
    assert t.r_multiple < -1.4


def test_slippage_is_adverse_on_entry_and_stop_exit():
    p = plan0()
    t = sim.simulate_trade(p, bars([(50_000, 50_050, 48_900, 49_000)]), S, slippage_bps=10)
    assert t.entry_price == pytest.approx(50_050) and t.legs[-1]["price"] == pytest.approx(49_000 * 0.999)
    assert t.slippage == pytest.approx(50 * p.qty_btc + 49 * p.qty_btc)
    s_ = sim.simulate_trade(plan0("SHORT", entry=50_000, sl=51_000, tp1=48_500, tp2=47_000),
                            bars([(50_000, 51_100, 49_900, 51_000)]), S, slippage_bps=10)
    assert s_.entry_price == pytest.approx(49_950)                      # a short sells lower


def test_breakeven_stop_after_tp1_and_single_contract_has_no_partial():
    p = plan0()
    rows = [(50_000, 51_600, 49_900, 51_000), (51_000, 51_200, 49_900, 50_000)]    # TP1 hit, then back to entry
    t = sim.simulate_trade(p, bars(rows), S, slippage_bps=0)
    assert t.exit_reason == "BE/SL" and [l["reason"] for l in t.legs] == ["TP1", "BE"]
    assert t.net_pnl > -t.fees - 1e-9 and t.gross_pnl > 0
    tiny = rc.plan_trade(pos(), 500, 3, S, slippage_bps=0)               # forces a very small position
    one = rc.TradePlan(**{**tiny.asdict(), "contracts": 1, "time": tiny.time, "reasons": ()})
    t1 = sim.simulate_trade(one, bars(rows), S, slippage_bps=0)
    assert [l["reason"] for l in t1.legs] == ["BE"]                        # no partial exit with 1 contract


def test_time_stop_and_open_status_for_paper():
    s1 = settings(backtest={"max_bars_in_trade": 10})
    p = rc.plan_trade(pos(), 10_000, 2, s1, slippage_bps=0)
    flat = bars([(50_000, 50_100, 49_900, 50_010)] * 12)
    t = sim.simulate_trade(p, flat, s1, slippage_bps=0)
    assert t.exit_reason == "TIME" and t.exit_index == 9 and t.bars_held == 10
    young = sim.simulate_trade(p, flat.iloc[:4], s1, final=False, slippage_bps=0)
    assert young.status == "open" and young.exit_time is None and young.remaining_contracts == p.contracts
    assert young.gross_pnl == pytest.approx(10 * p.contracts * CV)       # marked at the last close
    assert sim.simulate_trade(p, flat.iloc[:0], s1, final=False).status == "pending"
    assert sim.simulate_trade(p, flat.iloc[:4], s1, final=True, slippage_bps=0).exit_reason == "DATA_END"


# ------------------------------------------------------------------ funding
def test_settlement_times_are_strictly_between_entry_and_exit():
    a, b = pd.Timestamp("2026-03-10 07:00", tz="UTC"), pd.Timestamp("2026-03-11 00:00", tz="UTC")
    assert sim.settlement_times(a, b, S) == [pd.Timestamp("2026-03-10 08:00", tz="UTC"), pd.Timestamp("2026-03-10 16:00", tz="UTC")]
    assert sim.settlement_times(pd.Timestamp("2026-03-10 08:00", tz="UTC"), pd.Timestamp("2026-03-10 16:00", tz="UTC"), S) == []


def test_funding_cost_sign_long_pays_short_receives_on_positive_rate():
    assert sim.funding_cost("LONG", 0.1, 50_000, 0.01, S) == pytest.approx(0.5)
    assert sim.funding_cost("SHORT", 0.1, 50_000, 0.01, S) == pytest.approx(-0.5)
    assert sim.funding_cost("LONG", 0.1, 50_000, -0.02, S) == pytest.approx(-1.0)


def hold_rows(n, px=50_000.0):
    return [(px, px + 10, px - 10, px)] * n


def test_funding_charged_for_each_settlement_crossed_in_the_trade():
    p = plan0()
    crossing = bars(hold_rows(8), funding=0.01)                          # 07:00 .. 08:45 crosses 08:00 once
    t = sim.simulate_trade(p, crossing, S, slippage_bps=0)
    assert t.exit_reason == "DATA_END" and t.funding == pytest.approx(p.qty_btc * 50_000 * 0.0001)
    assert t.net_pnl == pytest.approx(t.gross_pnl - t.fees - t.funding)
    before = sim.simulate_trade(p, bars(hold_rows(4), funding=0.01), S, slippage_bps=0)       # 07:00..07:45: no settlement
    assert before.funding == 0.0
    long_hold = sim.simulate_trade(p, bars(hold_rows(40), funding=0.01), S, slippage_bps=0)    # 07:00..16:45: 08:00 and 16:00
    assert long_hold.funding == pytest.approx(2 * p.qty_btc * 50_000 * 0.0001)


def test_short_receives_funding_and_negative_rate_flips_sign():
    ps = plan0("SHORT", entry=50_000, sl=51_000, tp1=48_500, tp2=47_000)
    t = sim.simulate_trade(ps, bars(hold_rows(8), funding=0.01), S, slippage_bps=0)
    assert t.funding == pytest.approx(-ps.qty_btc * 50_000 * 0.0001)
    t2 = sim.simulate_trade(plan0(), bars(hold_rows(8), funding=-0.01), S, slippage_bps=0)
    assert t2.funding < 0


def test_default_funding_rate_is_used_when_history_is_missing():
    t = sim.simulate_trade(plan0(), bars(hold_rows(8)), S, slippage_bps=0)
    assert t.funding == pytest.approx(plan0().qty_btc * 50_000 * S.funding.default_rate_pct / 100)


def test_partial_exit_reduces_funding_notional():
    p = plan0()
    rows = [(50_000, 51_600, 49_950, 51_000)] + hold_rows(7, 51_000)       # TP1 on bar 0; 07:00..08:45 -> crosses 08:00 with half left
    t = sim.simulate_trade(p, bars(rows, funding=0.01), S, slippage_bps=0)
    left = p.contracts - p.contracts // 2
    assert t.funding == pytest.approx(left * CV * 51_000 * 0.0001)


# ------------------------------------------------------------------ backtest wiring
def flat_df(n=700, freq="15min", seed=0):
    rng = np.random.default_rng(seed)
    px = 50_000 + rng.normal(0, 5, n)
    idx = pd.date_range("2026-03-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": px, "high": px + 10, "low": px - 10, "close": px, "volume": 1000.0, "funding_pct": 0.01}, index=idx)


def patch_signal(monkeypatch, every=100, side="LONG", sl_pct=0.02, tp_pct=0.04, first=60):
    def fake(ctx, pats, levels, i, strategy, s):
        if i < first or i % every:
            return None, None
        e = float(ctx.close.iloc[i])
        d = 1 if side == "LONG" else -1
        return SimpleNamespace(side=side, time=ctx.index[i], entry=e, sl=e * (1 - d * sl_pct), tp1=e * (1 + d * tp_pct),
                               tp2=e * (1 + d * 2 * tp_pct), rr=2.0, score=4.0, strategy=strategy, reasons=["patched"]), None
    monkeypatch.setattr(bc, "crypto_signal_ex", fake)
    monkeypatch.setattr(bc, "may_fire", lambda *a, **k: True)       # the patched signal replaces the strategy AND its cheap prefilter


def test_backtest_charges_funding_fees_and_slippage(monkeypatch):
    patch_signal(monkeypatch, every=300)
    r = bc.run_backtest_crypto(flat_df(), "breakout", S, capital=10_000, leverage=2)
    t = r.trades
    assert len(t) >= 1 and (t.exit_reason == "TIME").all()               # flat price: the 96-bar time stop ends every trade
    assert (t.funding > 0).all() and (t.fees > 0).all() and (t.slippage > 0).all()
    assert np.allclose(t.net_pnl, t.gross_pnl - t.fees - t.funding)
    assert r.stats["funding_usd"] == pytest.approx(t.funding.sum(), abs=0.01) and r.stats["funding_usd"] > 0
    nofund = flat_df().assign(funding_pct=0.0)
    r0 = bc.run_backtest_crypto(nofund, "breakout", S, capital=10_000, leverage=2)
    assert r0.stats["funding_usd"] == 0 and r0.stats["net_pnl_usd"] > r.stats["net_pnl_usd"]       # funding lowered a long's P&L


def test_backtest_refuses_leverage_above_cap():
    with pytest.raises(rc.LeverageError):
        bc.run_backtest_crypto(flat_df(100), "breakout", S, capital=10_000, leverage=5)


def test_backtest_daily_loss_limit_stops_entries_for_the_utc_day(monkeypatch):
    s2 = settings(risk={"risk_per_trade_pct": 2.0, "cooldown_after_consecutive_losses": 0, "max_trades_per_day": 99})
    n = 700
    px = 50_000 * 0.9985 ** np.arange(n)                                   # relentless fall: every long hits its stop
    idx = pd.date_range("2026-03-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": px, "high": px * 1.0001, "low": px * 0.9995, "close": px, "volume": 1000.0}, index=idx)
    patch_signal(monkeypatch, every=1, sl_pct=0.01, tp_pct=0.5, first=60)     # 1% stop: sized by risk (not capped by leverage)
    r = bc.run_backtest_crypto(df, "breakout", s2, capital=10_000, leverage=2)
    t = r.trades
    assert len(t) >= 2 and (t.exit_reason == "SL").all()
    per_day = t.groupby(t.entry_time.dt.normalize()).size()
    assert per_day.max() == 2                                             # 2 x ~-1.8% passes the 3% limit: no third trade that UTC day
    assert r.rejections.get("gate:daily_loss", 0) > 0


def test_backtest_max_three_trades_per_day(monkeypatch):
    s3 = settings(risk={"cooldown_after_consecutive_losses": 0, "daily_loss_limit_pct": 100.0})
    n = 700
    px = 50_000 * 0.9985 ** np.arange(n)
    df = pd.DataFrame({"open": px, "high": px * 1.0001, "low": px * 0.9995, "close": px, "volume": 1000.0},
                      index=pd.date_range("2026-03-01", periods=n, freq="15min", tz="UTC"))
    patch_signal(monkeypatch, every=1, sl_pct=0.01, tp_pct=0.5, first=60)
    r = bc.run_backtest_crypto(df, "breakout", s3, capital=10_000, leverage=2)
    assert r.trades.groupby(r.trades.entry_time.dt.normalize()).size().max() == 3
    assert r.rejections.get("gate:max_trades", 0) > 0


# ------------------------------------------------------------------ stats + walk-forward
def test_stats_equity_drawdown_trades_per_day_and_fee_ratio():
    t = pd.DataFrame({
        "side": ["LONG", "SHORT", "LONG", "LONG"],
        "exit_time": pd.date_range("2026-03-01", periods=4, freq="12h", tz="UTC"),
        "gross_pnl": [120.0, -60.0, -60.0, 100.0], "fees": [10.0, 10.0, 10.0, 10.0], "funding": [0.0, 0.0, 0.0, 0.0],
        "slippage": [1.0] * 4, "net_pnl": [110.0, -70.0, -70.0, 90.0], "R": [1.1, -0.7, -0.7, 0.9]})
    st = bc.crypto_stats(t, 1_000.0, 90.0, period_days=2.0)
    assert st["trades"] == 4 and st["win_rate_pct"] == 50.0 and st["total_R"] == 0.6 and st["avg_R"] == 0.15
    assert st["max_drawdown_usd"] == 140.0 and st["max_drawdown_R"] == 1.4         # peak 1110 -> trough 970
    assert st["max_drawdown_pct"] == pytest.approx(140 / 1110 * 100, abs=0.01)
    assert st["trades_per_day"] == 2.0 and st["fees_usd"] == 40.0
    assert st["fees_pct_of_gross_profit"] == pytest.approx(40 / 220 * 100, abs=0.1)
    assert st["end_equity_usd"] == 1_060.0 and st["end_equity_inr"] == 1_060 * 90
    eq = bc.equity_curve(t, 1_000.0, 90.0)
    assert eq.equity_usd.iloc[-1] == 1_060 and eq.equity_inr.iloc[-1] == 1_060 * 90 and eq.r_cum.iloc[-1] == pytest.approx(0.6)


def test_empty_trades_stats():
    assert bc.crypto_stats(pd.DataFrame(), 1000, 90, 1.0) == {"trades": 0}


def test_walk_forward_splits_by_date_and_prints_oos_separately(monkeypatch):
    patch_signal(monkeypatch, every=90, sl_pct=0.002, tp_pct=0.5)
    df = flat_df(1500)
    wf = bc.walk_forward(df, S, strategies=("breakout",), capital=10_000, leverage=2, split=pd.Timestamp("2026-03-09", tz="UTC"))
    tr, te = wf["train"]["breakout"].trades, wf["test"]["breakout"].trades
    assert len(tr) and len(te)
    assert (tr.entry_time < wf["split"]).all() and (te.entry_time >= wf["split"]).all()
    rep = bc.format_report(wf)
    assert rep.startswith("WARNING") and "overstate" in rep.lower()
    assert rep.index("TRAIN (in-sample)") < rep.index("OUT-OF-SAMPLE (test)")
    default = bc.walk_forward(df, S, strategies=("breakout",))
    frac = (default["split"] - df.index[0]) / (df.index[-1] - df.index[0])
    assert frac == pytest.approx(S.backtest.walk_forward_train_fraction, abs=1e-6)
