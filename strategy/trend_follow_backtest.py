"""Backtest + research tools for `trend_follow` (read-only: candles in, tables out; no order code, no network).

`run_trend_follow` mirrors strategy.backtest_crypto.run_backtest_crypto (same sizing, risk gates, fees, slippage, funding,
BacktestResult) with two differences that come from the strategy:
  * exits are the Supertrend trail + indicator exits (strategy.trend_follow_exits via crypto_sim.DynamicExits);
  * a trade counts as closed for the risk gates once its exit candle has closed, exactly as paper.journal.gate_state does it,
    so a signal on the exit candle itself is allowed. (The older backtest waits one more candle; the journal does not.)
Signals come from strategy.trend_follow.detail(), the same function the live worker and the catch-up replay call.

BACKTESTS OVERSTATE LIVE RESULTS (config backtest.warning). Fewer than 100 trades means the numbers are anecdotes.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from analysis import indicators as ind
from analysis import trend_indicators as ti
from data.delta_settings import DeltaSettings
from strategy import risk_crypto as rc
from strategy import trend_follow as tf
from strategy.backtest_crypto import BacktestResult, crypto_stats, equity_curve
from strategy.crypto_sim import simulate_trade
from strategy.trend_follow_exits import exit_arrays

log = logging.getLogger(__name__)
OHLCV = ["open", "high", "low", "close", "volume"]
MIN_TRADES = 100


def make_ctx(df: pd.DataFrame) -> pd.DataFrame:
    """Candles only (plus funding/OI columns if present). trend_follow needs nothing else, and attrs stay empty."""
    cols = OHLCV + [c for c in ("funding_pct", "oi") if c in df.columns]
    ctx = df[cols].copy()
    ctx.attrs = {}
    return ctx


# ---------------------------------------------------------------------------------------------------- the backtest
def run_trend_follow(df: pd.DataFrame, s: DeltaSettings, capital: float | None = None, leverage: float | None = None,
                     start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                     ctx: Optional[pd.DataFrame] = None) -> BacktestResult:
    cfg = s.trend_follow
    s_eff = tf.effective_settings(s)
    capital = float(capital if capital is not None else s.risk.default_capital_usd)
    lev = tf.effective_leverage(s, leverage if leverage is not None else s.risk.default_leverage)
    rc.validate_leverage(lev, s_eff)
    ctx = ctx if ctx is not None else make_ctx(df)
    f = tf.frame_for(ctx, s)
    n = len(ctx)
    lo_i = 0 if start is None else int(ctx.index.searchsorted(pd.Timestamp(start), side="left"))
    hi_i = n - 2 if end is None else min(n - 2, int(ctx.index.searchsorted(pd.Timestamp(end), side="left")) - 1)
    cand = np.flatnonzero((f["L_signal"] | f["S_signal"]).to_numpy())
    rows, entries, closed, rejected = [], [], [], Counter()
    equity, free_at = capital, -1
    span = cfg.max_bars_in_trade + 2                                       # candles after the signal that the simulator can ever use
    for i in cand:
        i = int(i)
        if i < lo_i or i > hi_i or i < free_at:
            continue
        now = ctx.index[i]
        day_start = capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
        g = rc.gate_check(now, day_start, entries, closed, 0, s_eff)
        if not g:
            rejected[g.code] += 1
            continue
        o = tf.detail(ctx, i, s)[0]
        if o.stage != "confirmed":                                          # cannot happen (test_backtest_uses_the_live_signal_function)
            rejected["signal_mismatch"] += 1
            continue
        plan = rc.evaluate(o.position, equity, lev, now, entries, closed, 0, s_eff, day_start_capital=day_start)
        if not plan:
            rejected[plan.code] += 1
            continue
        after = ctx.iloc[i + 1: i + 1 + span]
        if len(after) < 2:
            continue
        sim = simulate_trade(plan, after, s, final=True, entry_mode="next_open", dynamic=exit_arrays(f, i, plan.side, plan.sl, cfg, len(after)))
        if sim.status != "closed":
            break
        entries.append(sim.entry_time)
        closed.append(rc.ClosedTrade(sim.entry_time, sim.exit_time, sim.net_pnl))
        equity += sim.net_pnl
        rows.append(dict(strategy=tf.NAME, signal_time=now, entry_time=sim.entry_time, exit_time=sim.exit_time, side=plan.side,
                         entry=sim.entry_price, sl=plan.sl, tp1=plan.tp1, tp2=plan.tp2, contracts=plan.contracts, leverage=plan.leverage,
                         notional=plan.notional, liq=plan.liquidation_price, exit_reason=sim.exit_reason, gross_pnl=sim.gross_pnl,
                         fees=sim.fees, funding=sim.funding, slippage=sim.slippage, net_pnl=sim.net_pnl, R=sim.r_multiple,
                         bars=sim.bars_held, equity=equity, reasons="; ".join(plan.reasons)))
        free_at = i + 1 + int(sim.exit_index)                              # the exit candle: known at its close, so a signal on it is allowed
    t = pd.DataFrame(rows)
    days = max((ctx.index[hi_i] - ctx.index[lo_i]).total_seconds() / 86400, 1e-9) if hi_i > lo_i else 0.0
    return BacktestResult(tf.NAME, t, crypto_stats(t, capital, s.usd_inr, days), equity_curve(t, capital, s.usd_inr), dict(rejected))


# ---------------------------------------------------------------------------------------------------- metrics
def longest_losing_streak(pnl: pd.Series) -> int:
    best = run = 0
    for v in pnl:
        run = run + 1 if v <= 0 else 0
        best = max(best, run)
    return best


def metrics(res: BacktestResult, capital: float, active_days: float, n_bars: int, bar_seconds: int) -> dict:
    """The report row: trades, win rate, avg win/loss, expectancy (R), profit factor, return, max drawdown, streak, exposure."""
    t = res.trades
    if t.empty:
        return dict(trades=0, note="no trades")
    w, l = t[t.net_pnl > 0], t[t.net_pnl <= 0]
    held = float((t.bars.astype(float)).sum())
    ret = float(t.net_pnl.sum()) / capital * 100
    st = res.stats
    return dict(trades=len(t), win_rate=round(len(w) / len(t) * 100, 1), avg_win_R=round(float(w.R.mean()), 2) if len(w) else 0.0,
                avg_loss_R=round(float(l.R.mean()), 2) if len(l) else 0.0, expectancy_R=round(float(t.R.mean()), 3),
                profit_factor=st.get("profit_factor"), total_R=round(float(t.R.sum()), 1), total_return_pct=round(ret, 2),
                cagr_pct=round(((1 + ret / 100) ** (365 / active_days) - 1) * 100, 1) if active_days >= 60 and ret > -100 else None,
                max_dd_pct=st.get("max_drawdown_pct"), max_dd_R=st.get("max_drawdown_R"),
                longest_losing_streak=longest_losing_streak(t.net_pnl), exposure_pct=round(held / max(n_bars, 1) * 100, 1),
                avg_bars_held=round(held / len(t), 1), trades_per_month=round(len(t) / max(active_days, 1) * 30.4, 2),
                fees_usd=st.get("fees_usd"), net_usd=st.get("net_pnl_usd"), longs=st.get("longs"), shorts=st.get("shorts"),
                warning=("FEWER THAN 100 TRADES: treat as anecdotal" if len(t) < MIN_TRADES else ""))


def monthly(res: BacktestResult) -> pd.DataFrame:
    t = res.trades
    if t.empty:
        return pd.DataFrame(columns=["trades", "win_rate", "net_usd", "R"])
    g = t.assign(month=t.exit_time.dt.strftime("%Y-%m")).groupby("month")
    return pd.DataFrame({"trades": g.size(), "win_rate": g.apply(lambda x: round((x.net_pnl > 0).mean() * 100)),
                         "net_usd": g.net_pnl.sum().round(2), "R": g.R.sum().round(2)})


def regimes(ctx: pd.DataFrame, s: DeltaSettings, adx_min: float = 20.0) -> pd.Series:
    """Market regime at every candle, from the 4h trend only (so it is known at that time): `up` = 4h close above EMA200 and
    4h ADX >= adx_min, `down` = below it with ADX >= adx_min, `sideways` = ADX below adx_min. NaN until the 4h EMA200 is valid."""
    cfg = s.trend_follow
    f = tf.frame_for(ctx, s)
    htf_s = s.resolution_seconds(cfg.htf_timeframe)
    htf = ti.resample_complete(ctx[OHLCV], htf_s)
    a = ti.align_htf(ti.valid_after(ind.adx(htf, cfg.adx_period), 2 * cfg.adx_period), ctx.index, htf_s)
    out = pd.Series(np.where(a >= adx_min, np.where(f.htf_close > f.htf_ema, "up", "down"), "sideways"), index=ctx.index, dtype=object)
    out[~(f.htf_close.notna() & f.htf_ema.notna() & a.notna())] = None
    return out


def by_regime(res: BacktestResult, reg: pd.Series) -> pd.DataFrame:
    rows = []
    t = res.trades
    share = reg.value_counts(normalize=True) * 100
    for name in ("up", "down", "sideways"):
        g = t[reg.reindex(t.signal_time).to_numpy() == name] if not t.empty else t
        rows.append(dict(regime=name, share_of_time=round(float(share.get(name, 0.0)), 1), trades=len(g),
                         win_rate=round((g.net_pnl > 0).mean() * 100) if len(g) else None, avg_R=round(float(g.R.mean()), 2) if len(g) else None,
                         total_R=round(float(g.R.sum()), 1) if len(g) else 0.0, net_usd=round(float(g.net_pnl.sum()), 2) if len(g) else 0.0))
    return pd.DataFrame(rows).set_index("regime")


# ---------------------------------------------------------------------------------------------------- ablation, walk-forward
ABLATIONS = [("ALL FILTERS ON (default)", {}), ("- no HTF filter", {"use_htf": False}), ("- no ADX", {"use_adx": False}),
             ("- no Supertrend", {"use_supertrend": False}), ("- no MACD", {"use_macd": False}), ("- no volume", {"use_volume": False}),
             ("- no extension limit", {"use_extension": False}), ("- no RSI limit", {"use_rsi": False}),
             ("+ candle-quality filter ON", {"use_candle": True}), ("window K=0 (same bar only)", {"signal_window": 0})]


def with_cfg(s: DeltaSettings, **changes) -> DeltaSettings:
    return dataclasses.replace(s, trend_follow=dataclasses.replace(s.trend_follow, **changes))


def ablation(df: pd.DataFrame, s: DeltaSettings, capital: float, leverage: float | None, start=None) -> pd.DataFrame:
    rows = []
    for label, change in ABLATIONS:
        sv = with_cfg(s, **change)
        ctx = make_ctx(df)
        r = run_trend_follow(df, sv, capital, leverage, start=start, ctx=ctx)
        t = r.trades
        rows.append(dict(variant=label, trades=len(t), win_rate=round((t.net_pnl > 0).mean() * 100) if len(t) else None,
                         avg_R=round(float(t.R.mean()), 3) if len(t) else None, total_R=round(float(t.R.sum()), 1) if len(t) else 0.0,
                         profit_factor=r.stats.get("profit_factor"), net_usd=r.stats.get("net_pnl_usd", 0.0),
                         max_dd_pct=r.stats.get("max_drawdown_pct")))
    return pd.DataFrame(rows).set_index("variant")


def first_valid_bar(ctx: pd.DataFrame, s: DeltaSettings) -> pd.Timestamp:
    f = tf.frame_for(ctx, s)
    w = f.index[f.warm.to_numpy()]
    return w[0] if len(w) else ctx.index[-1]


def walk_forward(df: pd.DataFrame, s: DeltaSettings, capital: float, leverage: float | None, train_fraction: float = 0.7) -> dict:
    """Date split of the USABLE span (after warm-up). Nothing is fitted, so 'train' only shows how a period looks in hindsight;
    the out-of-sample block is the one to read."""
    ctx = make_ctx(df)
    t0 = first_valid_bar(ctx, s)
    split = t0 + (ctx.index[-1] - t0) * train_fraction
    out = {"start": t0, "split": split, "end": ctx.index[-1]}
    for name, kw in (("train", dict(start=t0, end=split)), ("test", dict(start=split))):
        r = run_trend_follow(df, s, capital, leverage, ctx=ctx, **kw)
        lo = ctx.index.searchsorted(kw["start"])
        hi = ctx.index.searchsorted(kw["end"]) if "end" in kw else len(ctx)
        out[name] = metrics(r, capital, (ctx.index[min(hi, len(ctx)) - 1] - ctx.index[lo]).total_seconds() / 86400, hi - lo,
                            ti.bar_seconds_of(ctx.index))
        out[name + "_result"] = r
    return out


def resample_entry_tf(df15: pd.DataFrame, seconds: int) -> pd.DataFrame:
    """15m candles -> a slower entry timeframe built only from complete bins (funding is carried forward)."""
    out = ti.resample_complete(df15[OHLCV], seconds, 900)
    if "funding_pct" in df15:
        out["funding_pct"] = df15["funding_pct"].reindex(out.index, method="ffill")
    return out


def compare_existing(df: pd.DataFrame, s: DeltaSettings, capital: float, leverage: float | None, start) -> pd.DataFrame:
    """The project's own strategies over the same period, with the project's own backtest (current config, strategies independent)."""
    from analysis.patterns import detect_patterns
    from strategy.backtest_crypto import run_backtest_crypto
    from strategy.crypto_engine import build_crypto_context
    ctx, pats = build_crypto_context(df, s), detect_patterns(df)
    cache: dict = {}
    rows = []
    for name in s.strategy.strategies:
        r = run_backtest_crypto(df, name, s, capital, leverage, start=start, ctx=ctx, pats=pats, levels_cache=cache)
        t = r.trades
        rows.append(dict(strategy=name, trades=len(t), win_rate=round((t.net_pnl > 0).mean() * 100) if len(t) else None,
                         avg_R=round(float(t.R.mean()), 3) if len(t) else None, total_R=round(float(t.R.sum()), 1) if len(t) else 0.0,
                         profit_factor=r.stats.get("profit_factor"), net_usd=r.stats.get("net_pnl_usd", 0.0),
                         max_dd_pct=r.stats.get("max_drawdown_pct")))
    return pd.DataFrame(rows).set_index("strategy")


def whipsaw_row(label: str, res: BacktestResult, active_days: float) -> dict:
    t = res.trades
    if t.empty:
        return dict(entry_tf=label, trades=0)
    quick_losers = ((t.net_pnl <= 0) & (t.bars <= 4)).sum()
    gross = float(t.loc[t.gross_pnl > 0, "gross_pnl"].sum())
    return dict(entry_tf=label, trades=len(t), trades_per_month=round(len(t) / active_days * 30.4, 1), win_rate=round((t.net_pnl > 0).mean() * 100),
                avg_R=round(float(t.R.mean()), 3), total_R=round(float(t.R.sum()), 1), profit_factor=res.stats.get("profit_factor"),
                losers_out_within_4_bars_pct=round(quick_losers / len(t) * 100), avg_bars_held=round(float(t.bars.mean()), 1),
                fees_pct_of_gross_profit=res.stats.get("fees_pct_of_gross_profit"), net_usd=res.stats.get("net_pnl_usd"))


# ---------------------------------------------------------------------------------------------------- report
def _tbl(d: pd.DataFrame) -> str:
    return d.to_string(float_format=lambda v: f"{v:,.2f}") if len(d) else "(none)"


def full_report(df: pd.DataFrame, s: DeltaSettings, capital: float | None = None, leverage: float | None = None,
                with_existing: bool = True, with_1h: bool = True) -> str:
    capital = float(capital if capital is not None else s.risk.default_capital_usd)
    ctx = make_ctx(df)
    t0 = first_valid_bar(ctx, s)
    f = tf.frame_for(ctx, s)
    usable = int(f.warm.sum())
    days = (ctx.index[-1] - t0).total_seconds() / 86400
    bs = ti.bar_seconds_of(ctx.index)
    L = [f"TREND_FOLLOW BACKTEST (read-only research; paper numbers)", "WARNING: " + " ".join(str(s.backtest.warning).split()), "",
         f"Candles: {len(ctx):,} x {bs // 60}m, {ctx.index[0]:%Y-%m-%d} to {ctx.index[-1]:%Y-%m-%d} ({(ctx.index[-1] - ctx.index[0]).days} days)",
         f"Usable after warm-up (4h EMA200 needs {s.trend_follow.htf_warmup_bars} complete 4h candles): {usable:,} bars from {t0:%Y-%m-%d %H:%M} "
         f"UTC = {days:.0f} days",
         f"Settings: risk {min(s.trend_follow.risk_per_trade_pct, s.risk.risk_per_trade_pct):g}% per trade, leverage cap "
         f"{min(s.trend_follow.max_leverage, s.risk.max_leverage):g}x, capital ${capital:,.0f}, K={s.trend_follow.signal_window}, "
         f"fees taker {s.fees.taker_rate * 100:.3f}% + GST, slippage {s.backtest.slippage_bps:g} bps, funding from history when present", ""]
    full = run_trend_follow(df, s, capital, leverage, start=t0, ctx=ctx)
    m = metrics(full, capital, days, usable, bs)
    L += ["=== FULL PERIOD (default settings) ===", *[f"  {k:<24}{v}" for k, v in m.items() if v not in (None, "")],
          f"  rejected by risk gates:  {full.rejections or 'none'}", ""]
    L += ["=== BY MONTH (exit month) ===", _tbl(monthly(full)), ""]
    reg = regimes(ctx, s)
    L += ["=== BY 4h REGIME at the signal (up/down = 4h close vs EMA200 with 4h ADX>=20) ===", _tbl(by_regime(full, reg)), ""]
    if not full.trades.empty:
        L += ["=== EXIT REASONS ===", _tbl(full.trades.groupby("exit_reason").agg(trades=("R", "size"), avg_R=("R", "mean"), total_R=("R", "sum"))), ""]
    L += ["=== ABLATION (each filter removed on its own; same bars, same risk) ===", _tbl(ablation(df, s, capital, leverage, t0)), ""]
    wf = walk_forward(df, s, capital, leverage)
    L += [f"=== WALK-FORWARD 70/30 (split {wf['split']:%Y-%m-%d}; nothing is fitted) ==="]
    for part in ("train", "test"):
        L.append(f"  {part.upper():<6}" + ", ".join(f"{k}={v}" for k, v in wf[part].items() if k in
               ("trades", "win_rate", "expectancy_R", "profit_factor", "total_R", "total_return_pct", "max_dd_pct", "longest_losing_streak") and v is not None)
               + ("  <-- " + wf[part]["warning"] if wf[part].get("warning") else ""))
    L.append("")
    if with_existing:
        L += ["=== YOUR EXISTING STRATEGIES, same period, current config (each runs on its own) ===",
              _tbl(compare_existing(df, s, capital, leverage, t0)), ""]
    if with_1h:
        s1 = with_cfg(s, max_bars_in_trade=max(1, s.trend_follow.max_bars_in_trade // 4))
        d1 = resample_entry_tf(df, 3600)
        c1 = make_ctx(d1)
        t1 = first_valid_bar(c1, s1)
        r1 = run_trend_follow(d1, s1, capital, leverage, start=t1, ctx=c1)
        r15 = run_trend_follow(df, s, capital, leverage, start=max(t0, t1), ctx=ctx)
        days1 = (c1.index[-1] - max(t0, t1)).total_seconds() / 86400
        L += ["=== ENTRY TIMEFRAME 15m vs 1h (same 4h trend filter, same period; 1h max hold = 3 days) ===",
              _tbl(pd.DataFrame([whipsaw_row("15m", r15, days1), whipsaw_row("1h", r1, days1)]).set_index("entry_tf")), ""]
    n_tr = len(full.trades)
    L.append(f"{'WARNING: only ' + str(n_tr) + ' trades (< ' + str(MIN_TRADES) + '): none of these numbers is statistically meaningful.' if n_tr < MIN_TRADES else 'Trades >= ' + str(MIN_TRADES) + '.'}")
    return "\n".join(L)


def main(argv=None) -> int:                 # python -m strategy.trend_follow_backtest [--out FILE] [--months N]
    from data import cache as dcache
    from data.delta_settings import load_settings
    from data.history import dataset_name

    p = argparse.ArgumentParser(description="trend_follow backtest on the cached history (fetch it first: python -m data.history)")
    p.add_argument("--env", default="production")
    p.add_argument("--out", default=None)
    p.add_argument("--no-existing", action="store_true")
    p.add_argument("--no-1h", action="store_true")
    a = p.parse_args(argv)
    s = load_settings(environment=a.env)
    got = dcache.load_dataset(dataset_name(s, "15m"), s.path("cache/history"))
    if not got:
        print("No cached history. Run:  python -m data.history")
        return 2
    text = full_report(got[0], s, with_existing=not a.no_existing, with_1h=not a.no_1h)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
