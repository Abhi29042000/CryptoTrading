"""Backtest for the Delta BTC perpetual: fees (maker/taker + GST), slippage, funding, risk-engine gates, walk-forward.

Each strategy is simulated on its own (own sequential position + own daily gates) starting from the same capital, so
the strategies are comparable and reported separately. Sizing comes from strategy/risk_crypto.py (1% risk, 3x cap...),
fills from strategy/crypto_sim.py (shared with the paper journal).

BACKTESTS OVERSTATE LIVE RESULTS - see `WARNING` (config/delta.yaml backtest.warning).
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from data.delta_settings import DeltaSettings
from strategy import risk_crypto as rc
from strategy.crypto_engine import CRYPTO_STRATEGIES, build_crypto_context, crypto_signal_ex, may_fire
from strategy.crypto_sim import simulate_trade

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy: str
    trades: pd.DataFrame
    stats: dict
    equity: pd.DataFrame                  # time, equity_usd, equity_inr, r_cum
    rejections: dict = field(default_factory=dict)


def run_backtest_crypto(df: pd.DataFrame, strategy: str, s: DeltaSettings, capital: float | None = None,
                        leverage: float | None = None, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                        ctx: Optional[pd.DataFrame] = None, pats: Optional[pd.DataFrame] = None,
                        levels_cache: Optional[dict] = None) -> BacktestResult:
    """Run one strategy over df[start:end). Indicators are computed on ALL of df (causal, so no look-ahead) so a test
    window still has warm-up history. `ctx`/`pats` may be passed to avoid recomputation across strategies."""
    if strategy == "trend_follow":                                                  # own exits (Supertrend trail, indicator exits): never
        from strategy.trend_follow_backtest import run_trend_follow                 # simulate it with the fixed-stop simulator below
        return run_trend_follow(df, s, capital, leverage, start, end)
    capital = float(capital if capital is not None else s.risk.default_capital_usd)
    leverage = float(leverage if leverage is not None else s.risk.default_leverage)
    rc.validate_leverage(leverage, s)
    ctx = ctx if ctx is not None else build_crypto_context(df, s)
    pats = pats if pats is not None else detect_patterns(df)
    n = len(ctx)
    lo_i = 55 if start is None else max(55, int(ctx.index.searchsorted(pd.Timestamp(start), side="left")))
    hi_i = n - 2 if end is None else min(n - 2, int(ctx.index.searchsorted(pd.Timestamp(end), side="left")) - 1)

    rows, entries, closed, rejected = [], [], [], Counter()
    levels, levels_i, equity, i = None, -10**9, capital, lo_i
    while i < hi_i:
        now = ctx.index[i]
        day_start = capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
        g = rc.gate_check(now, day_start, entries, closed, 0, s)                    # gate first: when closed, generate no signal
        if not g:
            rejected[g.code] += 1
            i += 1
            continue
        if not may_fire(ctx, pats, i, strategy):                                    # cheap necessary-condition test first
            i += 1
            continue
        if i - levels_i >= s.backtest.refresh_levels_every:                         # S/R is the slow part: refresh lazily, causally
            if levels_cache is not None and i in levels_cache:                      # shared across strategies / walk-forward blocks
                levels = levels_cache[i]
            else:
                levels = support_resistance(df.iloc[: i + 1])
                if levels_cache is not None:
                    levels_cache[i] = levels
            levels_i = i
        pos, _ = crypto_signal_ex(ctx, pats, levels, i, strategy, s)
        if pos is None:
            i += 1
            continue
        plan = rc.evaluate(pos, equity, leverage, now, entries, closed, 0, s, day_start_capital=day_start)
        if not plan:
            rejected[plan.code] += 1
            i += 1
            continue
        sim = simulate_trade(plan, ctx.iloc[i + 1:], s, final=True, entry_mode=s.backtest.entry_mode, limit_valid_bars=s.paper.limit_valid_bars)
        if sim.status == "cancelled":                                               # limit never filled: no trade, keep looking
            i += 1
            continue
        if sim.status != "closed":
            break
        entries.append(sim.entry_time)
        closed.append(rc.ClosedTrade(sim.entry_time, sim.exit_time, sim.net_pnl))
        equity += sim.net_pnl
        rows.append(dict(strategy=strategy, signal_time=now, entry_time=sim.entry_time, exit_time=sim.exit_time, side=plan.side,
                         entry=sim.entry_price, sl=plan.sl, tp1=plan.tp1, tp2=plan.tp2, contracts=plan.contracts,
                         leverage=plan.leverage, notional=plan.notional, liq=plan.liquidation_price, exit_reason=sim.exit_reason,
                         gross_pnl=sim.gross_pnl, fees=sim.fees, funding=sim.funding, slippage=sim.slippage,
                         net_pnl=sim.net_pnl, R=sim.r_multiple, bars=sim.bars_held, equity=equity, reasons="; ".join(plan.reasons)))
        i = i + 1 + sim.exit_index + 1
    t = pd.DataFrame(rows)
    period_days = max((ctx.index[hi_i] - ctx.index[lo_i]).total_seconds() / 86400, 1e-9) if hi_i > lo_i else 0.0
    return BacktestResult(strategy, t, crypto_stats(t, capital, s.usd_inr, period_days), equity_curve(t, capital, s.usd_inr), dict(rejected))


def equity_curve(t: pd.DataFrame, capital: float, usd_inr: float) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame(columns=["equity_usd", "equity_inr", "r_cum"], index=pd.DatetimeIndex([], tz="UTC", name="time"))
    eq = capital + t["net_pnl"].cumsum()
    out = pd.DataFrame({"equity_usd": eq.to_numpy(), "equity_inr": (eq * usd_inr).to_numpy(), "r_cum": t["R"].cumsum().to_numpy()},
                       index=pd.DatetimeIndex(t["exit_time"], name="time"))
    return out


def crypto_stats(t: pd.DataFrame, capital: float, usd_inr: float, period_days: float) -> dict:
    """Trade statistics. R = net P&L / planned price risk (1R). Drawdown is peak-to-trough on closed-trade equity."""
    if t.empty:
        return dict(trades=0)
    w, l = t[t.net_pnl > 0], t[t.net_pnl <= 0]
    eq = capital + t.net_pnl.cumsum()
    peak = np.maximum.accumulate(np.r_[capital, eq.to_numpy()])[1:]
    dd_usd = float((peak - eq).max())
    r_cum = t.R.cumsum()
    gross_profit = float(t.loc[t.gross_pnl > 0, "gross_pnl"].sum())
    total_fees = float(t.fees.sum())
    return dict(
        trades=int(len(t)), win_rate_pct=round(len(w) / len(t) * 100, 1), avg_R=round(float(t.R.mean()), 3),
        expectancy_R=round(float(t.R.mean()), 3), total_R=round(float(t.R.sum()), 2),
        profit_factor=round(float(w.net_pnl.sum() / abs(l.net_pnl.sum())), 2) if len(l) and l.net_pnl.sum() else float("inf"),
        max_drawdown_R=round(float((r_cum.cummax() - r_cum).max()), 2), max_drawdown_usd=round(dd_usd, 2),
        max_drawdown_pct=round(float(((peak - eq) / peak).max() * 100), 2),
        net_pnl_usd=round(float(t.net_pnl.sum()), 2), net_pnl_inr=round(float(t.net_pnl.sum() * usd_inr), 0),
        end_equity_usd=round(float(eq.iloc[-1]), 2), end_equity_inr=round(float(eq.iloc[-1] * usd_inr), 0),
        trades_per_day=round(len(t) / period_days, 2) if period_days > 0 else float("nan"),
        fees_usd=round(total_fees, 2), funding_usd=round(float(t.funding.sum()), 2), slippage_usd=round(float(t.slippage.sum()), 2),
        fees_pct_of_gross_profit=round(total_fees / gross_profit * 100, 1) if gross_profit > 0 else float("nan"),
        longs=int((t.side == "LONG").sum()), shorts=int((t.side == "SHORT").sum()))


def run_all(df: pd.DataFrame, s: DeltaSettings, strategies: tuple[str, ...] | None = None, **kw) -> dict[str, BacktestResult]:
    strategies = strategies or s.strategy.strategies
    ctx, pats = build_crypto_context(df, s), detect_patterns(df)
    cache: dict = {}
    return {k: run_backtest_crypto(df, k, s, ctx=ctx, pats=pats, levels_cache=cache, **kw) for k in strategies}


def walk_forward(df: pd.DataFrame, s: DeltaSettings, split: pd.Timestamp | None = None, strategies: tuple[str, ...] | None = None,
                 capital: float | None = None, leverage: float | None = None) -> dict:
    """Date split: first `walk_forward_train_fraction` of the span = train (in-sample), the rest = test (out-of-sample).
    The rules have no fitted parameters, so 'train' only shows how much a hindsight-tuned period flatters the numbers; the
    out-of-sample block is the one to look at - and still overstates live results."""
    split = pd.Timestamp(split) if split is not None else df.index[0] + (df.index[-1] - df.index[0]) * s.backtest.walk_forward_train_fraction
    split = split.tz_localize("UTC") if split.tzinfo is None else split
    kw = dict(capital=capital, leverage=leverage)
    ctx, pats = build_crypto_context(df, s), detect_patterns(df)
    strategies = strategies or s.strategy.strategies
    cache: dict = {}
    out = {"split": split, "warning": s.backtest.warning, "train": {}, "test": {}}
    for k in strategies:
        out["train"][k] = run_backtest_crypto(df, k, s, end=split, ctx=ctx, pats=pats, levels_cache=cache, **kw)
        out["test"][k] = run_backtest_crypto(df, k, s, start=split, ctx=ctx, pats=pats, levels_cache=cache, **kw)
    return out


def format_report(wf: dict) -> str:
    """Plain-text report: train and out-of-sample blocks separately, warning first."""
    lines = ["WARNING: " + " ".join(str(wf["warning"]).split()), f"Split date (UTC): {wf['split']:%Y-%m-%d %H:%M}", ""]
    for block, title in (("train", "TRAIN (in-sample)"), ("test", "OUT-OF-SAMPLE (test)")):
        lines.append(f"=== {title} ===")
        for k, r in wf[block].items():
            st = r.stats
            lines.append(f"{k:15s} " + (", ".join(f"{a}={b}" for a, b in st.items()) if st.get("trades") else "no trades"))
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":      # python -m strategy.backtest_crypto [15m|1h|4h] [bars]
    import sys

    from data.delta_client import DeltaClient, load_market
    from data.delta_settings import load_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_settings()
    tf = sys.argv[1] if len(sys.argv) > 1 else cfg.session.default_timeframe
    n = int(sys.argv[2]) if len(sys.argv) > 2 else cfg.session.default_history_bars
    market = load_market(DeltaClient(cfg), tf, n)
    print(format_report(walk_forward(market.df, cfg)))
