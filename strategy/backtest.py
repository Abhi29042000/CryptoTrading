"""Simple event-driven backtester for the technical strategies.

Limitations (be honest with yourself about these):
  * Options chain & FII/DII history aren't available intraday, so backtests use technical signals only.
  * Enters at the NEXT bar's open after a signal; if SL and TP are both touched in one bar, SL is assumed first.
  * Exit: 50% at TP1 and SL moved to breakeven, rest at TP2 / SL / time-stop.
  * Costs modelled as flat bps per side; no margin, no liquidity/slippage beyond that.
"""
import numpy as np
import pandas as pd
from analysis.patterns import detect_patterns
from analysis.levels import support_resistance
from .engine import build_context, generate_signal


def run_backtest(df: pd.DataFrame, strategy="confluence", cost_bps=2.0, max_bars=40, refresh=10, capital=500_000):
    ctx = build_context(df)
    pats = detect_patterns(df)
    trades, levels = [], None
    i, n = 55, len(ctx)
    while i < n - 2:
        if levels is None or i % refresh == 0:
            levels = support_resistance(df.iloc[: i + 1])
        pos = generate_signal(ctx, pats, levels, i=i, strategy=strategy, capital=capital)
        if pos is None:
            i += 1
            continue
        entry_i = i + 1
        entry = ctx.open.iloc[entry_i]
        sl, tp1, tp2, side = pos.sl, pos.tp1, pos.tp2, pos.side
        d = 1 if side == "LONG" else -1
        risk = abs(pos.entry - pos.sl)
        sl_now, half_done, pnl_r, exit_i, why = sl, False, 0.0, None, "time"
        for j in range(entry_i, min(entry_i + max_bars, n)):
            hi, lo = ctx.high.iloc[j], ctx.low.iloc[j]
            hit_sl = lo <= sl_now if d == 1 else hi >= sl_now
            if hit_sl:
                pnl_r += (0.5 if half_done else 1.0) * (sl_now - entry) * d / risk
                exit_i, why = j, "SL" if not half_done else "BE/SL"
                break
            if not half_done and ((hi >= tp1) if d == 1 else (lo <= tp1)):
                pnl_r += 0.5 * (tp1 - entry) * d / risk
                half_done, sl_now = True, entry
            if half_done and ((hi >= tp2) if d == 1 else (lo <= tp2)):
                pnl_r += 0.5 * (tp2 - entry) * d / risk
                exit_i, why = j, "TP2"
                break
        if exit_i is None:
            exit_i = min(entry_i + max_bars, n) - 1
            rem = 0.5 if half_done else 1.0
            pnl_r += rem * (ctx.close.iloc[exit_i] - entry) * d / risk
        cost_r = 2 * cost_bps / 1e4 * entry / risk
        trades.append(dict(signal_time=pos.time, side=side, entry=entry, sl=sl, tp1=tp1, tp2=tp2, exit_time=ctx.index[exit_i],
                           exit_reason=why, R=round(pnl_r - cost_r, 3), reasons="; ".join(pos.reasons)))
        i = exit_i + 1
    t = pd.DataFrame(trades)
    return t, stats(t)


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(trades=0)
    w, l = t[t.R > 0].R, t[t.R <= 0].R
    eq = t.R.cumsum()
    return dict(trades=len(t), win_rate=round(len(w) / len(t) * 100, 1), avg_R=round(t.R.mean(), 3),
                total_R=round(t.R.sum(), 2), profit_factor=round(w.sum() / abs(l.sum()), 2) if len(l) and l.sum() else float("inf"),
                max_drawdown_R=round((eq.cummax() - eq).max(), 2), longs=int((t.side == "LONG").sum()), shorts=int((t.side == "SHORT").sum()))
