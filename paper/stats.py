"""Statistics over the paper journal. Deliberately descriptive only: it never says a strategy is ready or good."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = wins / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


def summarize(closed: pd.DataFrame) -> dict:
    """win rate (+Wilson 95% CI), average R (+95% CI), expectancy per trade in R and USD, profit factor, totals."""
    n = len(closed)
    if n == 0:
        return dict(trades=0)
    r = closed["r_multiple"].astype(float)
    pnl = closed["net_pnl"].astype(float)
    wins = int((pnl > 0).sum())
    lo, hi = wilson_interval(wins, n)
    sd = float(r.std(ddof=1)) if n > 1 else float("nan")
    half = 1.96 * sd / math.sqrt(n) if n > 1 else float("nan")
    losses = pnl[pnl <= 0].sum()
    return dict(trades=n, win_rate_pct=round(wins / n * 100, 1), win_rate_ci95=(round(lo, 1), round(hi, 1)),
                avg_R=round(float(r.mean()), 3), avg_R_ci95=(round(float(r.mean()) - half, 3), round(float(r.mean()) + half, 3)),
                expectancy_R=round(float(r.mean()), 3), expectancy_usd=round(float(pnl.mean()), 2),
                avg_win_R=round(float(r[pnl > 0].mean()), 3) if wins else float("nan"),
                avg_loss_R=round(float(r[pnl <= 0].mean()), 3) if wins < n else float("nan"),
                profit_factor=round(float(pnl[pnl > 0].sum() / abs(losses)), 2) if losses else float("inf"),
                total_R=round(float(r.sum()), 2), net_pnl_usd=round(float(pnl.sum()), 2),
                fees_usd=round(float(closed["fees"].sum()), 2), funding_usd=round(float(closed["funding"].sum()), 2))


def equity_curve(closed: pd.DataFrame, start_capital: float) -> pd.DataFrame:
    """Closed-trade equity in USD and the running drawdown from the peak."""
    if closed.empty:
        return pd.DataFrame(columns=["equity", "drawdown"])
    c = closed.sort_values("exit_time")
    eq = start_capital + c["net_pnl"].astype(float).cumsum()
    peak = eq.cummax().clip(lower=start_capital)
    return pd.DataFrame({"equity": eq.to_numpy(), "drawdown": (peak - eq).to_numpy()}, index=pd.DatetimeIndex(c["exit_time"], name="time"))


def per_strategy(closed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in closed.groupby("strategy"):
        s = summarize(g)
        rows.append(dict(strategy=name, trades=s["trades"], win_rate_pct=s["win_rate_pct"], avg_R=s["avg_R"],
                         expectancy_usd=s["expectancy_usd"], profit_factor=s["profit_factor"], total_R=s["total_R"],
                         net_pnl_usd=s["net_pnl_usd"]))
    return pd.DataFrame(rows, columns=["strategy", "trades", "win_rate_pct", "avg_R", "expectancy_usd", "profit_factor", "total_R", "net_pnl_usd"])


def readiness(n_closed: int, min_n: int, overall: dict) -> dict:
    """Gate for the 'sample size reached' notice. Below min_n: progress only, NO statistics presented as meaningful.
    At/above min_n: the numbers only - no recommendation, no 'go live' wording."""
    if n_closed < min_n:
        return dict(reached=False, message=f"{n_closed} of {min_n} closed paper trades. Too few to draw any conclusion - keep paper trading.")
    return dict(reached=True, message=(
        f"Sample-size threshold reached ({n_closed} closed paper trades, threshold {min_n}). Statistics only: "
        f"win rate {overall['win_rate_pct']}% (95% CI {overall['win_rate_ci95'][0]}-{overall['win_rate_ci95'][1]}%), "
        f"average R {overall['avg_R']} (95% CI {overall['avg_R_ci95'][0]} to {overall['avg_R_ci95'][1]}), "
        f"expectancy {overall['expectancy_usd']} USD per trade, profit factor {overall['profit_factor']}. "
        "WARNING: paper results exclude real slippage, queue position, latency and market impact, and they cannot capture "
        "psychology (hesitating, moving stops, revenge trading) when real money is at risk. This is not a recommendation, and a "
        "sample of this size cannot rule out luck."))
