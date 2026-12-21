"""'Generate sample trades': replay the last N days of history through the SAME signal, risk and fill logic as live paper
trading and store the result in a SEPARATE table (backtest_trades, label BACKTEST). These rows are never mixed with live
paper trades and never count toward the 50-trade statistics."""
from __future__ import annotations

import dataclasses
import logging

import pandas as pd

from analysis.patterns import detect_patterns
from data.delta_settings import DeltaSettings
from paper.journal import Journal
from strategy import backtest_crypto as bt
from strategy.crypto_engine import build_crypto_context

log = logging.getLogger(__name__)


def generate_sample_trades(journal: Journal, df: pd.DataFrame, s: DeltaSettings, capital: float, leverage: float,
                           symbol: str, timeframe: str, days: int = 30, strategies: tuple[str, ...] | None = None) -> pd.DataFrame:
    """df must cover `days` plus indicator warm-up (>= 60 bars before the window). Fills follow the paper entry mode
    (limit by default), unlike the plain backtest. Returns the BACKTEST rows that were stored."""
    start = df.index[-1] - pd.Timedelta(days=days)
    s2 = dataclasses.replace(s, backtest=dataclasses.replace(s.backtest, entry_mode=s.paper.entry_mode))
    ctx, pats = build_crypto_context(df, s2), detect_patterns(df)
    cache: dict = {}
    frames = []
    for name in strategies or s.strategy.strategies:
        r = bt.run_backtest_crypto(df, name, s2, capital=capital, leverage=leverage, start=start, ctx=ctx, pats=pats, levels_cache=cache)
        if not r.trades.empty:
            frames.append(r.trades)
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    journal.replace_backtest(rows, symbol, timeframe) if len(rows) else journal.replace_backtest(
        pd.DataFrame(columns=["strategy", "side", "signal_time", "entry_time", "exit_time", "entry", "sl", "tp1", "tp2", "contracts",
                              "exit_reason", "gross_pnl", "fees", "funding", "slippage", "net_pnl", "R"]), symbol, timeframe)
    log.info("sample trades: %d BACKTEST rows over the last %d days", len(rows), days)
    return rows


def bars_needed(s: DeltaSettings, timeframe: str, days: int = 30, warmup: int = 120) -> int:
    return int(days * 86400 / s.resolution_seconds(timeframe)) + warmup
