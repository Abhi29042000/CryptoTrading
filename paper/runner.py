"""Glue between strategies, the risk engine and the journal (called by the app on each refresh, or from a script)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from data.delta_settings import DeltaSettings
from paper.journal import Journal
from strategy import risk_crypto as rc
from strategy.crypto_engine import build_crypto_context, crypto_signal_ex

log = logging.getLogger(__name__)


@dataclass
class ScanResult:
    new_signals: int
    taken: int
    rejected: int
    fills_updated: int


def scan_and_log(journal: Journal, df: pd.DataFrame, s: DeltaSettings, start_capital: float, leverage: float,
                 strategies: tuple[str, ...] | None = None) -> ScanResult:
    """Journal every signal on CLOSED bars not yet journaled (at most paper.catchup_bars back), in time order, then update fills.
    `df` must contain only closed candles (data.delta_client drops the forming one)."""
    rc.validate_leverage(leverage, s)
    strategies = strategies or s.strategy.strategies
    ctx, pats = build_crypto_context(df, s), detect_patterns(df)
    last = journal.last_signal_time()
    first = max(55, len(ctx) - s.paper.catchup_bars)
    if last is not None:
        first = max(first, int(ctx.index.searchsorted(last, side="left")))     # re-check the last journaled bar (dedup handles repeats)
    new = taken = rej = 0
    levels = None
    journal.update_fills(df)
    for i in range(first, len(ctx)):
        bar = ctx.index[1] - ctx.index[0]
        now = ctx.index[i] + bar                                                # decision time = the bar's close
        if levels is None or i % s.backtest.refresh_levels_every == 0 or i == first:
            levels = support_resistance(df.iloc[: i + 1])
        for name in strategies:
            pos, _ = crypto_signal_ex(ctx, pats, levels, i, name, s)
            if pos is None:
                continue
            entries, closed, open_n = journal.gate_state(now, bar)
            equity = start_capital + sum(c.pnl_usd for c in closed)
            day = pd.Timestamp(now).normalize()
            day_start = start_capital + sum(c.pnl_usd for c in closed if c.exit_time < day)
            plan = rc.evaluate(pos, equity, leverage, now, entries, closed, open_n, s, day_start_capital=day_start)
            rid = journal.log_signal(pos, plan, equity)
            if rid is None:
                continue
            new += 1
            taken += bool(plan)
            rej += not plan
            if plan:
                journal.update_fills(df)                                        # later bars may already close it: frees the slot
    return ScanResult(new, taken, rej, journal.update_fills(df))
