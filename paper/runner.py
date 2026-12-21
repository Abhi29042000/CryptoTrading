"""Glue between strategies, the risk engine and the journal (called by the app once per closed candle, or from a script)."""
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
WATERMARK = "scan_watermark"


@dataclass
class ScanResult:
    new_signals: int
    taken: int
    rejected: int
    fills_updated: int


def scan_and_log(journal: Journal, df: pd.DataFrame, s: DeltaSettings, start_capital: float, leverage: float,
                 strategies: tuple[str, ...] | None = None, ctx: pd.DataFrame | None = None,
                 pats: pd.DataFrame | None = None) -> ScanResult:
    """Journal signals on CLOSED bars not yet scanned, in time order, then update fills.

    * Only bars after the stored scan watermark are examined (cold start: the last paper.catchup_bars), so a refresh costs
      one or two bars of work, not a re-scan of history.
    * ONE POSITION AT A TIME: before looking for a signal the account-level gate is checked (open position, daily loss, max
      trades, cooldown). If it is closed, no signal is generated at all. The first strategy (in config order) that fires on a
      bar takes the slot; the others are not evaluated on that bar.
    * `df` must contain only closed candles (data.delta_client drops the forming one). ctx/pats may be passed to reuse them.
    """
    rc.validate_leverage(leverage, s)
    strategies = strategies or s.strategy.strategies
    ctx = ctx if ctx is not None else build_crypto_context(df, s)
    pats = pats if pats is not None else detect_patterns(df)
    mark = journal.get_meta(WATERMARK)
    first = max(55, len(ctx) - s.paper.catchup_bars)
    if mark:
        first = max(first, int(ctx.index.searchsorted(pd.Timestamp(mark), side="right")))
    new = taken = rej = 0
    levels = None
    journal.update_fills(df)
    bar = ctx.index[1] - ctx.index[0]
    for i in range(first, len(ctx)):
        now = ctx.index[i] + bar                                                # decision time = the bar's close
        entries, closed, open_n = journal.gate_state(now, bar)
        day_start = start_capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
        if not rc.gate_check(now, day_start, entries, closed, open_n, s):
            continue                                                            # no position slot / limits hit: generate nothing
        for name in strategies:
            if levels is None:
                levels = support_resistance(df.iloc[: i + 1])
            pos, _ = crypto_signal_ex(ctx, pats, levels, i, name, s)
            if pos is None:
                continue
            equity = start_capital + sum(c.pnl_usd for c in closed)
            plan = rc.evaluate(pos, equity, leverage, now, entries, closed, open_n, s, day_start_capital=day_start)
            if journal.log_signal(pos, plan, equity) is None:
                continue
            new += 1
            taken += bool(plan)
            rej += not plan
            if plan:
                journal.update_fills(df)
                break                                                           # slot taken: one position at a time
    journal.set_meta(WATERMARK, ctx.index[-1].isoformat())
    return ScanResult(new, taken, rej, journal.update_fills(df))
