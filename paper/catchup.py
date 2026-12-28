"""Catch-up: record the trades the worker WOULD have taken while it was not running (laptop off, asleep, offline).

It replays the closed candles the worker missed - strictly after the last candle it handled and strictly before the newest
one, which the normal flow still handles itself - through the same signal, risk-gate and paper-fill code the live worker
uses, one candle at a time, and journals each confirmed setup as a paper trade with source='backfill'.

What it is NOT: an alert and not an order. Those moments have passed, so nothing here is tradeable and nothing is sent to an
exchange (this module imports no order code). Re-running is harmless: the journal refuses a second row for the same
(strategy, candle, side), so a trade the worker already logged is never duplicated.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from data.delta_settings import DeltaSettings
from paper.journal import Journal
from strategy import risk_crypto as rc
from strategy.crypto_engine import build_crypto_context, crypto_signal_detail

log = logging.getLogger(__name__)

MAX_HOURS = 72          # automatic catch-up looks back at most this far (an explicit --backfill-since may go further)
FIRST_BAR = 55          # the engine needs this much warm-up (crypto_signal_detail returns nothing before it)


@dataclass
class CatchUp:
    first: pd.Timestamp                 # open time of the first candle checked
    last: pd.Timestamp                  # open time of the last candle checked
    checked: int                        # candles replayed
    trades: list[dict] = field(default_factory=list)      # journal rows, after fills were simulated to the newest candle
    rejected: int = 0                   # confirmed setups the risk engine refused (journaled as 'rejected')
    bar: pd.Timedelta = pd.Timedelta(0)  # candle length, so `last` (an open time) can be shown as a close time


def run(journal: Journal, df: pd.DataFrame, s: DeltaSettings, symbol: str, tf: str, strategies: tuple[str, ...],
        capital: float, leverage: float, last_done, max_hours: float | None = MAX_HOURS) -> CatchUp | None:
    """Replay the missed candles of `df` (closed candles only, ascending UTC). `last_done` = open time of the last candle that
    was handled live. Returns None when no candle was missed."""
    latest = df.index[-1]
    last_done = pd.Timestamp(last_done)
    last_done = last_done.tz_localize("UTC") if last_done.tzinfo is None else last_done.tz_convert("UTC")
    bar = pd.Timedelta(seconds=s.resolution_seconds(tf))
    floor = latest - pd.Timedelta(hours=max_hours) if max_hours is not None else df.index[0]
    todo = [i for i, t in enumerate(df.index) if last_done < t < latest and t >= floor and i >= FIRST_BAR]
    if not todo:
        return None

    ctx, pats = build_crypto_context(df, s), detect_patterns(df)
    levels, levels_i = None, -10 ** 9
    new_ids: list[int] = []
    rejected = 0
    for i in todo:
        if i - levels_i >= s.backtest.refresh_levels_every:                  # S/R is the slow part; causal, like the backtest
            levels, levels_i = support_resistance(df.iloc[: i + 1]), i
        now = ctx.index[i] + bar                                             # the moment candle i had closed
        for name in strategies:
            entries, closed, open_n = journal.gate_state(now, bar)
            equity = capital + sum(c.pnl_usd for c in closed)
            day_start = capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
            if not rc.gate_check(now, day_start, entries, closed, open_n, s):  # one position, daily loss, max trades, cooldown
                continue
            o = crypto_signal_detail(ctx, pats, levels, i, name, s)[0]
            if o.stage != "confirmed":
                continue
            plan = rc.evaluate(o.position, equity, leverage, now, entries, closed, open_n, s, day_start_capital=day_start)
            tid = journal.log_signal(o.position, plan, equity, symbol, tf, "backfill")
            if not plan:
                rejected += 1
                continue
            if tid is not None:                                              # None = already journaled (by the worker, or an earlier catch-up)
                new_ids.append(tid)
                journal.update_fills(df)                                     # so the NEXT candle's gate sees this trade as open / closed
    journal.update_fills(df)
    rows = [r for r in (journal.get_trade(t) for t in new_ids) if r]
    return CatchUp(ctx.index[todo[0]], ctx.index[todo[-1]], len(todo), rows, rejected, bar)
