"""Candle feeds for the alert worker. Both return only CLOSED candles plus, separately, the forming one and a live price.

* DeltaFeed  - Delta India public API (production or testnet).
* ReplayFeed - synthetic/demo candles fed a few at a time, so alerts and paper trades happen within minutes without internet.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol

import pandas as pd

from data import delta_client as dc
from data.delta_settings import DeltaSettings

log = logging.getLogger(__name__)


@dataclass
class Snapshot:
    df: pd.DataFrame                 # CLOSED candles only (UTC index = open time)
    forming: Optional[pd.Series]     # in-progress candle, display only
    price: float                     # live price (ticker last / next open in replay)
    funding_pct: Optional[float]
    now: pd.Timestamp                # the feed's notion of "now" (simulated in replay)
    fetched_at: pd.Timestamp


class Feed(Protocol):
    check_stale: bool
    exhausted: bool

    def poll(self) -> Snapshot: ...


def closed_only(df: pd.DataFrame, bar: pd.Timedelta, now: pd.Timestamp) -> pd.DataFrame:
    """Defensive: drop any candle whose open + bar is still in the future relative to `now` (i.e. still forming)."""
    return df[df.index + bar <= now]


class DeltaFeed:
    check_stale = True
    exhausted = False

    def __init__(self, s: DeltaSettings, timeframe: str, bars: int | None = None, client: dc.DeltaClient | None = None):
        self.s, self.tf = s, timeframe
        self.bars = bars or s.session.default_history_bars
        self.client = client or dc.DeltaClient(s)
        self.bar = pd.Timedelta(seconds=s.resolution_seconds(timeframe))

    def poll(self) -> Snapshot:
        now = pd.Timestamp(self.client._clock())
        load = dc.load_market(self.client, self.tf, self.bars)
        if load.source == "cache":
            raise ConnectionError(load.warning or "live fetch failed")          # the worker must know the API is failing
        tick = self.client.ticker()
        forming = self.client.forming_candle(self.tf)
        df = closed_only(load.df.copy(), self.bar, now)
        return Snapshot(df, forming, float(tick.ltp), float(tick.funding_rate_pct), now, pd.Timestamp(load.fetched_at))


    def long_frame(self, bars: int) -> pd.DataFrame:
        """Long history for trend_follow ONLY (its own cache, data/history.py): the other strategies keep their 1,500-bar window."""
        from data import history
        months = max(1, int(bars * self.bar.total_seconds() / 86400 / history.DAYS_PER_MONTH) + 2)
        res = history.fetch_history(self.client, self.s, self.tf, months=months, progress=lambda *_: None)
        return closed_only(res.df.iloc[-bars:], self.bar, pd.Timestamp(self.client._clock()))


class ReplayFeed:
    """Feeds `df` (full synthetic history) one or more candles per poll. The strategy only ever sees candles up to the
    replay cursor; the NEXT candle's open plays the role of the live price."""
    check_stale = False

    def __init__(self, df: pd.DataFrame, start: int, window: int = 300, step: int = 1):
        if start < 60 or start >= len(df) - 1:
            raise ValueError("replay start must leave warm-up history and at least one candle to replay")
        self.df, self.window, self.step = df, window, step
        self.cursor = start                       # number of closed candles currently visible
        self._first = True
        self.bar = df.index[1] - df.index[0]

    @property
    def exhausted(self) -> bool:
        return self.cursor >= len(self.df) - 1 and not self._first

    def long_frame(self, bars: int) -> pd.DataFrame:
        """Everything up to the replay cursor (a demo has no separate long history)."""
        return self.df.iloc[max(0, self.cursor - bars): self.cursor]

    def poll(self) -> Snapshot:
        if not self._first:
            self.cursor = min(self.cursor + self.step, len(self.df) - 1)
        self._first = False
        closed = self.df.iloc[max(0, self.cursor - self.window): self.cursor]
        nxt = self.df.iloc[self.cursor]
        forming = pd.Series({"open": nxt.open, "high": nxt.open, "low": nxt.open, "close": nxt.open, "volume": 0.0}, name=self.df.index[self.cursor])
        now = self.df.index[self.cursor] + pd.Timedelta(seconds=5)             # just after the last candle closed
        return Snapshot(closed, forming, float(nxt.open), float(closed["funding_pct"].iloc[-1]) if "funding_pct" in closed else None,
                        now, now)


class StaticFeed(ReplayFeed):
    """Demo without replay: the same candles every poll (no new candle ever closes, so no new alert)."""

    def __init__(self, df: pd.DataFrame):
        super().__init__(df, len(df) - 1, window=len(df))

    @property
    def exhausted(self) -> bool:
        return False

    def poll(self) -> Snapshot:
        self._first = True
        return super().poll()
