"""Long candle history for research (trend_follow needs more than the app's 1,500 bars: the 4h EMA200 alone needs ~33 days).

Fetched through the existing GET-only DeltaClient (public endpoints, no keys), paginated by the client (2,000 candles per
request, rate-limit retry/backoff built in), in chunks that are saved as they arrive so an interrupted run resumes instead of
starting again. It is cached under its OWN dataset name and directory (`cache/history/`), because data.delta_client.load_market
keeps only the newest N bars of the dataset it writes and would shrink a long history to the app's window.

    python -m data.history                 # 12 months of 15m candles (config trend_follow.history_months), then a gap report
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from data import cache as dcache
from data.delta_settings import DeltaSettings

log = logging.getLogger(__name__)
CHUNK_BARS = 20_000                                  # saved after each chunk (10 API requests of 2,000 candles at most)
DAYS_PER_MONTH = 30.4375


def dataset_name(s: DeltaSettings, resolution: str) -> str:
    return f"history_{s.exchange.symbol}_{resolution}_{s.environment}"


def history_dir(s: DeltaSettings) -> Path:
    return s.path("cache/history")


@dataclass
class HistoryResult:
    df: pd.DataFrame
    resolution: str
    requested_start: pd.Timestamp
    gaps: list[tuple[pd.Timestamp, pd.Timestamp, int]] = field(default_factory=list)   # (first missing open, last missing open, candles)
    zero_volume: int = 0
    new_rows: int = 0
    requests_hint: int = 0

    @property
    def missing(self) -> int:
        return sum(g[2] for g in self.gaps)

    def report(self) -> str:
        d = self.df
        if d.empty:
            return "No candles."
        days = (d.index[-1] - d.index[0]).total_seconds() / 86400
        lines = [f"History {self.resolution}: {len(d):,} candles, {d.index[0]:%Y-%m-%d %H:%M} to {d.index[-1]:%Y-%m-%d %H:%M} UTC ({days:.0f} days)",
                 f"Requested from {self.requested_start:%Y-%m-%d}: " + ("reached" if d.index[0] <= self.requested_start + pd.Timedelta(days=1)
                                                                       else f"NOT reached (the exchange has nothing earlier than {d.index[0]:%Y-%m-%d})"),
                 f"Gaps: {len(self.gaps)} ({self.missing:,} missing candles)" + ("" if not self.gaps else
                 "; largest " + ", ".join(f"{a:%Y-%m-%d %H:%M}..{b:%Y-%m-%d %H:%M} ({n})" for a, b, n in sorted(self.gaps, key=lambda g: -g[2])[:3])),
                 f"Zero-volume candles: {self.zero_volume:,}; funding column: {'yes' if 'funding_pct' in d and d.funding_pct.notna().any() else 'no'}"]
        return "\n".join(lines)


def find_gaps(index: pd.DatetimeIndex, res_s: int) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Runs of missing candles between the first and last candle."""
    if len(index) < 2:
        return []
    full = pd.date_range(index[0], index[-1], freq=pd.Timedelta(seconds=res_s))
    miss = full.difference(index)
    if not len(miss):
        return []
    step = pd.Timedelta(seconds=res_s)
    out, a, prev = [], miss[0], miss[0]
    for m in miss[1:]:
        if m - prev > step:
            out.append((a, prev, int((prev - a) / step) + 1))
            a = m
        prev = m
    out.append((a, prev, int((prev - a) / step) + 1))
    return out


def _floor(ts: pd.Timestamp, res_s: int) -> pd.Timestamp:
    return pd.Timestamp((int(ts.timestamp()) // res_s) * res_s, unit="s", tz="UTC")


def fetch_history(client, s: DeltaSettings, resolution: str = "15m", months: Optional[int] = None, cache_dir: Path | None = None,
                  chunk_bars: int = CHUNK_BARS, progress=print) -> HistoryResult:
    """Make sure the cache holds `months` of candles up to the last closed one, fetching only what is missing."""
    months = months if months is not None else s.trend_follow.history_months
    res_s = s.resolution_seconds(resolution)
    step = pd.Timedelta(seconds=res_s)
    now = pd.Timestamp(client._clock()).tz_convert("UTC")
    target = _floor(now - pd.Timedelta(days=months * DAYS_PER_MONTH), res_s)
    cdir = cache_dir if cache_dir is not None else history_dir(s)
    name = dataset_name(s, resolution)
    got = dcache.load_dataset(name, cdir)
    old = got[0] if got else pd.DataFrame()
    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if old.empty:
        ranges.append((target, now))
    else:
        if old.index[0] > target + step:
            ranges.append((target, old.index[0] - step))
        ranges.append((old.index[-1] - 3 * step, now))                   # refresh the newest few candles and extend
    df, new_rows, reqs = old, 0, 0
    for a, b in ranges:
        cur = a
        while cur <= b:
            nxt = min(b, cur + (chunk_bars - 1) * step)
            fresh = client.ohlcv(resolution, start=int(cur.timestamp()), end=int(nxt.timestamp()))
            reqs += max(1, -(-int((nxt - cur) / step + 1) // s.exchange.max_candles_per_request))
            if len(fresh):
                fresh = _with_funding(client, fresh)
                before = len(df)
                df = fresh if df.empty else pd.concat([df[~df.index.isin(fresh.index)], fresh]).sort_index()
                new_rows += len(df) - before
                dcache.save_dataset(name, df, source=f"delta:{s.environment}", cache_dir=cdir, fetched_at=now.to_pydatetime())
            progress(f"  fetched {cur:%Y-%m-%d} -> {nxt:%Y-%m-%d}: {len(fresh):,} candles (cache now {len(df):,})")
            cur = nxt + step
    df = df[df.index >= target - step] if len(df) else df
    return HistoryResult(df, resolution, target, find_gaps(df.index, res_s) if len(df) else [],
                         int((df.volume == 0).sum()) if len(df) else 0, new_rows, reqs)


def _with_funding(client, fresh: pd.DataFrame) -> pd.DataFrame:
    """Attach the funding rate (percent per 8h, forward-filled from the hourly FUNDING series) - the simulator charges it."""
    from data.delta_client import add_flow_columns
    start = int(fresh.index[0].timestamp())
    end = int(fresh.index[-1].timestamp()) + 3600
    try:
        funding = client.funding_history(start - 8 * 3600, end)
    except Exception as exc:                                              # noqa: BLE001 - research data: a missing rate falls back to the default
        log.warning("funding history unavailable (%s); the simulator will use the default rate", type(exc).__name__)
        funding = pd.Series(dtype=float)
    out = add_flow_columns(fresh, pd.Series(dtype=float), funding)
    return out.drop(columns=["oi"])


def load_cached(s: DeltaSettings, resolution: str = "15m", cache_dir: Path | None = None) -> pd.DataFrame | None:
    got = dcache.load_dataset(dataset_name(s, resolution), cache_dir if cache_dir is not None else history_dir(s))
    return got[0] if got else None


def main(argv=None) -> int:
    from data.delta_client import DeltaClient
    from data.delta_settings import load_settings
    p = argparse.ArgumentParser(description="Fetch and cache long candle history (public GET endpoints, no keys)")
    p.add_argument("--env", default="production")
    p.add_argument("--resolution", default="15m")
    p.add_argument("--months", type=int, default=None)
    a = p.parse_args(argv)
    s = load_settings(environment=a.env)
    res = fetch_history(DeltaClient(s), s, a.resolution, a.months)
    print(res.report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
