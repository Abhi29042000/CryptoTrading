"""Cached Kite instrument dumps (NSE / NFO). The morning job refreshes them; everything else reads the cache."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from data import cache
from data.trading_calendar import IST, now_ist
from data.retry import call_with_retry

log = logging.getLogger(__name__)


def _name(exchange: str) -> str:
    return f"instruments_{exchange}"


def normalize(raw: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(raw)
    if "expiry" in df:
        df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce")
    return df


def refresh_instruments(kite: Any, exchange: str, cache_dir: Path | None = None, write: bool = True) -> pd.DataFrame:
    df = normalize(call_with_retry(kite.instruments, exchange))
    if write:
        cache.save_dataset(_name(exchange), df, source=f"kite.instruments({exchange})", cache_dir=cache_dir)
    log.info("Instruments %s: %d rows%s", exchange, len(df), "" if write else " (dry-run, not cached)")
    return df


def load_instruments(kite: Any, exchange: str, cache_dir: Path | None = None, write: bool = True) -> pd.DataFrame:
    """Cached dump if it was fetched today (IST) - Kite regenerates the list daily - else a fresh API call."""
    hit = cache.load_dataset(_name(exchange), cache_dir)
    if hit is not None:
        ts = cache.fetched_at_of(hit[1])
        if ts is not None and ts.astimezone(IST).date() == now_ist().date():
            return hit[0]
    return refresh_instruments(kite, exchange, cache_dir, write)
