"""Trading calendar (IST): weekends + NSE holidays from holidays.csv, market-hours helpers."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import config

log = logging.getLogger(__name__)
IST = ZoneInfo(config.TIMEZONE)


def now_ist() -> datetime:
    return datetime.now(IST)


@lru_cache(maxsize=8)
def _load(path: str, mtime: float) -> frozenset[date]:
    df = pd.read_csv(path, comment="#")
    return frozenset(pd.to_datetime(df["date"]).dt.date)


def load_holidays(path: Path | str | None = None) -> frozenset[date]:
    """Holiday dates from CSV (columns: date,name). Missing file -> no holidays + a loud warning."""
    p = Path(path or config.HOLIDAYS_CSV)
    if not p.exists():
        log.warning("Holiday file %s not found - only weekends are treated as non-trading days", p)
        return frozenset()
    return _load(str(p), p.stat().st_mtime)


def is_trading_day(d: date | datetime, holidays: frozenset[date] | None = None) -> bool:
    d = d.date() if isinstance(d, datetime) else d
    hol = load_holidays() if holidays is None else holidays
    return d.weekday() < 5 and d not in hol


def previous_trading_day(d: date | datetime, holidays: frozenset[date] | None = None) -> date:
    d = d.date() if isinstance(d, datetime) else d
    d -= timedelta(days=1)
    while not is_trading_day(d, holidays):
        d -= timedelta(days=1)
    return d


def next_trading_day(d: date | datetime, holidays: frozenset[date] | None = None) -> date:
    d = d.date() if isinstance(d, datetime) else d
    d += timedelta(days=1)
    while not is_trading_day(d, holidays):
        d += timedelta(days=1)
    return d


def warn_if_holidays_stale(today: date, holidays: frozenset[date] | None = None) -> None:
    hol = load_holidays() if holidays is None else holidays
    if not any(h.year == today.year for h in hol):
        log.warning("holidays.csv has no entries for %d - holiday skipping is NOT reliable; update it from NSE's "
                    "trading-holiday circular", today.year)


def is_market_open(now: datetime | None = None, holidays: frozenset[date] | None = None) -> bool:
    """True between 09:15 and 15:30 IST on a trading day."""
    now = (now or now_ist()).astimezone(IST)
    return is_trading_day(now, holidays) and config.MARKET_OPEN <= now.time() <= config.MARKET_CLOSE


def seconds_until_open_today(now: datetime | None = None, holidays: frozenset[date] | None = None) -> float | None:
    """Seconds until today's 09:15 IST, or None if today isn't a trading day / the open has passed."""
    now = (now or now_ist()).astimezone(IST)
    if not is_trading_day(now, holidays):
        return None
    opening = datetime.combine(now.date(), config.MARKET_OPEN, tzinfo=IST)
    delta = (opening - now).total_seconds()
    return delta if delta > 0 else None
