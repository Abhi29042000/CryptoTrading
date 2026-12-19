"""On-disk dataset cache. Each dataset is  <name>.parquet  +  <name>.meta.json  holding `fetched_at` (IST ISO).

CSV histories (fii_dii_history.csv ...) get a sidecar meta file via `touch_meta`.
`stale_datasets` powers the red "data is old" banner in the Streamlit app.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, time
from pathlib import Path
from typing import Iterable

import pandas as pd

import config
from data.trading_calendar import IST, now_ist, previous_trading_day

log = logging.getLogger(__name__)


def candles_name(symbol: str, interval: str) -> str:
    """Dataset name under which the morning job caches candles; the app reads the same name."""
    return f"candles_{symbol.upper()}_{interval}"


def _dir(cache_dir: Path | None) -> Path:
    d = Path(cache_dir or config.CACHE_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_meta(meta_path: Path, source: str, rows: int, fetched_at: datetime | None = None, **extra) -> dict:
    meta = {"fetched_at": (fetched_at or now_ist()).isoformat(), "source": source, "rows": int(rows), **extra}
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(meta_path, json.dumps(meta, indent=2, default=str))
    return meta


def save_dataset(name: str, df: pd.DataFrame, source: str = "", cache_dir: Path | None = None,
                 fetched_at: datetime | None = None, **extra) -> dict:
    d = _dir(cache_dir)
    tmp = d / f"{name}.parquet.tmp"
    df.to_parquet(tmp)
    os.replace(tmp, d / f"{name}.parquet")
    return write_meta(d / f"{name}.meta.json", source, len(df), fetched_at, **extra)


def load_meta(name: str, cache_dir: Path | None = None) -> dict | None:
    p = Path(cache_dir or config.CACHE_DIR) / f"{name}.meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def load_dataset(name: str, cache_dir: Path | None = None) -> tuple[pd.DataFrame, dict] | None:
    p = Path(cache_dir or config.CACHE_DIR) / f"{name}.parquet"
    if not p.exists():
        return None
    try:
        return pd.read_parquet(p), (load_meta(name, cache_dir) or {})
    except Exception:  # noqa: BLE001 - corrupt cache file must not crash the app
        log.exception("Could not read cache file %s", p)
        return None


def touch_csv_meta(csv_path: Path, source: str, rows: int, fetched_at: datetime | None = None) -> dict:
    return write_meta(csv_path.with_suffix(".meta.json"), source, rows, fetched_at)


def fetched_at_of(meta: dict | None) -> datetime | None:
    if not meta or "fetched_at" not in meta:
        return None
    try:
        ts = datetime.fromisoformat(meta["fetched_at"])
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=IST)


def stale_datasets(entries: Iterable[tuple[str, Path]], now: datetime | None = None,
                   holidays: frozenset[date] | None = None) -> list[tuple[str, str]]:
    """entries: (label, meta_json_path). Returns [(label, reason)] for every dataset that is missing or whose
    fetched_at is older than the start of the previous trading day (IST)."""
    now = (now or now_ist()).astimezone(IST)
    cutoff = datetime.combine(previous_trading_day(now, holidays), time.min, tzinfo=IST)
    bad: list[tuple[str, str]] = []
    for label, meta_path in entries:
        try:
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            bad.append((label, "never fetched"))
            continue
        ts = fetched_at_of(meta)
        if ts is None:
            bad.append((label, "no fetched_at timestamp"))
        elif ts < cutoff:
            bad.append((label, f"last fetched {ts:%Y-%m-%d %H:%M}"))
    return bad
