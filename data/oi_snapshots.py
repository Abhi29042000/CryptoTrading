"""Per-day OI baseline snapshots: data/snapshots/oi_YYYY-MM-DD.parquet.

A snapshot dated D is taken PRE-MARKET on day D, when Kite still reports the previous session's closing OI.
So   change_in_OI(today, intraday) = current OI - snapshot(D)
and  change_in_OI(yesterday's session) = snapshot(D) - snapshot(previous trading day).

Layout (long format, one file per day, shared by all indices):
    symbol, expiry, strike, ce_oi, pe_oi, saved_at
"""
from __future__ import annotations

import logging
import os
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

import config
from data.trading_calendar import now_ist

log = logging.getLogger(__name__)
_COLS = ["symbol", "expiry", "strike", "ce_oi", "pe_oi"]
_RX = re.compile(r"oi_(\d{4}-\d{2}-\d{2})\.parquet$")


def snapshot_path(day: date, snap_dir: Path | None = None) -> Path:
    return Path(snap_dir or config.SNAPSHOT_DIR) / f"oi_{day:%Y-%m-%d}.parquet"


def list_snapshot_dates(snap_dir: Path | None = None) -> list[date]:
    d = Path(snap_dir or config.SNAPSHOT_DIR)
    if not d.exists():
        return []
    out = [date.fromisoformat(m.group(1)) for f in d.iterdir() if (m := _RX.search(f.name))]
    return sorted(out)


def save_snapshot(chain: pd.DataFrame, symbol: str, expiry: date | datetime | pd.Timestamp, day: date,
                  snap_dir: Path | None = None, overwrite: bool = False) -> bool:
    """Store chain OI as the baseline for `day`. Existing (symbol, expiry) rows are NOT replaced unless
    overwrite=True - a baseline taken pre-market must not be clobbered by a mid-session fetch. Returns True if written."""
    exp = pd.Timestamp(expiry).normalize()
    new = pd.DataFrame({"symbol": symbol, "expiry": exp, "strike": chain.strike.astype(float).values,
                        "ce_oi": chain.ce_oi.astype("int64").values, "pe_oi": chain.pe_oi.astype("int64").values})
    path = snapshot_path(day, snap_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_parquet(path)
        have = ((old.symbol == symbol) & (old.expiry == exp)).any()
        if have and not overwrite:
            log.info("Baseline for %s %s on %s already exists - keeping it", symbol, exp.date(), day)
            return False
        old = old[~((old.symbol == symbol) & (old.expiry == exp))]
        new = pd.concat([old[_COLS], new], ignore_index=True)
    new["saved_at"] = now_ist().isoformat()
    tmp = path.with_suffix(".tmp")
    new.to_parquet(tmp)
    os.replace(tmp, path)
    log.info("Saved OI baseline %s %s -> %s (%d strikes)", symbol, exp.date(), path.name, len(chain))
    return True


def load_baseline(symbol: str, expiry: date | datetime | pd.Timestamp, today: date, mode: str = "auto",
                  snap_dir: Path | None = None) -> tuple[pd.DataFrame | None, date | None]:
    """Find the baseline for (symbol, expiry).

    mode "auto"  : today's snapshot, else the latest earlier one (logged as a multi-day baseline)
    mode "prior" : latest snapshot strictly before `today` (used by the pre-market job to report yesterday's change)
    Returns (DataFrame[strike, ce_oi, pe_oi], snapshot_date) or (None, None)."""
    exp = pd.Timestamp(expiry).normalize()
    cands = [d for d in list_snapshot_dates(snap_dir) if (d < today if mode == "prior" else d <= today)]
    for d in reversed(cands):
        df = pd.read_parquet(snapshot_path(d, snap_dir))
        sub = df[(df.symbol == symbol) & (df.expiry == exp)]
        if len(sub):
            if d != today and mode != "prior":
                log.warning("No OI baseline for %s on %s; using %s - OI change spans several sessions", symbol, today, d)
            return sub[["strike", "ce_oi", "pe_oi"]].reset_index(drop=True), d
    return None, None


def compute_oi_change(chain: pd.DataFrame, baseline: pd.DataFrame | None) -> pd.DataFrame:
    """Adds ce_chg_oi / pe_chg_oi = current OI - baseline OI (strikes absent from the baseline count as 0).
    With no baseline at all the change is 0 (unknown), never the full OI."""
    out = chain.copy()
    if baseline is None or baseline.empty:
        out["ce_chg_oi"] = 0
        out["pe_chg_oi"] = 0
        return out
    b = baseline.set_index(baseline.strike.astype(float))
    key = out.strike.astype(float)
    out["ce_chg_oi"] = (out.ce_oi - key.map(b.ce_oi).fillna(0)).astype("int64")
    out["pe_chg_oi"] = (out.pe_oi - key.map(b.pe_oi).fillna(0)).astype("int64")
    return out


def save_baseline_from_chain(chain: pd.DataFrame, symbol: str, expiry, day: date, snap_dir: Path | None = None) -> bool:
    """Convenience wrapper used by the chain builder; never overwrites an existing baseline."""
    return save_snapshot(chain, symbol, expiry, day, snap_dir, overwrite=False)
