"""Live-mode data loading for the Streamlit app (kept free of Streamlit so it can be unit-tested).

Phases (IST):
  open         09:15-15:30 on a trading day -> fetch candles + option chain from Kite (the app re-polls every 60 s)
  after_close  trading day, past 15:30      -> ONE live fetch (the morning cache lacks today's session); no polling
  pre_open     before 09:15, weekends, holidays -> read the morning job's cache first; live fetch only if it is missing

Kite is the primary source. If the Kite chain fails, nse.option_chain is used as a logged fallback. If Kite is
unreachable / the token expired, cached candles are shown with a warning (the freshness banner flags old data).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

import config
from data import cache
from data import kite_option_chain as koc
from data.trading_calendar import is_market_open, is_trading_day, now_ist

log = logging.getLogger(__name__)
CACHED_INTERVALS = {"day", "15minute"}      # what the morning job stores


@dataclass
class LiveData:
    df: pd.DataFrame
    chain: pd.DataFrame
    spot: float
    lot_size: int | None
    fii: pd.DataFrame
    phase: str
    candle_source: str                       # "kite" | "cache"
    chain_source: str                        # "kite" | "nse-fallback"
    warnings: list[str] = field(default_factory=list)


def session_phase(now: datetime | None = None) -> str:
    now = now or now_ist()
    if is_market_open(now):
        return "open"
    if is_trading_day(now) and now.time() > config.MARKET_CLOSE:
        return "after_close"
    return "pre_open"


def read_fii_history(path: Path | None = None) -> pd.DataFrame:
    p = Path(path or config.FII_DII_CSV)
    if not p.exists():
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])
    return pd.read_csv(p, parse_dates=["date"])


def freshness_entries(symbols: list[str] | None = None) -> list[tuple[str, Path]]:
    """(label, meta path) for every dataset the app depends on."""
    syms = symbols or list(config.INDEX_SPOT_SYMBOLS)
    ents = [(f"{s} {iv} candles", config.CACHE_DIR / f"{cache.candles_name(s, iv)}.meta.json") for s in syms for iv in sorted(CACHED_INTERVALS)]
    ents += [("FII/DII cash flows", config.FII_DII_CSV.with_suffix(".meta.json")),
             ("FII/DII derivatives OI", config.FII_DII_DERIV_CSV.with_suffix(".meta.json")),
             ("Instruments (NFO)", config.CACHE_DIR / "instruments_NFO.meta.json")]
    return ents


def stale_banner_text(now: datetime | None = None) -> str | None:
    bad = cache.stale_datasets(freshness_entries(), now)
    if not bad:
        return None
    return ("Data is older than the previous trading day - run the morning job (python -m jobs.morning): "
            + "; ".join(f"{n} ({why})" for n, why in bad))


def _fetch_candles(kd: Any, symbol: str, interval: str) -> pd.DataFrame:
    return kd.candles("NSE", config.INDEX_CANDLE_NAMES[symbol], interval, days=60 if interval == "day" else 12)


def load_live(symbol: str, interval: str, now: datetime | None = None, kd: Any = None) -> LiveData:
    from data.kite_client import KiteData     # local import: demo mode must work without kiteconnect installed

    now = now or now_ist()
    phase = session_phase(now)
    warnings: list[str] = []
    hit = cache.load_dataset(cache.candles_name(symbol, interval)) if interval in CACHED_INTERVALS else None
    df, candle_src = None, "kite"

    if phase == "pre_open" and hit is not None:
        df, candle_src = hit[0], "cache"
    else:
        try:
            kd = kd or KiteData()
            df = _fetch_candles(kd, symbol, interval)
        except Exception as exc:  # noqa: BLE001
            log.exception("Kite candle fetch failed")
            if hit is None:
                raise
            df, candle_src = hit[0], "cache"
            warnings.append(f"Kite unavailable ({type(exc).__name__}) - showing cached candles from {hit[1].get('fetched_at', '?')}")

    chain_src, lot = "kite", None
    try:
        kd = kd or KiteData()
        res = koc.fetch_option_chain(kd.kite, symbol, now=now)
        chain, spot, lot = res.chain, res.spot, res.lot_size
        if res.baseline_date != now.date():
            warnings.append("No OI baseline for today" + (f" - change-in-OI is vs {res.baseline_date}" if res.baseline_date
                            else " - change-in-OI shown as 0") + ". Run the morning job before the open.")
    except Exception as exc:  # noqa: BLE001
        log.exception("Kite option chain failed; falling back to NSE")
        from data import nse
        chain, spot, _ = nse.option_chain(symbol)
        chain_src = "nse-fallback"
        warnings.append(f"Option chain from NSE fallback (Kite chain failed: {type(exc).__name__}); change-in-OI is NSE's own")

    return LiveData(df, chain, float(spot), lot, read_fii_history(), phase, candle_src, chain_src, warnings)
