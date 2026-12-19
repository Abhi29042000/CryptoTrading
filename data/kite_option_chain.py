"""Option chain built from Kite Connect (primary source; data/nse.py is only a fallback).

    kite.instruments("NFO")  -> filter by underlying + expiry -> list of CE/PE contracts
    kite.quote([...])        -> batched (<=500 per call) -> oi, last_price
    change in OI             -> current OI minus the saved per-day baseline (data/oi_snapshots.py)

Output matches nse.option_chain's DataFrame schema:
    strike, ce_oi, ce_chg_oi, ce_ltp, pe_oi, pe_chg_oi, pe_ltp
plus the spot, the lot size and the list of expiries (ChainResult).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

import config
from data import instruments, oi_snapshots
from data.retry import call_with_retry
from data.trading_calendar import is_trading_day, now_ist

log = logging.getLogger(__name__)
CHAIN_COLUMNS = ["strike", "ce_oi", "ce_chg_oi", "ce_ltp", "pe_oi", "pe_chg_oi", "pe_ltp"]


@dataclass
class ChainResult:
    chain: pd.DataFrame            # CHAIN_COLUMNS
    spot: float
    expiries: list[date]           # all listed expiries >= today, ascending
    expiry: date                   # the one used
    lot_size: int
    baseline_date: date | None     # snapshot the OI change was measured against (None = no baseline, change is 0)

    def as_nse_tuple(self) -> tuple[pd.DataFrame, float, list[str]]:
        """Same shape as nse.option_chain(): (chain_df, spot, expiry_list)."""
        return self.chain, self.spot, [f"{e:%d-%b-%Y}" for e in self.expiries]


def chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def select_contracts(inst: pd.DataFrame, symbol: str, today: date, expiry: date | str | None = None
                     ) -> tuple[pd.DataFrame, list[date], date]:
    """Option contracts of `symbol` for one expiry. Returns (contracts, expiries>=today, chosen_expiry)."""
    opts = inst[(inst["name"] == symbol) & (inst["instrument_type"].isin(["CE", "PE"]))].copy()
    if "segment" in opts:
        opts = opts[opts["segment"].astype(str).str.contains("OPT")]
    if opts.empty:
        raise ValueError(f"No NFO option contracts found for {symbol}")
    opts["expiry"] = pd.to_datetime(opts["expiry"])
    exps = sorted({d.date() for d in opts["expiry"].dropna() if d.date() >= today})
    if not exps:
        raise ValueError(f"No unexpired {symbol} option expiries as of {today}")
    if expiry is None:
        chosen = exps[0]                                   # nearest
    else:
        chosen = pd.Timestamp(expiry).date()
        if chosen not in exps:
            raise ValueError(f"{symbol} has no expiry {chosen}; available: {[str(e) for e in exps[:6]]}")
    return opts[opts["expiry"].dt.date == chosen], exps, chosen


def quote_in_batches(kite: Any, keys: list[str], batch: int = config.KITE_QUOTE_BATCH) -> dict[str, dict]:
    """kite.quote() in chunks of at most `batch` (Kite's limit is 500 instruments per call)."""
    out: dict[str, dict] = {}
    for part in chunks(keys, min(batch, config.KITE_QUOTE_BATCH)):
        out.update(call_with_retry(kite.quote, part))
    return out


def assemble_chain(contracts: pd.DataFrame, quotes: dict[str, dict]) -> pd.DataFrame:
    """Pivot per-contract quotes into one row per strike (oi/ltp for CE and PE)."""
    rows = []
    for c in contracts.itertuples():
        q = quotes.get(f"NFO:{c.tradingsymbol}")
        if q is None:
            continue
        side = c.instrument_type.lower()
        rows.append({"strike": float(c.strike), f"{side}_oi": int(q.get("oi") or 0),
                     f"{side}_ltp": float(q.get("last_price") or 0.0)})
    if not rows:
        raise ValueError("Kite returned no quotes for the selected contracts")
    df = pd.DataFrame(rows).groupby("strike", as_index=True).sum(min_count=1).fillna(0).reset_index()
    for col in ("ce_oi", "pe_oi", "ce_ltp", "pe_ltp"):
        if col not in df:
            df[col] = 0
    df[["ce_oi", "pe_oi"]] = df[["ce_oi", "pe_oi"]].astype("int64")
    return df.sort_values("strike").reset_index(drop=True)


def fetch_raw_chain(kite: Any, symbol: str, expiry: date | str | None = None, today: date | None = None,
                    strike_window: int | None = None, cache_dir: Path | None = None,
                    write_cache: bool = True) -> ChainResult:
    """Chain with OI/LTP only (chg_oi columns are 0). `strike_window` keeps N strikes either side of ATM
    to cut quote calls; default is the full chain."""
    symbol = symbol.upper()
    today = today or now_ist().date()
    inst = instruments.load_instruments(kite, "NFO", cache_dir, write_cache)
    contracts, exps, chosen = select_contracts(inst, symbol, today, expiry)
    spot_key = config.INDEX_SPOT_SYMBOLS[symbol]
    spot = float(call_with_retry(kite.ltp, [spot_key])[spot_key]["last_price"])
    if strike_window is not None:
        step = config.STRIKE_STEPS.get(symbol, 50)
        atm = round(spot / step) * step
        contracts = contracts[(contracts.strike - atm).abs() <= strike_window * step]
    keys = [f"NFO:{t}" for t in contracts.tradingsymbol]
    log.info("Kite chain %s %s: %d contracts in %d quote call(s)", symbol, chosen, len(keys),
             -(-len(keys) // config.KITE_QUOTE_BATCH))
    df = assemble_chain(contracts, quote_in_batches(kite, keys))
    df["ce_chg_oi"] = 0
    df["pe_chg_oi"] = 0
    lot = int(contracts["lot_size"].iloc[0]) if "lot_size" in contracts and len(contracts) else config.LOT_SIZES[symbol]
    return ChainResult(df[CHAIN_COLUMNS], spot, exps, chosen, lot, None)


def fetch_option_chain(kite: Any, symbol: str, expiry: date | str | None = None, today: date | None = None,
                       baseline_mode: str = "auto", snap_dir: Path | None = None, strike_window: int | None = None,
                       cache_dir: Path | None = None, now: datetime | None = None) -> ChainResult:
    """Full chain with change-in-OI against the saved baseline (see oi_snapshots.load_baseline).

    If no baseline exists for today and we're fetching before the market opens (OI == previous close), the
    current OI is stored as today's baseline so later intraday fetches have something to diff against."""
    now = now or now_ist()
    today = today or now.date()
    res = fetch_raw_chain(kite, symbol, expiry, today, strike_window, cache_dir)
    base, base_date = oi_snapshots.load_baseline(symbol, res.expiry, today, baseline_mode, snap_dir)
    if base is None:
        log.warning("No OI baseline for %s %s - change-in-OI shown as 0. The morning job (jobs/morning.py) saves one "
                    "before the open.", symbol, res.expiry)
    res.chain = oi_snapshots.compute_oi_change(res.chain, base)[CHAIN_COLUMNS]
    res.baseline_date = base_date
    if baseline_mode == "auto" and base_date != today and is_trading_day(today) and now.time() < config.MARKET_OPEN:
        oi_snapshots.save_baseline_from_chain(res.chain, symbol, res.expiry, today, snap_dir)
    return res


def option_chain(kite: Any, symbol: str = "NIFTY", expiry: str | None = None) -> tuple[pd.DataFrame, float, list[str]]:
    """Drop-in for nse.option_chain(): (chain_df, spot, expiry_strings). expiry like '24-Dec-2026' or ISO date."""
    exp = pd.Timestamp(expiry).date() if expiry else None
    return fetch_option_chain(kite, symbol, exp).as_nse_tuple()
