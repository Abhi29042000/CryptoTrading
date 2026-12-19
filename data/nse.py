"""NSE public endpoints: FII/DII + participant-wise OI archive, and a FALLBACK option chain.

The option chain here is a fallback only - the primary source is data/kite_option_chain.py. NSE's website
JSON endpoints are unofficial: NSE blocks bots aggressively, changes the JSON shape occasionally, and may
break this at any time. Keep requests infrequent. The participant-wise OI file comes from NSE's daily archive.
"""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from datetime import date

import pandas as pd
import requests

import config
from data import cache
from data.retry import call_with_retry

log = logging.getLogger(__name__)
ARCHIVE_PARTICIPANT_OI = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv"

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    call_with_retry(s.get, "https://www.nseindia.com", timeout=10)   # cookie priming is required
    time.sleep(0.5)
    return s


def option_chain(symbol="NIFTY", expiry: str | None = None) -> tuple[pd.DataFrame, float, list[str]]:
    """FALLBACK option chain from NSE's website. Returns (chain_df, underlying_value, expiry_list).
    expiry like '24-Dec-2026' (default nearest). Prefer data.kite_option_chain.option_chain()."""
    log.warning("Using NSE website option chain for %s as a FALLBACK (Kite option chain unavailable); "
                "this unofficial endpoint can break or block at any time.", symbol)
    s = _session()
    is_index = symbol.upper() in {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
    url = f"https://www.nseindia.com/api/option-chain-{'indices' if is_index else 'equities'}?symbol={symbol}"
    js = call_with_retry(lambda: s.get(url, timeout=15).json()["records"])
    expiries = js["expiryDates"]
    expiry = expiry or expiries[0]
    rows = []
    for r in js["data"]:
        if r["expiryDate"] != expiry:
            continue
        ce, pe = r.get("CE", {}), r.get("PE", {})
        rows.append(dict(
            strike=r["strikePrice"],
            ce_oi=ce.get("openInterest", 0), ce_chg_oi=ce.get("changeinOpenInterest", 0), ce_ltp=ce.get("lastPrice", 0),
            ce_iv=ce.get("impliedVolatility", 0),
            pe_oi=pe.get("openInterest", 0), pe_chg_oi=pe.get("changeinOpenInterest", 0), pe_ltp=pe.get("lastPrice", 0),
            pe_iv=pe.get("impliedVolatility", 0),
        ))
    return pd.DataFrame(rows).sort_values("strike").reset_index(drop=True), js["underlyingValue"], expiries


def fii_dii() -> pd.DataFrame:
    """Latest FII/DII cash-market provisional figures (Rs crore). NSE exposes ~the latest day only;
    append each day to a CSV (see store_fii_dii) to build history."""
    s = _session()
    js = call_with_retry(lambda: s.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=15).json())
    df = pd.DataFrame(js)
    out = {}
    for _, r in df.iterrows():
        cat = "fii_net" if "FII" in r["category"] or "FPI" in r["category"] else "dii_net"
        out[cat] = float(r["netValue"])
        out["date"] = pd.to_datetime(r["date"], format="%d-%b-%Y")
    return pd.DataFrame([out])


def append_history(new: pd.DataFrame, path, key: list[str]) -> pd.DataFrame:
    """Append `new` to the CSV at `path`, dropping duplicates on `key` (latest wins), sorted by date."""
    path = str(path)
    try:
        old = pd.read_csv(path, parse_dates=["date"])
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(key, keep="last")
    except FileNotFoundError:
        pass
    new = new.sort_values(key).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def store_fii_dii(path=None) -> pd.DataFrame:
    path = path or config.FII_DII_CSV
    out = append_history(fii_dii(), path, ["date"])
    cache.touch_csv_meta(Path(path), "nse fiidiiTradeReact", len(out))
    return out


# ---------------------------------------------------------------- participant-wise F&O OI (official archive)
_PARTICIPANT_COLS = {
    "future index long": "idx_fut_long", "future index short": "idx_fut_short",
    "option index call long": "idx_call_long", "option index put long": "idx_put_long",
    "option index call short": "idx_call_short", "option index put short": "idx_put_short",
}


def parse_participant_oi(text: str, day: date) -> pd.DataFrame:
    """Parse NSE's fao_participant_oi_DDMMYYYY.csv. The file starts with a title line, then the header
    (Client Type, Future Index Long, ...) and rows Client / DII / FII / Pro / TOTAL.
    Returns long format: date, client, idx_fut_long/short, idx_call_long/short, idx_put_long/short (+ net columns)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    start = next(i for i, ln in enumerate(lines) if ln.lower().lstrip('"').startswith("client type"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"client type": "client", **_PARTICIPANT_COLS})
    df["client"] = df["client"].astype(str).str.strip().str.upper()
    df = df[df["client"] != "TOTAL"]
    keep = ["client", *_PARTICIPANT_COLS.values()]
    df = df[keep].copy()
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="raise").astype("int64")
    df["idx_fut_net"] = df.idx_fut_long - df.idx_fut_short
    df["idx_call_net"] = df.idx_call_long - df.idx_call_short
    df["idx_put_net"] = df.idx_put_long - df.idx_put_short
    df.insert(0, "date", pd.Timestamp(day))
    return df.reset_index(drop=True)


def fetch_participant_oi(day: date) -> pd.DataFrame:
    """Download + parse the archive file for `day` (published after the close of that session)."""
    url = ARCHIVE_PARTICIPANT_OI.format(d=day)

    def _get() -> str:
        r = requests.get(url, headers={**_HEADERS, "Accept": "text/csv,*/*"}, timeout=20)
        r.raise_for_status()
        return r.text

    return parse_participant_oi(call_with_retry(_get), day)


def store_participant_oi(day: date, path=None) -> pd.DataFrame:
    path = path or config.FII_DII_DERIV_CSV
    out = append_history(fetch_participant_oi(day), path, ["date", "client"])
    cache.touch_csv_meta(Path(path), "nse archive fao_participant_oi", len(out))
    return out
