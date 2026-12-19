"""NSE public endpoints: option chain + FII/DII.

NOTE: These are unofficial endpoints. NSE blocks bots aggressively, changes the JSON
shape occasionally, and may break this at any time. Keep requests infrequent (cache >= 1 min).
For production, use a licensed data vendor or Kite's option instruments + quotes.
"""
import time
import pandas as pd
import requests

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    s.get("https://www.nseindia.com", timeout=10)   # cookie priming is required
    time.sleep(0.5)
    return s


def option_chain(symbol="NIFTY", expiry: str | None = None) -> tuple[pd.DataFrame, float, list[str]]:
    """Returns (chain_df, underlying_value, expiry_list). expiry like '24-Dec-2026' (default nearest)."""
    s = _session()
    is_index = symbol.upper() in {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
    url = f"https://www.nseindia.com/api/option-chain-{'indices' if is_index else 'equities'}?symbol={symbol}"
    js = s.get(url, timeout=15).json()["records"]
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
    js = s.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=15).json()
    df = pd.DataFrame(js)
    out = {}
    for _, r in df.iterrows():
        cat = "fii_net" if "FII" in r["category"] or "FPI" in r["category"] else "dii_net"
        out[cat] = float(r["netValue"])
        out["date"] = pd.to_datetime(r["date"], format="%d-%b-%Y")
    return pd.DataFrame([out])


def store_fii_dii(path="fii_dii_history.csv") -> pd.DataFrame:
    new = fii_dii()
    try:
        old = pd.read_csv(path, parse_dates=["date"])
        new = pd.concat([old, new]).drop_duplicates("date", keep="last")
    except FileNotFoundError:
        pass
    new.sort_values("date").to_csv(path, index=False)
    return new
