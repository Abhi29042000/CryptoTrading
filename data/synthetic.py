"""Synthetic OHLC + option chain + FII/DII so the app runs without any credentials (demo mode)."""
import numpy as np
import pandas as pd


def make_ohlc(n=300, start=22000.0, freq="15min", seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01 09:15", periods=n, freq=freq)
    # trending + mean reverting regime mix
    drift = np.sin(np.linspace(0, 6 * np.pi, n)) * 6
    ret = rng.normal(0, 18, n) + drift
    close = start + np.cumsum(ret)
    open_ = np.r_[start, close[:-1]] + rng.normal(0, 4, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 10, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 10, n))
    vol = rng.integers(1000, 9000, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def make_option_chain(spot: float, step=50, n=15, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    atm = round(spot / step) * step
    strikes = np.arange(atm - n * step, atm + (n + 1) * step, step)
    rows = []
    for k in strikes:
        dist = (k - spot) / step
        ce_oi = int(max(1, rng.normal(900_000, 150_000) * np.exp(-((dist - 4) ** 2) / 40)))
        pe_oi = int(max(1, rng.normal(900_000, 150_000) * np.exp(-((dist + 4) ** 2) / 40)))
        rows.append(dict(strike=k, ce_oi=ce_oi, ce_chg_oi=int(rng.normal(0, 90_000)), ce_ltp=max(1, spot - k) + 40 * np.exp(-abs(dist) / 6),
                         pe_oi=pe_oi, pe_chg_oi=int(rng.normal(0, 90_000)), pe_ltp=max(1, k - spot) + 40 * np.exp(-abs(dist) / 6)))
    return pd.DataFrame(rows)


def make_fii_dii(days=10, seed=5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    fii = rng.normal(-300, 1800, days).round(2)
    dii = rng.normal(500, 1200, days).round(2)
    return pd.DataFrame({"date": d, "fii_net": fii, "dii_net": dii})


def make_btc(n=900, start=50_000.0, freq="15min", seed=11) -> pd.DataFrame:
    """Synthetic 24/7 BTC candles (tz-aware UTC) with OI and funding columns, for the crypto Demo mode. NOT market data."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor(freq), periods=n, freq=freq)
    drift = np.sin(np.linspace(0, 10 * np.pi, n)) * 25
    close = start + np.cumsum(rng.normal(0, 70, n) + drift)
    open_ = np.r_[start, close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 35, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 35, n))
    oi = 900 + np.cumsum(rng.normal(0, 2.0, n))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": rng.integers(20_000, 200_000, n).astype(float),
                         "oi": oi, "funding_pct": np.clip(0.01 + np.cumsum(rng.normal(0, 0.0004, n)), -0.05, 0.08)}, index=idx)
