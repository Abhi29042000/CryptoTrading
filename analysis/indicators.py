import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, n=14) -> pd.Series:
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n=14) -> pd.Series:
    d = s.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + rs)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Session VWAP (resets each day)."""
    tp = (df.high + df.low + df.close) / 3
    day = df.index.date
    return (tp * df.volume).groupby(day).cumsum() / df.volume.groupby(day).cumsum()


def trend(df: pd.DataFrame) -> pd.Series:
    """+1 uptrend / -1 downtrend / 0 flat, from EMA20 vs EMA50 and slope."""
    e20, e50 = ema(df.close, 20), ema(df.close, 50)
    t = pd.Series(0, index=df.index)
    t[(e20 > e50) & (e20.diff() > 0)] = 1
    t[(e20 < e50) & (e20.diff() < 0)] = -1
    return t


def has_volume(df: pd.DataFrame) -> bool:
    """False for series with no usable volume (e.g. index spot candles), where VWAP is meaningless."""
    return "volume" in df and bool(pd.to_numeric(df["volume"], errors="coerce").fillna(0).sum() > 0)


def vwap_bands(df: pd.DataFrame, k1: float = 1.5, k2: float = 2.0) -> pd.DataFrame:
    """Session VWAP with volume-weighted standard-deviation bands (everything resets each calendar day).

    Typical price tp = (H+L+C)/3. Cumulative within the session:
        vwap = sum(v*tp) / sum(v)
        var  = sum(v*tp^2) / sum(v) - vwap^2      (volume-weighted variance, floored at 0)
        sd   = sqrt(var)
    Columns: vwap, sd, upper1, lower1 (vwap -/+ k1*sd), upper2, lower2 (vwap -/+ k2*sd).
    Bars before any volume has traded in the session are NaN. Uses only data up to each bar (no look-ahead)."""
    tp = (df.high + df.low + df.close) / 3
    day = df.index.date
    v = df.volume.astype(float)
    cv = v.groupby(day).cumsum().replace(0, np.nan)
    mean = (tp * v).groupby(day).cumsum() / cv
    var = ((tp ** 2) * v).groupby(day).cumsum() / cv - mean ** 2
    sd = np.sqrt(var.clip(lower=0))
    return pd.DataFrame({"vwap": mean, "sd": sd, "upper1": mean + k1 * sd, "lower1": mean - k1 * sd,
                         "upper2": mean + k2 * sd, "lower2": mean - k2 * sd}, index=df.index)
