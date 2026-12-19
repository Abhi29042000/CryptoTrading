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
