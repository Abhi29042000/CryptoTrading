"""Indicators for the `trend_follow` strategy: Supertrend, MACD, strict SMA, Wilder RMA, and the 4h higher-timeframe
resample + no-look-ahead merge. Pure functions of a DataFrame; no config, no network, no order code.

Conventions (same as the rest of the project):
  * the index is the candle's OPEN time (UTC); every value at row i uses rows <= i only (causal);
  * warm-up rows are NaN, never a half-converged number: a NaN anywhere makes the strategy's check fail, so no signal can
    fire before every indicator is valid.

Reused from analysis/indicators.py (not redefined): ema, atr, rsi, adx. Those start from bar 0 with no NaN warm-up, so
`valid_after()` below is how the strategy masks them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------------------------- basics
def sma(s: pd.Series, n: int) -> pd.Series:
    """Simple moving average; NaN until n values exist (the project's `vol_ma` is valid from 5 bars - too loose here)."""
    return s.rolling(n, min_periods=n).mean()


def valid_after(s: pd.Series, n: int) -> pd.Series:
    """Blank the first `n` rows: for indicators that are numerically defined from bar 0 but not converged / meaningful yet."""
    out = s.copy()
    out.iloc[:n] = np.nan
    return out


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing, seeded with the SMA of the first n values (textbook). NaN before the seed; a NaN input restarts it."""
    v = s.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    run, acc = 0, 0.0
    for i, x in enumerate(v):
        if not np.isfinite(x):
            run, acc = 0, 0.0
            continue
        if run < n:                                   # still collecting the seed window
            run += 1
            acc += x
            if run == n:
                out[i] = acc / n
        else:
            out[i] = (out[i - 1] * (n - 1) + x) / n
    return pd.Series(out, index=s.index)


def atr_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Textbook ATR: Wilder RMA of the true range, valid from the n-th bar."""
    return rma(true_range(df), n)


# ---------------------------------------------------------------------------------------------- Supertrend
def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """Supertrend (ATR bands around hl2, bands only ever tighten while the trend holds).

    Columns: st_line (the stop level), st_dir (+1 up / -1 down, NaN while invalid), st_flip (+1 flipped up on this bar,
    -1 flipped down, 0 none). The line sits BELOW price in an uptrend and ABOVE it in a downtrend.
    A flip happens when a bar CLOSES beyond the opposite band, so it is known at that bar's close and no earlier.
    The first valid bar picks its direction from close vs hl2; that choice is irrelevant after a few bars and the strategy
    ignores the warm-up anyway."""
    h, l, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    a = atr_wilder(df, period).to_numpy()
    hl2 = (h + l) / 2.0
    ub, lb = hl2 + mult * a, hl2 - mult * a
    n = len(c)
    fu, fl = np.full(n, np.nan), np.full(n, np.nan)
    line, direction, flip = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    started = False
    for i in range(n):
        if not (np.isfinite(a[i]) and np.isfinite(c[i])):
            started = False
            continue
        if not started:
            fu[i], fl[i] = ub[i], lb[i]
            d = 1.0 if c[i] >= hl2[i] else -1.0
            started = True
        else:
            fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
            d = direction[i - 1]
            if d == 1.0 and c[i] < fl[i]:
                d = -1.0
            elif d == -1.0 and c[i] > fu[i]:
                d = 1.0
            if d != direction[i - 1]:
                flip[i] = d
        direction[i] = d
        line[i] = fl[i] if d == 1.0 else fu[i]
    return pd.DataFrame({"st_line": line, "st_dir": direction, "st_flip": flip}, index=df.index)


# ---------------------------------------------------------------------------------------------- MACD
def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line, histogram. EMAs use the project's recurrence (ewm, adjust=False). Valid once the slow EMA and the
    signal EMA have had their full length (slow + signal - 2 rows of warm-up are NaN)."""
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    out = pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig}, index=close.index)
    out.iloc[: slow + signal - 2] = np.nan
    return out


# ---------------------------------------------------------------------------------------------- higher timeframe
def bar_seconds_of(index: pd.DatetimeIndex) -> int:
    if len(index) < 2:
        raise ValueError("need at least 2 candles to infer the bar length")
    return int(pd.Series(index).diff().dropna().dt.total_seconds().median())


def resample_complete(df: pd.DataFrame, htf_seconds: int, bar_seconds: int | None = None) -> pd.DataFrame:
    """Build higher-timeframe candles (bins anchored at 00:00 UTC) from lower-timeframe ones, keeping ONLY bins that are
    complete: all htf_seconds/bar_seconds source candles present. A partial first bin, the still-forming last bin and any
    bin with a missing candle are dropped, so a HTF value is never built from a candle that has not closed or has a hole.
    The result is indexed by the HTF candle's OPEN time."""
    bs = bar_seconds or bar_seconds_of(df.index)
    if htf_seconds % bs:
        raise ValueError(f"{htf_seconds}s is not a whole number of {bs}s candles")
    need = htf_seconds // bs
    rs = df[OHLCV].resample(f"{htf_seconds}s", origin="epoch", label="left", closed="left")
    out = rs.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    count = rs["close"].count()
    out = out[count == need]
    out.index.name = df.index.name
    return out


def align_htf(htf: pd.DataFrame | pd.Series, ltf_index: pd.DatetimeIndex, htf_seconds: int) -> pd.DataFrame | pd.Series:
    """Put higher-timeframe values onto lower-timeframe rows WITHOUT look-ahead.

    A HTF candle that opened at b closes at b + htf_seconds, so its value (including every indicator computed on it) becomes
    usable from the first lower-timeframe bar that OPENS at or after b + htf_seconds - one bar later than the earliest moment
    it is technically known, deliberately. A bar inside a still-forming HTF candle therefore only ever sees the PREVIOUS
    closed candle. If the newest available HTF value is more than one HTF candle old (a dropped / missing HTF candle), the
    result is NaN rather than a stale number."""
    td = pd.Timedelta(seconds=htf_seconds)
    if len(htf) == 0:
        nan = np.full((len(ltf_index),) + (() if isinstance(htf, pd.Series) else (htf.shape[1],)), np.nan)
        return pd.Series(nan, index=ltf_index, name=htf.name) if isinstance(htf, pd.Series) else pd.DataFrame(nan, index=ltf_index, columns=htf.columns)
    avail = htf.index + td
    pos = avail.searchsorted(ltf_index, side="right") - 1
    ok = pos >= 0
    safe = np.where(ok, pos, 0)
    age = ltf_index - avail[safe]
    ok = ok & (age < td)
    if isinstance(htf, pd.Series):
        vals = htf.to_numpy(dtype=float)[safe]
        return pd.Series(np.where(ok, vals, np.nan), index=ltf_index, name=htf.name)
    vals = htf.to_numpy(dtype=float)[safe]
    vals[~ok] = np.nan
    return pd.DataFrame(vals, index=ltf_index, columns=htf.columns)
