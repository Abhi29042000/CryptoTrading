"""Rules for the VWAP intraday strategies (vwap_pullback, vwap_reclaim, vwap_reversion, orb_vwap).

Everything here is vectorised and causal: the value for bar i only uses bars <= i of the same session, so the same
arrays serve the live signal, the chart history scan and the backtest. Results are cached on ctx.attrs.

Session filters applied to every strategy (all times IST, on the bar's OPEN time):
  * intraday timeframes only (median bar <= 4h) - disabled on "day"
  * not before 09:20 (first 5 minutes) and not at/after 15:00
  * chop filter: more than VWAP_MAX_CROSSES close-vs-VWAP side changes so far this session -> no signal
  * at most VWAP_MAX_SIGNALS_PER_SIDE trigger bars per session per side (counted per strategy)
  * needs volume (index spot has none -> use futures candles)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

VWAP_STRATEGIES = ("vwap_pullback", "vwap_reclaim", "vwap_reversion", "orb_vwap")
INTRADAY_MAX_BAR_MINUTES = 240
ORB_MAX_BAR_MINUTES = 15


def minutes_of_day(index: pd.DatetimeIndex) -> np.ndarray:
    idx = index.tz_convert(config.TIMEZONE) if index.tz is not None else index
    return (idx.hour * 60 + idx.minute).to_numpy()


def session_keys(index: pd.DatetimeIndex) -> np.ndarray:
    idx = index.tz_convert(config.TIMEZONE) if index.tz is not None else index
    return np.asarray(idx.date)


def bar_minutes(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return float("nan")
    return float(pd.Series(index).diff().median().total_seconds() / 60)       # unit-safe (index may be ns/us/s)


def is_intraday(index: pd.DatetimeIndex) -> bool:
    bm = bar_minutes(index)
    return bool(bm == bm and bm <= INTRADAY_MAX_BAR_MINUTES)


def status(df: pd.DataFrame, strategy: str | None = None) -> str | None:
    """None if the VWAP strategies can run on this series, else the reason they are disabled."""
    if not is_intraday(df.index):
        return "VWAP strategies are intraday only - they are disabled on the daily timeframe."
    if "volume" not in df or not pd.to_numeric(df["volume"], errors="coerce").fillna(0).sum() > 0:
        return ("Volume is zero or missing in this series (index spot candles carry no volume), so VWAP is meaningless. "
                "Use futures candles.")
    if strategy == "orb_vwap" and bar_minutes(df.index) > ORB_MAX_BAR_MINUTES:
        return f"orb_vwap needs bars of {ORB_MAX_BAR_MINUTES} minutes or less (the opening range is {config.ORB_MINUTES} minutes)."
    return None


def in_trading_window(index: pd.DatetimeIndex) -> np.ndarray:
    """True for bars opening at/after 09:20 and before 15:00 IST."""
    tod = minutes_of_day(index)
    open_m = config.MARKET_OPEN.hour * 60 + config.MARKET_OPEN.minute
    last_m = config.VWAP_LAST_SIGNAL_TIME.hour * 60 + config.VWAP_LAST_SIGNAL_TIME.minute
    return (tod >= open_m + config.VWAP_SKIP_FIRST_MINUTES) & (tod < last_m)


def cross_counts(ctx: pd.DataFrame) -> pd.Series:
    """Cumulative number of times the close has switched side of VWAP so far in the session (chop measure)."""
    sess = session_keys(ctx.index)
    side = np.sign(ctx.close - ctx.vwap).replace(0, np.nan)
    side = side.groupby(sess).ffill()
    prev = side.groupby(sess).shift(1)
    cross = ((side != prev) & prev.notna() & side.notna()).astype(int)
    return cross.groupby(sess).cumsum()


def _raw(ctx: pd.DataFrame, strategy: str, sess: np.ndarray) -> tuple[pd.Series, pd.Series]:
    o, h, l, c, v = ctx.open, ctx.high, ctx.low, ctx.close, ctx.volume
    a, vw = ctx.atr, ctx.vwap
    g = lambda s: s.groupby(sess)

    if strategy == "vwap_pullback":
        # trending vs VWAP (>= 2/3 of the last 6 closes on one side, VWAP sloping the same way), dip to VWAP, rejection candle
        share = g((c > vw).astype(float)).transform(lambda x: x.rolling(6, min_periods=4).mean())
        slope = vw - g(vw).shift(3)
        long = (share >= 0.66) & (slope > 0) & (l <= vw + 0.2 * a) & (c > vw) & (c > o)
        short = (share <= 0.34) & (slope < 0) & (h >= vw - 0.2 * a) & (c < vw) & (c < o)
    elif strategy == "vwap_reclaim":
        # >= 3 closes on the wrong side, then a decisive close back through VWAP on at least average volume
        below3 = g(g((c < vw).astype(float)).transform(lambda x: x.rolling(3, min_periods=3).min())).shift(1) == 1
        above3 = g(g((c > vw).astype(float)).transform(lambda x: x.rolling(3, min_periods=3).min())).shift(1) == 1
        long = below3 & (c > vw + 0.1 * a) & (c > o) & (v >= ctx.vol_ma)
        short = above3 & (c < vw - 0.1 * a) & (c < o) & (v >= ctx.vol_ma)
    elif strategy == "vwap_reversion":
        # VWAP roughly flat (range day); price tags the 2-sigma band and closes back inside it -> fade toward VWAP
        flat = (vw - g(vw).shift(5)).abs() <= 0.5 * a
        long = flat & (l <= ctx.vwap_l2) & (c > ctx.vwap_l2) & (c > o) & (c < vw)
        short = flat & (h >= ctx.vwap_u2) & (c < ctx.vwap_u2) & (c < o) & (c > vw)
    elif strategy == "orb_vwap":
        tod = minutes_of_day(ctx.index)
        open_m = config.MARKET_OPEN.hour * 60 + config.MARKET_OPEN.minute
        in_or = pd.Series(tod < open_m + config.ORB_MINUTES, index=ctx.index)
        done = pd.Series(tod >= open_m + config.ORB_MINUTES, index=ctx.index)
        orh = g(h.where(in_or)).transform("max")
        orl = g(l.where(in_or)).transform("min")
        big = v > 1.2 * ctx.vol_ma
        long = done & (c > orh) & (c.shift(1) <= orh) & (c > vw) & big
        short = done & (c < orl) & (c.shift(1) >= orl) & (c < vw) & big
    else:
        raise ValueError(f"not a VWAP strategy: {strategy}")
    return long.fillna(False).astype(bool), short.fillna(False).astype(bool)


def triggers(ctx: pd.DataFrame, strategy: str) -> tuple[pd.Series, pd.Series]:
    """(long, short) boolean Series: bars on which `strategy` may signal, after every session filter and the per-side cap."""
    cache = ctx.attrs.setdefault("_vwap_triggers", {})
    if strategy in cache:
        return cache[strategy]
    if status(ctx, strategy) is not None or "vwap_l2" not in ctx:
        empty = pd.Series(False, index=ctx.index)
        cache[strategy] = (empty, empty)
        return cache[strategy]
    sess = session_keys(ctx.index)
    ok = pd.Series(in_trading_window(ctx.index), index=ctx.index) & (cross_counts(ctx) <= config.VWAP_MAX_CROSSES) & ctx.vwap.notna()
    out = []
    for raw in _raw(ctx, strategy, sess):
        sig = raw & ok
        n = sig.astype(int)
        prior = n.groupby(sess).cumsum() - n                  # trigger bars earlier in this session
        out.append(sig & (prior < config.VWAP_MAX_SIGNALS_PER_SIDE))
    cache[strategy] = (out[0], out[1])
    return cache[strategy]
