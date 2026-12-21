"""Support / resistance via swing-pivot clustering + classic floor pivots."""
import numpy as np
import pandas as pd
from .indicators import atr


def swing_points(df: pd.DataFrame, left=5, right=5) -> tuple[pd.Series, pd.Series]:
    """Fractal pivots: a high higher than `left` bars before and `right` after (and vice versa for lows)."""
    win = left + right + 1
    hi = df.high.rolling(win, center=True).max()
    lo = df.low.rolling(win, center=True).min()
    return df.high[df.high == hi].dropna(), df.low[df.low == lo].dropna()


def support_resistance(df: pd.DataFrame, left=5, right=5, tol_atr=0.5, min_touches=2, max_levels=8) -> pd.DataFrame:
    """Cluster swing highs/lows that sit within tol_atr * ATR of each other. More touches -> stronger level.
    Returns DataFrame[level, touches, kind('support'|'resistance'), strength] relative to the last close."""
    highs, lows = swing_points(df, left, right)
    pts = np.sort(np.r_[highs.values, lows.values])
    if len(pts) == 0:
        return pd.DataFrame(columns=["level", "touches", "kind", "strength"])
    tol = float(atr(df).iloc[-1]) * tol_atr
    clusters, cur = [], [pts[0]]
    for p in pts[1:]:
        if p - np.mean(cur) <= tol:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)
    last = df.close.iloc[-1]
    rows = [dict(level=float(np.mean(c)), touches=len(c)) for c in clusters if len(c) >= min_touches]
    out = pd.DataFrame(rows, columns=["level", "touches"])
    if out.empty:
        return out.assign(kind=[], strength=[])
    out["kind"] = np.where(out.level < last, "support", "resistance")
    out["strength"] = pd.cut(out.touches, [0, 2, 4, 999], labels=["weak", "medium", "strong"])
    # keep the strongest, then sort by proximity to price
    out = out.sort_values("touches", ascending=False).head(max_levels)
    return out.reindex((out.level - last).abs().sort_values().index).reset_index(drop=True)


def floor_pivots(prev_high: float, prev_low: float, prev_close: float) -> dict:
    p = (prev_high + prev_low + prev_close) / 3
    return {"R3": prev_high + 2 * (p - prev_low), "R2": p + (prev_high - prev_low), "R1": 2 * p - prev_low,
            "P": p, "S1": 2 * p - prev_high, "S2": p - (prev_high - prev_low), "S3": prev_low - 2 * (prev_high - p)}


def nearest(levels: pd.DataFrame, price: float):
    """(nearest support below, nearest resistance above) or None."""
    lv = levels["level"].to_numpy(dtype=float)           # numpy: ~50x faster than boolean-indexing a DataFrame per bar
    below, above = lv[lv < price], lv[lv > price]
    return (below.max() if below.size else None), (above.min() if above.size else None)
