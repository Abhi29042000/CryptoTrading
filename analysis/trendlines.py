"""Auto trend lines from swing pivots.

Support line  = through swing LOWS, no candle low may close-break it (rising = uptrend, falling = downtrend).
Resistance line = through swing HIGHS, no candle high may poke through it.
Of all valid pivot pairs among the most recent pivots, the one touched most often wins (ties: most recent).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .indicators import atr
from .levels import swing_points


def _best_line(pos: np.ndarray, piv: np.ndarray, series: np.ndarray, side: int, tol: float, n: int):
    """side=+1 resistance (highs), -1 support (lows). pos/piv = pivot bar positions / prices. Returns dict or None."""
    best = None
    for a, b in combinations(range(len(pos)), 2):
        x0, x1 = pos[a], pos[b]
        if x1 - x0 < 3:
            continue
        slope = (piv[b] - piv[a]) / (x1 - x0)
        xs = np.arange(x0, n)
        line = piv[a] + slope * (xs - x0)
        if np.any(side * (series[x0:n] - line) > tol):           # price broke through the line -> invalid
            continue
        touches = int(np.sum(np.abs(piv - (piv[a] + slope * (pos - x0))) <= tol))
        key = (touches, x1)
        if best is None or key > best[0]:
            best = (key, dict(x0=int(x0), y0=float(piv[a]), x1=n - 1, y1=float(line[-1]), touches=touches, slope=float(slope)))
    return best[1] if best else None


def trend_lines(df: pd.DataFrame, left=3, right=3, lookback=150, max_pivots=6, tol_atr=0.15) -> list[dict]:
    """Return up to two lines: [{kind:'support'|'resistance', t0, y0, t1, y1, touches, slope, direction}]."""
    d = df.tail(lookback)
    if len(d) < 20:
        return []
    highs, lows = swing_points(d, left, right)
    tol = float(atr(d).iloc[-1]) * tol_atr
    if not np.isfinite(tol) or tol <= 0:
        return []
    idx = {t: i for i, t in enumerate(d.index)}
    n, out = len(d), []
    for kind, piv, series, side in (("resistance", highs, d.high.to_numpy(float), 1), ("support", lows, d.low.to_numpy(float), -1)):
        piv = piv.tail(max_pivots)
        if len(piv) < 2:
            continue
        ln = _best_line(np.array([idx[t] for t in piv.index]), piv.to_numpy(float), series, side, tol, n)
        if ln:
            out.append(dict(kind=kind, t0=d.index[ln["x0"]], y0=ln["y0"], t1=d.index[-1], y1=ln["y1"], touches=ln["touches"],
                            slope=ln["slope"], direction="rising" if ln["slope"] > 0 else "falling" if ln["slope"] < 0 else "flat"))
    return out
