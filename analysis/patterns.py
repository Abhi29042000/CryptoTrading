"""Candlestick pattern recognition (pure pandas, no TA-Lib needed).

detect_patterns(df) returns a DataFrame indexed like df with:
  - one boolean column per pattern
  - 'bias'   : +1 bullish / -1 bearish / 0 neutral/indecision (net of patterns on that bar)
  - 'names'  : comma-separated pattern names on that bar
  - 'strength': 1-3 (3 = multi-candle reversal patterns, strongest)

Patterns are *context-sensitive*: hammer/hanging-man and star variants are only labelled
bullish/bearish when the preceding trend supports it (a hammer in an uptrend is a hanging man).
"""
import numpy as np
import pandas as pd
from .indicators import trend

# name -> (bias, strength)
META = {
    "doji": (0, 1), "dragonfly_doji": (1, 1), "gravestone_doji": (-1, 1),
    "hammer": (1, 2), "inverted_hammer": (1, 1), "hanging_man": (-1, 2), "shooting_star": (-1, 2),
    "bullish_marubozu": (1, 2), "bearish_marubozu": (-1, 2),
    "bullish_engulfing": (1, 3), "bearish_engulfing": (-1, 3),
    "bullish_harami": (1, 2), "bearish_harami": (-1, 2),
    "piercing_line": (1, 2), "dark_cloud_cover": (-1, 2),
    "morning_star": (1, 3), "evening_star": (-1, 3),
    "three_white_soldiers": (1, 3), "three_black_crows": (-1, 3),
    "tweezer_bottom": (1, 2), "tweezer_top": (-1, 2),
}


def detect_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df.open, df.high, df.low, df.close
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    avg_body = body.rolling(10, min_periods=3).mean()
    bull, bear = c > o, c < o
    tr = trend(df).shift(1)      # trend *before* the current bar
    up_tr, dn_tr = tr > 0, tr < 0

    small = body <= 0.35 * avg_body
    big = body >= 1.3 * avg_body
    tiny = body <= 0.1 * rng

    P = pd.DataFrame(False, index=df.index, columns=list(META))

    # --- single candle ---
    P["doji"] = tiny & (upper > 0.2 * rng) & (lower > 0.2 * rng)
    P["dragonfly_doji"] = tiny & (lower >= 0.6 * rng) & (upper <= 0.1 * rng)
    P["gravestone_doji"] = tiny & (upper >= 0.6 * rng) & (lower <= 0.1 * rng)

    hammer_shape = (lower >= 2 * body) & (upper <= 0.3 * body.clip(lower=0.01 * rng)) & (body > 0.1 * rng)
    star_shape = (upper >= 2 * body) & (lower <= 0.3 * body.clip(lower=0.01 * rng)) & (body > 0.1 * rng)
    P["hammer"] = hammer_shape & dn_tr
    P["hanging_man"] = hammer_shape & up_tr
    P["inverted_hammer"] = star_shape & dn_tr
    P["shooting_star"] = star_shape & up_tr

    P["bullish_marubozu"] = bull & big & (upper + lower <= 0.1 * rng)
    P["bearish_marubozu"] = bear & big & (upper + lower <= 0.1 * rng)

    # --- two candle ---
    po, pc, ph, pl = o.shift(), c.shift(), h.shift(), l.shift()
    pbody = body.shift()
    p_bull, p_bear = bull.shift(), bear.shift()
    P["bullish_engulfing"] = (p_bear == True) & bull & (o <= pc) & (c >= po) & (body > pbody) & dn_tr
    P["bearish_engulfing"] = (p_bull == True) & bear & (o >= pc) & (c <= po) & (body > pbody) & up_tr
    P["bullish_harami"] = (p_bear == True) & bull & (o > pc) & (c < po) & (body < pbody * 0.6) & dn_tr
    P["bearish_harami"] = (p_bull == True) & bear & (o < pc) & (c > po) & (body < pbody * 0.6) & up_tr
    mid_prev = (po + pc) / 2
    P["piercing_line"] = (p_bear == True) & bull & (o < pl) & (c > mid_prev) & (c < po) & dn_tr
    P["dark_cloud_cover"] = (p_bull == True) & bear & (o > ph) & (c < mid_prev) & (c > po) & up_tr
    tol = 0.1 * avg_body
    P["tweezer_bottom"] = ((l - pl).abs() <= tol) & (p_bear == True) & bull & dn_tr
    P["tweezer_top"] = ((h - ph).abs() <= tol) & (p_bull == True) & bear & up_tr

    # --- three candle ---
    c1_bear, c1_bull = bear.shift(2), bull.shift(2)
    big1 = big.shift(2)
    small1 = small.shift(1)
    mid1 = (o.shift(2) + c.shift(2)) / 2
    P["morning_star"] = (c1_bear == True) & big1 & small1 & bull & (c > mid1) & dn_tr.shift(1)
    P["evening_star"] = (c1_bull == True) & big1 & small1 & bear & (c < mid1) & up_tr.shift(1)

    def soldiers(b):  # three consecutive same-colour candles, each opening inside prior body & closing beyond prior close
        s = b & b.shift(1) & b.shift(2)
        return s

    P["three_white_soldiers"] = soldiers(bull) & (c > c.shift(1)) & (c.shift(1) > c.shift(2)) \
        & (o > o.shift(1)) & (o < c.shift(1)) & (body >= 0.6 * rng) & (body.shift(1) >= 0.6 * rng.shift(1))
    P["three_black_crows"] = soldiers(bear) & (c < c.shift(1)) & (c.shift(1) < c.shift(2)) \
        & (o < o.shift(1)) & (o > c.shift(1)) & (body >= 0.6 * rng) & (body.shift(1) >= 0.6 * rng.shift(1))

    P = P.fillna(False).astype(bool)

    # Specific patterns suppress their generic cousins on the same bar (e.g. dragonfly vs doji)
    P.loc[P["dragonfly_doji"] | P["gravestone_doji"], "doji"] = False

    bias = pd.Series(0, index=df.index, dtype=float)
    strength = pd.Series(0, index=df.index, dtype=int)
    for name, (b, s) in META.items():
        bias += P[name] * b
        strength = np.maximum(strength, P[name] * s)
    out = P.copy()
    out["bias"] = np.sign(bias).astype(int)
    out["strength"] = strength
    out["names"] = [", ".join(n for n in META if row[n]) for _, row in P.iterrows()]
    return out
