import numpy as np
import pandas as pd

from analysis.trendlines import trend_lines


def _df(highs, lows):
    idx = pd.date_range("2026-01-01", periods=len(highs), freq="15min", tz="UTC")
    h, l = np.array(highs, float), np.array(lows, float)
    c = (h + l) / 2
    return pd.DataFrame(dict(open=c, high=h, low=l, close=c, volume=1.0), index=idx)


def test_rising_support_and_no_break():
    n = 80
    base = 100 + np.arange(n) * 0.5                       # steady uptrend
    wave = np.where(np.arange(n) % 10 == 0, -3, 0)        # dips every 10 bars = swing lows on the rising line
    lows = base + wave
    df = _df(base + 2, lows)
    lines = {t["kind"]: t for t in trend_lines(df)}
    sup = lines["support"]
    assert sup["direction"] == "rising" and sup["touches"] >= 2
    # a valid support line is never above any low after its start
    seg = df.loc[sup["t0"]:]
    xs = np.arange(len(seg)) / (len(seg) - 1)
    line = sup["y0"] + (sup["y1"] - sup["y0"]) * xs
    assert (seg.low.to_numpy() >= line - 0.5).all()


def test_too_short_returns_empty():
    assert trend_lines(_df([1] * 10, [0] * 10)) == []
