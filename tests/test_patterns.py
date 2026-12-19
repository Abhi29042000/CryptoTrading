"""Pattern detection on hand-built candles (no random data: every bar is specified)."""
import pandas as pd
import pytest

from analysis.patterns import META, detect_patterns


def frame(bars):
    idx = pd.date_range("2026-01-01 09:15", periods=len(bars), freq="15min")
    return pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx).assign(volume=1000)


def downtrend(n=60, start=200.0):
    """Steady red candles: close falls 1.0 per bar, body 0.8."""
    out = []
    for i in range(n):
        c = start - i
        o = c + 0.8
        out.append((o, o + 0.2, c - 0.2, c))
    return out


def uptrend(n=60, start=100.0):
    out = []
    for i in range(n):
        c = start + i
        o = c - 0.8
        out.append((o, c + 0.2, o - 0.2, c))
    return out


def last(bars, name=None):
    p = detect_patterns(frame(bars)).iloc[-1]
    return p if name is None else bool(p[name])


def test_bullish_engulfing_after_downtrend():
    bars = downtrend() + [(140.8, 143.2, 140.6, 143.0)]          # green body swallows the previous red bar
    p = last(bars)
    assert p["bullish_engulfing"] and p["bias"] == 1 and p["strength"] == 3
    assert "bullish_engulfing" in p["names"]
    assert not p["bearish_engulfing"]


def test_bearish_engulfing_after_uptrend():
    bars = uptrend() + [(159.2, 159.4, 156.6, 157.0)]            # prev close 159.0, prev open 158.2
    p = last(bars)
    assert p["bearish_engulfing"] and p["bias"] == -1 and p["strength"] == 3


def test_bullish_engulfing_inside_an_uptrend_is_not_flagged():
    """Same two-bar shape, but the prior trend is UP, so it is not a bottoming signal."""
    bars = uptrend() + [(159.5, 159.6, 158.5, 158.6), (158.5, 160.3, 158.4, 160.2)]
    assert not last(bars, "bullish_engulfing")


HAMMER_SHAPE = (140.6, 141.05, 139.0, 141.0)          # long lower shadow, tiny body, ~no upper shadow


def test_hammer_in_downtrend_is_bullish():
    p = last(downtrend() + [HAMMER_SHAPE])
    assert p["hammer"] and not p["hanging_man"] and p["bias"] == 1


def test_same_shape_in_uptrend_is_hanging_man_and_bearish():
    o, h, l, c = HAMMER_SHAPE
    shift = 159.0 - 141.0
    p = last(uptrend() + [(o + shift, h + shift, l + shift, c + shift)])
    assert p["hanging_man"] and not p["hammer"] and p["bias"] == -1


def test_shooting_star_vs_inverted_hammer_depends_on_trend():
    star = (159.0, 161.2, 158.95, 159.3)               # long upper shadow, tiny body
    assert last(uptrend() + [star], "shooting_star") and not last(uptrend() + [star], "inverted_hammer")
    inv = (140.0, 142.2, 139.95, 140.3)
    assert last(downtrend() + [inv], "inverted_hammer") and not last(downtrend() + [inv], "shooting_star")


def test_doji_has_neutral_bias():
    p = last(downtrend() + [(150.0, 151.0, 149.0, 150.05)])      # gaps up: no two-bar pattern can fire
    assert p["doji"] and p["bias"] == 0 and p["strength"] == 1


def test_dragonfly_suppresses_plain_doji():
    p = last(downtrend() + [(150.0, 150.05, 148.5, 150.02)])
    assert p["dragonfly_doji"] and not p["doji"] and p["bias"] == 1


def test_three_white_soldiers():
    bars = downtrend() + [(141.0, 144.1, 140.9, 144.0), (142.5, 146.1, 142.4, 146.0), (144.5, 148.1, 144.4, 148.0)]
    p = last(bars)
    assert p["three_white_soldiers"] and p["bias"] == 1 and p["strength"] == 3


def test_morning_star():
    prefix = downtrend()                                # ends at close 141.0
    bars = prefix + [(141.0, 141.1, 137.9, 138.0),      # big red
                     (137.6, 138.0, 137.2, 137.7),      # small body
                     (137.9, 141.2, 137.8, 141.0)]      # big green closing above the first bar's midpoint (139.5)
    p = last(bars)
    assert p["morning_star"] and p["bias"] == 1


def test_identical_candles_in_a_steady_trend_produce_no_signals():
    p = detect_patterns(frame(downtrend())).iloc[10:]
    assert (p["bias"] == 0).all() and (p["strength"] == 0).all()


def test_output_schema_and_index():
    df = frame(downtrend() + [HAMMER_SHAPE])
    out = detect_patterns(df)
    assert out.index.equals(df.index)
    assert set(META) <= set(out.columns) and {"bias", "strength", "names"} <= set(out.columns)
