import numpy as np
import pandas as pd
import pytest

from analysis.levels import floor_pivots, nearest, support_resistance, swing_points


def zigzag(turns, bars_between=8, half_range=0.5):
    """Close path linearly interpolating through `turns`; high/low = close +/- half_range."""
    xs = np.arange(len(turns)) * bars_between
    close = np.interp(np.arange(xs[-1] + 1), xs, turns)
    idx = pd.date_range("2026-01-01 09:15", periods=len(close), freq="15min")
    return pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": close + half_range, "low": close - half_range,
                         "close": close, "volume": 1000}, index=idx)


# three tops near 110, three bottoms near 100, one lone spike to 120 (only one touch -> must be dropped)
TURNS = [105, 110.0, 100.5, 110.3, 100.7, 109.8, 100.4, 120.0, 104.0, 105]


@pytest.fixture
def df():
    return zigzag(TURNS)


def test_swing_points_find_every_turn(df):
    highs, lows = swing_points(df)
    assert highs.round(1).tolist() == [110.5, 110.8, 110.3, 120.5]
    assert lows.round(1).tolist() == [100.0, 100.2, 99.9, 103.5]       # last one is the dip after the spike


def test_nearby_swings_cluster_into_one_level_with_touch_count(df):
    lv = support_resistance(df)
    res = lv[lv.kind == "resistance"]
    sup = lv[lv.kind == "support"]
    assert len(res) == 1 and len(sup) == 1
    assert res.level.iloc[0] == pytest.approx(np.mean([110.5, 110.8, 110.3]), abs=1e-6)
    assert sup.level.iloc[0] == pytest.approx(np.mean([100.0, 100.2, 99.9]), abs=1e-6)
    assert res.touches.iloc[0] == 3 and sup.touches.iloc[0] == 3
    assert res.strength.iloc[0] == "medium"


def test_single_touch_swing_is_not_a_level(df):
    lv = support_resistance(df)
    assert not (lv.level > 115).any()                       # the lone 120.5 spike
    assert (lv.touches >= 2).all()


def test_levels_sorted_by_proximity_to_last_close(df):
    lv = support_resistance(df)
    dist = (lv.level - df.close.iloc[-1]).abs()
    assert dist.is_monotonic_increasing


def test_tolerance_controls_clustering(df):
    assert support_resistance(df, tol_atr=0.01).empty        # too tight: swings no longer merge
    assert len(support_resistance(df, tol_atr=50)) >= 1      # huge tolerance: everything merges into one zone


def test_stronger_level_with_more_touches():
    d = zigzag([105, 110, 100, 110.1, 100.1, 110.05, 100.0, 110.0, 100.2, 109.95, 100.05, 105])
    lv = support_resistance(d)
    assert lv.touches.max() >= 5 and (lv[lv.touches >= 5].strength == "strong").all()


def test_no_levels_in_a_straight_line():
    close = np.linspace(100, 130, 80)
    d = pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2, "close": close, "volume": 1},
                     index=pd.date_range("2026-01-01", periods=80, freq="15min"))
    assert support_resistance(d).empty


def test_floor_pivots_hand_calculated():
    fp = floor_pivots(110, 100, 105)
    assert fp == {"R3": 120, "R2": 115, "R1": 110, "P": 105, "S1": 100, "S2": 95, "S3": 90}


def test_nearest_support_and_resistance():
    lv = pd.DataFrame({"level": [95.0, 99.0, 104.0, 111.0]})
    assert nearest(lv, 100.0) == (99.0, 104.0)
    assert nearest(lv, 120.0) == (111.0, None)
