import numpy as np
import pandas as pd
import pytest

from analysis.indicators import has_volume, vwap, vwap_bands


def frame(rows, start="2026-03-02 09:15", freq="5min"):
    idx = pd.date_range(start, periods=len(rows), freq=freq)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)


def test_bands_match_hand_calculation():
    # tp: (101+99+100)/3 = 100 ; (103+101+102)/3 = 102 ; volumes 100 and 300
    df = frame([(100, 101, 99, 100, 100), (100, 103, 101, 102, 300)])
    b = vwap_bands(df)
    assert b.vwap.iloc[0] == pytest.approx(100) and b.sd.iloc[0] == pytest.approx(0)
    v = (100 * 100 + 102 * 300) / 400                    # 101.5
    var = (100 ** 2 * 100 + 102 ** 2 * 300) / 400 - v ** 2   # 0.75
    assert b.vwap.iloc[1] == pytest.approx(v)
    assert b.sd.iloc[1] == pytest.approx(np.sqrt(var))
    assert b.upper1.iloc[1] == pytest.approx(v + 1.5 * np.sqrt(var))
    assert b.lower2.iloc[1] == pytest.approx(v - 2.0 * np.sqrt(var))


def test_bands_reset_each_session():
    d1 = frame([(100, 101, 99, 100, 100), (100, 103, 101, 102, 300)], "2026-03-02 09:15")
    d2 = frame([(200, 201, 199, 200, 50), (200, 202, 200, 201, 50)], "2026-03-03 09:15")
    b = vwap_bands(pd.concat([d1, d2]))
    assert b.vwap.iloc[2] == pytest.approx(200) and b.sd.iloc[2] == pytest.approx(0)     # day 2 starts fresh
    assert b.vwap.iloc[3] == pytest.approx((200 * 50 + (202 + 200 + 201) / 3 * 50) / 100)


def test_vwap_matches_existing_vwap_function():
    rng = np.random.default_rng(1)
    c = 100 + np.cumsum(rng.normal(0, .3, 60))
    df = frame([(x, x + .2, x - .2, x, int(v)) for x, v in zip(c, rng.integers(100, 900, 60))])
    pd.testing.assert_series_equal(vwap_bands(df).vwap, vwap(df), check_names=False)


def test_bands_ordered_and_symmetric():
    rng = np.random.default_rng(2)
    c = 100 + np.cumsum(rng.normal(0, .5, 40))
    df = frame([(x, x + .3, x - .3, x, 500) for x in c])
    b = vwap_bands(df, 1.5, 2.0).iloc[5:]
    assert (b.lower2 <= b.lower1).all() and (b.lower1 <= b.vwap).all() and (b.vwap <= b.upper1).all() and (b.upper1 <= b.upper2).all()
    assert ((b.upper2 - b.vwap) - (b.vwap - b.lower2)).abs().max() < 1e-9
    assert ((b.upper1 - b.vwap) / b.sd.replace(0, np.nan)).dropna().round(6).eq(1.5).all()


def test_custom_multipliers():
    df = frame([(100, 101, 99, 100, 100), (100, 103, 101, 102, 300)])
    b = vwap_bands(df, 1.0, 3.0)
    assert (b.upper1 - b.vwap).iloc[1] == pytest.approx(b.sd.iloc[1])
    assert (b.upper2 - b.vwap).iloc[1] == pytest.approx(3 * b.sd.iloc[1])


def test_zero_volume_gives_nan_not_errors():
    df = frame([(100, 101, 99, 100, 0), (100, 101, 99, 100, 0)])
    assert vwap_bands(df).vwap.isna().all()
    assert not has_volume(df)


def test_has_volume():
    assert has_volume(frame([(1, 2, 0, 1, 10)]))
    assert not has_volume(frame([(1, 2, 0, 1, 0)]))
    assert not has_volume(frame([(1, 2, 0, 1, 0)]).drop(columns="volume"))
    assert not has_volume(frame([(1, 2, 0, 1, np.nan)]))
