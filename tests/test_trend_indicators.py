"""Stage 1 of trend_follow: Supertrend, MACD, SMA, RMA and the 4h resample / no-look-ahead merge.

Everything here builds its own data. Nothing reads config/delta.yaml.
Each indicator is checked against an INDEPENDENT reference written straight from its textbook definition (plain Python loops,
a deliberately different structure from the implementation) and, for Supertrend, against numbers worked out by hand.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import indicators as ind
from analysis import trend_indicators as ti

H4 = 4 * 3600


def walk(n: int, seed: int = 1, start: str = "2026-01-01 00:00", freq: str = "15min") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50_000 + np.cumsum(rng.normal(0, 60, n))
    op = np.r_[close[0], close[:-1]] + rng.normal(0, 10, n)
    hi = np.maximum(op, close) + rng.uniform(5, 80, n)
    lo = np.minimum(op, close) - rng.uniform(5, 80, n)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="time")
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": rng.uniform(50, 500, n)}, index=idx)


# ------------------------------------------------------------------------------------------ references (textbook, loops)
def ref_rma(vals, n):
    out = [math.nan] * len(vals)
    if len(vals) < n:
        return out
    prev = sum(vals[:n]) / n
    out[n - 1] = prev
    for i in range(n, len(vals)):
        prev = (prev * (n - 1) + vals[i]) / n
        out[i] = prev
    return out


def ref_tr(h, l, c):
    return [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]


def ref_supertrend(h, l, c, period, mult):
    n = len(c)
    atr = ref_rma(ref_tr(h, l, c), period)
    line, dirn = [math.nan] * n, [math.nan] * n
    fu = fl = None
    st = None                                     # the previous supertrend value, as in the textbook formulation
    for i in range(n):
        if math.isnan(atr[i]):
            continue
        mid = (h[i] + l[i]) / 2
        bu, bl = mid + mult * atr[i], mid - mult * atr[i]
        if fu is None:                            # first valid bar
            fu, fl = bu, bl
            up = c[i] >= mid
            st = fl if up else fu
        else:
            pfu, pfl = fu, fl
            fu = bu if (bu < pfu or c[i - 1] > pfu) else pfu
            fl = bl if (bl > pfl or c[i - 1] < pfl) else pfl
            if st == pfu:                         # was in a downtrend
                st = fu if c[i] <= fu else fl
            else:                                 # was in an uptrend
                st = fl if c[i] >= fl else fu
            up = st == fl
        line[i], dirn[i] = st, (1.0 if up else -1.0)
    return line, dirn


def ref_ema(vals, span):
    a, out, prev = 2 / (span + 1), [], None
    for x in vals:
        prev = x if prev is None else a * x + (1 - a) * prev
        out.append(prev)
    return out


def ref_adx(h, l, c, n):
    """Wilder's original ADX: sums for the first n bars, then s = s - s/n + x; the first ADX is the mean of n DX values."""
    tr = ref_tr(h, l, c)
    pdm = [0.0] + [(h[i] - h[i - 1]) if (h[i] - h[i - 1] > l[i - 1] - l[i] and h[i] - h[i - 1] > 0) else 0.0 for i in range(1, len(c))]
    mdm = [0.0] + [(l[i - 1] - l[i]) if (l[i - 1] - l[i] > h[i] - h[i - 1] and l[i - 1] - l[i] > 0) else 0.0 for i in range(1, len(c))]
    out = [math.nan] * len(c)
    s_tr, s_p, s_m = sum(tr[1:n + 1]), sum(pdm[1:n + 1]), sum(mdm[1:n + 1])
    dx = {}
    for i in range(n, len(c)):
        if i > n:
            s_tr, s_p, s_m = s_tr - s_tr / n + tr[i], s_p - s_p / n + pdm[i], s_m - s_m / n + mdm[i]
        pdi, mdi = 100 * s_p / s_tr, 100 * s_m / s_tr
        dx[i] = 100 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi else 0.0
    first = 2 * n - 1
    prev = sum(dx[i] for i in range(n, 2 * n)) / n
    out[first] = prev
    for i in range(first + 1, len(c)):
        prev = (prev * (n - 1) + dx[i]) / n
        out[i] = prev
    return out


def ref_rsi(c, n):
    gains = [max(c[i] - c[i - 1], 0) for i in range(1, len(c))]
    losses = [max(c[i - 1] - c[i], 0) for i in range(1, len(c))]
    ag, al = sum(gains[:n]) / n, sum(losses[:n]) / n
    out = [math.nan] * len(c)
    out[n] = 100 - 100 / (1 + ag / al)
    for i in range(n + 1, len(c)):
        ag, al = (ag * (n - 1) + gains[i - 1]) / n, (al * (n - 1) + losses[i - 1]) / n
        out[i] = 100 - 100 / (1 + ag / al)
    return out


def close_arrays(a, b, tol=1e-9, skip=0):
    a, b = np.asarray(a, float)[skip:], np.asarray(b, float)[skip:]
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN positions differ"
    ok = ~np.isnan(a)
    assert np.allclose(a[ok], b[ok], rtol=0, atol=tol), f"max abs diff {np.abs(a[ok] - b[ok]).max()}"


# ------------------------------------------------------------------------------------------ SMA / RMA / valid_after
def test_sma_is_strict_about_warmup():
    s = pd.Series(np.arange(1.0, 31.0))
    out = ti.sma(s, 20)
    assert out.iloc[:19].isna().all() and out.iloc[19] == pytest.approx(10.5) and out.iloc[29] == pytest.approx(20.5)


def test_rma_matches_reference_and_restarts_after_nan():
    df = walk(300)
    tr = ti.true_range(df)
    close_arrays(ti.rma(tr, 14), ref_rma(tr.tolist(), 14))
    s = pd.Series([1.0] * 20 + [np.nan] + [2.0] * 20)
    r = ti.rma(s, 5)
    assert r.iloc[4] == pytest.approx(1.0) and np.isnan(r.iloc[20]) and np.isnan(r.iloc[24]) and r.iloc[25] == pytest.approx(2.0)


def test_valid_after_blanks_the_first_rows_only():
    s = pd.Series(np.arange(10.0))
    out = ti.valid_after(s, 3)
    assert out.iloc[:3].isna().all() and out.iloc[3:].tolist() == list(range(3, 10)) and s.iloc[0] == 0.0   # input untouched


# ------------------------------------------------------------------------------------------ Supertrend
@pytest.mark.parametrize("seed,period,mult", [(1, 10, 3.0), (2, 10, 3.0), (3, 7, 2.0), (4, 14, 1.5)])
def test_supertrend_matches_independent_reference(seed, period, mult):
    df = walk(1500, seed)
    got = ti.supertrend(df, period, mult)
    line, dirn = ref_supertrend(df.high.tolist(), df.low.tolist(), df.close.tolist(), period, mult)
    close_arrays(got.st_line, line)
    close_arrays(got.st_dir, dirn)
    assert got.st_dir.dropna().isin([1.0, -1.0]).all()
    assert (got.st_flip != 0).sum() > 5, "random walk should flip several times - the test would be vacuous otherwise"


def test_supertrend_hand_calculated_example():
    """Bars with a constant 2-point range so ATR(3) is exactly 2, then a gap down. Worked out on paper with mult 1.5:
    rising closes 100..106: first valid bar is i=2, line = close - 3 (lower band tracks price up);
    i=7 closes at 95: TR=12, ATR=(2*2+12)/3=16/3, band offset 1.5*16/3=8, upper band = 95+8 = 103, close 95 is below the
    lower band 103 -> flips DOWN and the line becomes 103; i=8 (close 94): ATR=(16/3*2+2)/3=38/9, upper = 94+6.3333 = 100.3333."""
    closes = [100, 101, 102, 103, 104, 105, 106, 95, 94]
    df = pd.DataFrame({"open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes], "close": closes, "volume": 1.0},
                      index=pd.date_range("2026-01-01", periods=len(closes), freq="15min", tz="UTC"))
    out = ti.supertrend(df, period=3, mult=1.5)
    assert out.st_line.iloc[:2].isna().all(), "ATR(3) is not valid before the 3rd bar"
    assert out.st_line.iloc[2:7].tolist() == pytest.approx([99, 100, 101, 102, 103])
    assert out.st_dir.iloc[2:7].tolist() == [1.0] * 5 and out.st_flip.iloc[2:7].tolist() == [0.0] * 5
    assert out.st_line.iloc[7] == pytest.approx(103.0) and out.st_dir.iloc[7] == -1.0 and out.st_flip.iloc[7] == -1.0
    assert out.st_line.iloc[8] == pytest.approx(100.33333333) and out.st_dir.iloc[8] == -1.0 and out.st_flip.iloc[8] == 0.0


def test_supertrend_line_is_below_price_when_up_and_above_when_down():
    df = walk(1500, 5)
    o = ti.supertrend(df, 10, 3.0)
    up, dn = o.st_dir == 1, o.st_dir == -1
    assert (o.st_line[up] <= df.close[up]).all() and (o.st_line[dn] >= df.close[dn]).all()


def test_supertrend_uptrend_line_never_loosens():
    """Inside one uptrend the line only rises (and only falls inside a downtrend): that is what makes it a trailing stop."""
    o = ti.supertrend(walk(2000, 6), 10, 3.0)
    run = (o.st_dir == o.st_dir.shift()) & o.st_dir.notna() & o.st_dir.shift().notna()
    d = o.st_line.diff()
    assert (d[run & (o.st_dir == 1)] >= -1e-9).all() and (d[run & (o.st_dir == -1)] <= 1e-9).all()


def test_supertrend_is_causal_prefix_invariant():
    df = walk(900, 7)
    full = ti.supertrend(df, 10, 3.0)
    for k in range(60, 900, 37):
        part = ti.supertrend(df.iloc[: k + 1], 10, 3.0)
        close_arrays(part.iloc[-1].to_numpy(), full.iloc[k].to_numpy())


def test_supertrend_nan_gap_restarts_cleanly():
    df = walk(200, 8)
    df.iloc[100, df.columns.get_loc("close")] = np.nan
    o = ti.supertrend(df, 10, 3.0)
    assert np.isnan(o.st_line.iloc[100]) and np.isnan(o.st_dir.iloc[100]), "no value on a bar whose close is missing"
    assert np.isfinite(o.st_line.iloc[101]) and np.isfinite(o.st_line.iloc[150]), "it restarts on the next valid bar"
    df2 = walk(200, 8)                                           # a bar with no high AND no low has no true range: the ATR seed restarts
    df2.iloc[100, [df2.columns.get_loc("high"), df2.columns.get_loc("low")]] = np.nan
    o2 = ti.supertrend(df2, 10, 3.0)
    assert o2.st_line.iloc[100:110].isna().all() and np.isfinite(o2.st_line.iloc[110]) and np.isfinite(o2.st_line.iloc[150])


# ------------------------------------------------------------------------------------------ MACD
def test_macd_matches_reference_and_masks_warmup():
    df = walk(800, 9)
    got = ti.macd(df.close, 12, 26, 9)
    line = [a - b for a, b in zip(ref_ema(df.close.tolist(), 12), ref_ema(df.close.tolist(), 26))]
    sig = ref_ema(line, 9)
    warm = 26 + 9 - 2
    assert got.iloc[:warm].isna().all().all() and got.iloc[warm:].notna().all().all()
    close_arrays(got.macd, line, skip=warm)
    close_arrays(got.macd_signal, sig, skip=warm)
    close_arrays(got.macd_hist, [a - b for a, b in zip(line, sig)], skip=warm)


def test_macd_known_values():
    flat = ti.macd(pd.Series([100.0] * 120))
    assert flat.iloc[40:].abs().max().max() == pytest.approx(0.0, abs=1e-12)
    ramp = ti.macd(pd.Series(np.arange(1000.0)))                    # a straight line: MACD -> (slow-fast)/2 = 7, hist -> 0
    assert ramp.macd.iloc[-1] == pytest.approx(7.0, abs=1e-6) and ramp.macd_signal.iloc[-1] == pytest.approx(7.0, abs=1e-6)
    assert ramp.macd_hist.iloc[-1] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------------------------------ the project's own ema/atr/rsi/adx
def test_existing_adx_agrees_with_wilders_original_after_warmup():
    """The strategy reuses analysis.indicators.adx; prove it matches Wilder's textbook ADX once the seeding difference
    (the project starts its smoothing at bar 0) has decayed."""
    df = walk(1500, 10)
    close_arrays(ind.adx(df, 14), ref_adx(df.high.tolist(), df.low.tolist(), df.close.tolist(), 14), tol=1e-3, skip=300)


def test_existing_atr_rsi_ema_agree_with_textbook_after_warmup():
    df = walk(1500, 11)
    close_arrays(ind.atr(df, 14), ref_rma(ref_tr(df.high.tolist(), df.low.tolist(), df.close.tolist()), 14), tol=1e-6, skip=300)
    close_arrays(ind.rsi(df.close, 14), ref_rsi(df.close.tolist(), 14), tol=1e-6, skip=300)
    close_arrays(ind.ema(df.close, 21), ref_ema(df.close.tolist(), 21), tol=1e-12)


# ------------------------------------------------------------------------------------------ 4h resample
def test_resample_keeps_only_complete_bins_and_aggregates_correctly():
    df = walk(16 * 3 + 7, 12, start="2026-01-01 02:00")           # starts mid-bin (02:00) and ends mid-bin
    r = ti.resample_complete(df, H4)
    assert r.index[0] == pd.Timestamp("2026-01-01 04:00", tz="UTC"), "the partial 00:00 bin must be dropped"
    assert r.index[-1] == pd.Timestamp("2026-01-02 20:00", tz="UTC") or r.index[-1] < df.index[-1]
    first = df.loc["2026-01-01 04:00":"2026-01-01 07:45"]
    row = r.loc["2026-01-01 04:00"]
    assert len(first) == 16
    assert (row.open, row.high, row.low, row.close, row.volume) == pytest.approx(
        (first.open.iloc[0], first.high.max(), first.low.min(), first.close.iloc[-1], first.volume.sum()))
    last_bin_end = r.index[-1] + pd.Timedelta(seconds=H4)
    assert last_bin_end <= df.index[-1] + pd.Timedelta(minutes=15), "no bin may extend past the data"


def test_resample_drops_a_bin_with_a_missing_candle():
    df = walk(16 * 6, 13, start="2026-01-01 00:00").drop(pd.Timestamp("2026-01-01 09:30", tz="UTC"))   # hole inside the 08:00 bin
    r = ti.resample_complete(df, H4)
    assert pd.Timestamp("2026-01-01 08:00", tz="UTC") not in r.index
    assert pd.Timestamp("2026-01-01 04:00", tz="UTC") in r.index and pd.Timestamp("2026-01-01 12:00", tz="UTC") in r.index


# ------------------------------------------------------------------------------------------ no look-ahead merge
def labelled_frame():
    """15m candles whose close encodes which 4h bin they belong to (bin k closes at 1000*(k+1)), so leaks are obvious."""
    idx = pd.date_range("2026-01-01 00:00", periods=16 * 6, freq="15min", tz="UTC", name="time")
    bins = ((idx - idx[0]) // pd.Timedelta(hours=4)).to_numpy()
    c = 1000.0 * (bins + 1) + np.arange(len(idx)) % 16
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0}, index=idx)


def test_htf_value_is_unavailable_until_the_4h_candle_has_closed():
    df = labelled_frame()
    htf = ti.resample_complete(df, H4)
    al = ti.align_htf(htf.close, df.index, H4)
    t = lambda s: pd.Timestamp(s, tz="UTC")
    # bin 0 = 00:00-04:00 (close encodes 1000+15). Inside it nothing is available yet:
    assert al.loc[t("2026-01-01 00:00"):t("2026-01-01 03:45")].isna().all()
    # the LAST 15m bar of that 4h candle (03:45-04:00) must NOT see the candle it completes ...
    assert np.isnan(al.loc[t("2026-01-01 03:45")])
    # ... the first bar that opens at 04:00 sees bin 0's close and keeps seeing it until 08:00
    assert al.loc[t("2026-01-01 04:00")] == 1015.0 and al.loc[t("2026-01-01 07:45")] == 1015.0
    assert al.loc[t("2026-01-01 08:00")] == 2015.0
    # the 4h candle that is still forming is never visible: bars inside bin 2 only ever show bin 1
    assert (al.loc[t("2026-01-01 08:00"):t("2026-01-01 11:45")] == 2015.0).all()


def test_boundary_rows_table(capsys):
    """Human-readable proof, printed with `pytest -s`: rows either side of a 4h boundary."""
    df = labelled_frame()
    al = ti.align_htf(ti.resample_complete(df, H4).close, df.index, H4)
    rows = pd.DataFrame({"15m open (UTC)": df.index.strftime("%H:%M"), "15m close": df.close, "4h close visible": al.to_numpy()},
                        index=df.index).loc["2026-01-01 03:30":"2026-01-01 04:30"]
    print("\n" + rows.to_string(index=False))
    assert len(rows) == 5


def test_changing_the_forming_4h_candle_never_changes_what_its_own_bars_see():
    df = labelled_frame()
    base = ti.align_htf(ti.resample_complete(df, H4).close, df.index, H4)
    poisoned = df.copy()
    forming = poisoned.index >= pd.Timestamp("2026-01-01 08:00", tz="UTC")           # bin 2 and later, all "unclosed" at 08:00..
    poisoned.loc[forming, ["open", "high", "low", "close"]] = 9.9e9
    after = ti.align_htf(ti.resample_complete(poisoned, H4).close, poisoned.index, H4)
    inside_bin2 = (df.index >= pd.Timestamp("2026-01-01 08:00", tz="UTC")) & (df.index < pd.Timestamp("2026-01-01 12:00", tz="UTC"))
    assert (after[inside_bin2] == base[inside_bin2]).all(), "bars inside a 4h candle saw that candle's own data"
    assert (after[: pd.Timestamp("2026-01-01 07:45", tz="UTC")].fillna(-1) == base[: pd.Timestamp("2026-01-01 07:45", tz="UTC")].fillna(-1)).all()


def htf_pipeline(df, span=5):
    htf = ti.resample_complete(df, H4)
    e = htf.close.ewm(span=span, adjust=False).mean()
    e.iloc[: span - 1] = np.nan
    return ti.align_htf(pd.DataFrame({"close": htf.close, "ema": e}), df.index, H4)


def test_htf_pipeline_is_prefix_invariant_no_look_ahead():
    """Truncate the data at bar k and recompute: the value at k must equal the full-data value at k, for many k.
    A single peek at a later 15m bar or an unclosed 4h candle would break equality somewhere."""
    df = walk(16 * 6 * 12, 14)
    full = htf_pipeline(df)
    for k in range(120, len(df), 11):
        part = htf_pipeline(df.iloc[: k + 1]).iloc[-1]
        both_nan = full.iloc[k].isna().to_numpy() & part.isna().to_numpy()
        assert (both_nan | np.isclose(full.iloc[k].to_numpy(float), part.to_numpy(float), rtol=0, atol=1e-9)).all(), (k, full.iloc[k], part)


def test_garbage_in_the_future_does_not_move_the_past():
    df = walk(16 * 6 * 10, 15)
    k = 500
    clean = htf_pipeline(df)
    dirty = df.copy()
    dirty.iloc[k + 1:, :4] = 1e12
    got = htf_pipeline(dirty)
    a, b = clean.iloc[: k + 1], got.iloc[: k + 1]
    assert np.array_equal(a.isna().to_numpy(), b.isna().to_numpy()) and np.allclose(a.fillna(0).to_numpy(), b.fillna(0).to_numpy())


def test_stale_htf_value_becomes_nan_when_a_4h_candle_is_missing():
    df = walk(16 * 8, 16).drop(pd.Timestamp("2026-01-01 09:30", tz="UTC"))        # the 08:00 bin is incomplete -> dropped
    al = ti.align_htf(ti.resample_complete(df, H4).close, df.index, H4)
    t = lambda s: pd.Timestamp(s, tz="UTC")
    assert al.loc[t("2026-01-01 04:00")] == pytest.approx(ti.resample_complete(df, H4).close.loc[t("2026-01-01 00:00")])
    assert al.loc[t("2026-01-01 12:00"):t("2026-01-01 15:45")].isna().all(), "08:00 candle missing: its slot must be NaN, not stale"
    assert np.isfinite(al.loc[t("2026-01-01 16:00")])


def test_align_handles_empty_htf():
    df = walk(10, 17)                                            # 2.5 hours: not one complete 4h candle
    assert ti.resample_complete(df, H4).empty
    out = ti.align_htf(ti.resample_complete(df, H4).close, df.index, H4)
    assert out.isna().all() and len(out) == len(df)


def test_ema200_on_4h_is_invalid_until_200_complete_bins():
    df = walk(16 * 260, 18, start="2026-01-01 00:00")
    htf = ti.resample_complete(df, H4)
    e = ti.valid_after(htf.close.ewm(span=200, adjust=False).mean(), 199)
    assert e.iloc[:199].isna().all() and e.iloc[199:].notna().all()
    al = ti.align_htf(e, df.index, H4)
    first = al.first_valid_index()
    assert first == htf.index[199] + pd.Timedelta(seconds=H4), "usable only from the bar after the 200th 4h candle closed"
