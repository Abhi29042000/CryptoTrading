"""data/history.py with a fake client: chunked + resumable fetch, own cache name, gap and zero-volume reporting."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import golden_helpers as g
from data import history as h

NOW = pd.Timestamp("2026-06-30 12:07", tz="UTC")
RES = 900


class FakeClient:
    """Serves synthetic candles for whatever range is asked; records the calls. GET-only by construction (no other methods)."""
    def __init__(self, holes=(), zero=(), funding_fails=False, first_open=None):
        self.calls, self.holes, self.zero, self.funding_fails, self.first_open = [], set(holes), set(zero), funding_fails, first_open

    def _clock(self):
        return NOW.to_pydatetime()

    def ohlcv(self, resolution, bars=None, start=None, end=None, symbol=None):
        self.calls.append((start, end))
        a = pd.Timestamp(start, unit="s", tz="UTC")
        b = min(pd.Timestamp(end, unit="s", tz="UTC"), NOW.floor("15min") - pd.Timedelta(minutes=15))        # last CLOSED candle
        idx = pd.date_range(a.ceil("15min"), b, freq="15min")
        if self.first_open is not None:
            idx = idx[idx >= self.first_open]
        idx = pd.DatetimeIndex([t for t in idx if t not in self.holes])
        k = (idx.astype("int64") // 10**9 // RES).to_numpy().astype(float)
        c = 50_000 + k % 1000
        v = np.where([t in self.zero for t in idx], 0.0, 100.0)
        return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c + 1, "volume": v}, index=idx.rename("time"))

    def funding_history(self, start, end=None, resolution="1h"):
        if self.funding_fails:
            raise RuntimeError("boom")
        idx = pd.date_range(pd.Timestamp(start, unit="s", tz="UTC").ceil("h"), pd.Timestamp(end, unit="s", tz="UTC"), freq="h")
        return pd.Series(0.01, index=idx)


@pytest.fixture()
def s():
    return g.pinned_settings()


def test_find_gaps_groups_runs():
    idx = pd.date_range("2026-01-01", periods=20, freq="15min", tz="UTC").delete([3, 4, 5, 10, 17, 18])
    gaps = h.find_gaps(idx, RES)
    assert [(a.minute + a.hour * 60, b.minute + b.hour * 60, n) for a, b, n in gaps] == [(45, 75, 3), (150, 150, 1), (255, 270, 2)]
    assert h.find_gaps(idx[:1], RES) == [] and h.find_gaps(pd.date_range("2026-01-01", periods=5, freq="15min", tz="UTC"), RES) == []


def test_fetch_builds_the_requested_span_in_chunks_and_uses_its_own_cache(tmp_path, s):
    c = FakeClient()
    r = h.fetch_history(c, s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    assert len(c.calls) >= 3, "1 month of 15m is about 2,900 candles, so 1,000-candle chunks"
    assert r.gaps == [] and r.zero_volume == 0 and r.df.index.is_monotonic_increasing and r.df.index.is_unique
    assert r.df.index[0] <= r.requested_start + pd.Timedelta(minutes=15) and r.df.index[-1] == NOW.floor("15min") - pd.Timedelta(minutes=15)
    assert "funding_pct" in r.df and r.df.funding_pct.notna().all() and "oi" not in r.df
    assert "reached" in r.report() and "NOT" not in r.report()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert any(n.startswith("history_") for n in files) and not any(n.startswith("market_") for n in files)
    assert h.load_cached(s, "15m", tmp_path).shape == r.df.shape


def test_second_run_only_fetches_the_tail(tmp_path, s):
    h.fetch_history(FakeClient(), s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    c2 = FakeClient()
    r = h.fetch_history(c2, s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    assert len(c2.calls) == 1 and r.new_rows == 0
    span = (pd.Timestamp(c2.calls[0][1], unit="s", tz="UTC") - pd.Timestamp(c2.calls[0][0], unit="s", tz="UTC"))
    assert span < pd.Timedelta(hours=2)


def test_an_interrupted_run_resumes_from_what_was_saved(tmp_path, s):
    class Dies(FakeClient):
        def ohlcv(self, *a, **k):
            if len(self.calls) == 2:
                raise RuntimeError("network down")
            return super().ohlcv(*a, **k)
    with pytest.raises(RuntimeError):
        h.fetch_history(Dies(), s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    saved = h.load_cached(s, "15m", tmp_path)
    assert saved is not None and len(saved) >= 1000
    c = FakeClient()
    r = h.fetch_history(c, s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    assert len(r.df) > len(saved) and r.gaps == []


def test_gaps_zero_volume_and_unreached_start_are_reported(tmp_path, s):
    start = NOW - pd.Timedelta(days=15)
    holes = pd.date_range("2026-06-20 00:00", periods=8, freq="15min", tz="UTC")
    zero = pd.date_range("2026-06-25 00:00", periods=3, freq="15min", tz="UTC")
    c = FakeClient(holes=holes, zero=zero, first_open=start.ceil("15min"))
    r = h.fetch_history(c, s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    assert r.missing == 8 and len(r.gaps) == 1 and r.zero_volume == 3
    rep = r.report()
    assert "NOT reached" in rep and "Gaps: 1 (8 missing" in rep and "Zero-volume candles: 3" in rep


def test_a_funding_failure_does_not_stop_the_candles(tmp_path, s):
    r = h.fetch_history(FakeClient(funding_fails=True), s, "15m", months=1, cache_dir=tmp_path, chunk_bars=1000, progress=lambda *_: None)
    assert len(r.df) > 2000


def test_dataset_name_is_separate_from_the_apps_cache(s):
    assert h.dataset_name(s, "15m").startswith("history_") and h.history_dir(s).name == "history"
