from datetime import date, datetime

import pandas as pd
import pytest

import config
from data import kite_option_chain as koc
from data import oi_snapshots as snap
from data import retry
from data.trading_calendar import IST
from tests.fakes import FakeKite

TODAY = date(2026, 12, 21)
SCHEMA = ["strike", "ce_oi", "ce_chg_oi", "ce_ltp", "pe_oi", "pe_chg_oi", "pe_ltp"]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(retry, "_sleep", lambda s: None)


def test_schema_nearest_expiry_lot_size_and_spot(tmp_path):
    k = FakeKite(n_strikes=40)
    res = koc.fetch_option_chain(k, "NIFTY", today=TODAY, snap_dir=tmp_path / "s", cache_dir=tmp_path / "c",
                                 now=datetime(2026, 12, 21, 11, 0, tzinfo=IST))
    assert list(res.chain.columns) == SCHEMA
    assert res.expiry == date(2026, 12, 22) and res.spot == 24000.0 and res.lot_size == 75
    assert len(res.chain) == 40 and res.chain.strike.is_monotonic_increasing
    assert res.expiries == [date(2026, 12, 22), date(2026, 12, 29)]


def test_chosen_expiry_and_banknifty_lot(tmp_path):
    k = FakeKite(n_strikes=10)
    res = koc.fetch_option_chain(k, "BANKNIFTY", expiry=date(2026, 12, 29), today=TODAY, snap_dir=tmp_path / "s",
                                 cache_dir=tmp_path / "c", now=datetime(2026, 12, 21, 11, 0, tzinfo=IST))
    assert res.expiry == date(2026, 12, 29) and res.lot_size == 30


def test_unknown_expiry_raises(tmp_path):
    with pytest.raises(ValueError, match="no expiry"):
        koc.fetch_option_chain(FakeKite(n_strikes=4), "NIFTY", expiry=date(2027, 1, 1), today=TODAY,
                               snap_dir=tmp_path / "s", cache_dir=tmp_path / "c")


def test_expired_contracts_are_ignored(tmp_path):
    k = FakeKite(n_strikes=4, expiries=(date(2026, 12, 15), date(2026, 12, 22)))
    res = koc.fetch_option_chain(k, "NIFTY", today=TODAY, snap_dir=tmp_path / "s", cache_dir=tmp_path / "c")
    assert res.expiry == date(2026, 12, 22)


def test_quotes_are_batched_within_500(tmp_path):
    k = FakeKite(n_strikes=300)                 # 600 contracts for the chosen expiry
    res = koc.fetch_option_chain(k, "NIFTY", today=TODAY, snap_dir=tmp_path / "s", cache_dir=tmp_path / "c")
    assert k.quote_calls == [500, 100]
    assert len(res.chain) == 300


def test_transient_quote_failure_is_retried(tmp_path):
    k = FakeKite(n_strikes=10, fail_quote_times=2)
    res = koc.fetch_option_chain(k, "NIFTY", today=TODAY, snap_dir=tmp_path / "s", cache_dir=tmp_path / "c")
    assert len(res.chain) == 10 and len(k.quote_calls) == 3


def test_strike_window_trims_the_chain(tmp_path):
    k = FakeKite(n_strikes=100)
    res = koc.fetch_option_chain(k, "NIFTY", today=TODAY, strike_window=5, snap_dir=tmp_path / "s",
                                 cache_dir=tmp_path / "c")
    assert res.chain.strike.between(24000 - 250, 24000 + 250).all() and len(res.chain) == 11


def test_oi_change_uses_saved_baseline(tmp_path):
    snap_dir, cache_dir = tmp_path / "s", tmp_path / "c"
    k = FakeKite(n_strikes=6)
    first = koc.fetch_option_chain(k, "NIFTY", today=TODAY, snap_dir=snap_dir, cache_dir=cache_dir,
                                   now=datetime(2026, 12, 21, 8, 45, tzinfo=IST))      # pre-market -> saves baseline
    assert (first.chain.ce_chg_oi == 0).all()                                          # nothing to diff against yet
    assert (snap_dir / "oi_2026-12-21.parquet").exists()

    k.oi_fn = lambda strike, side: 1_000_000                                            # OI moves during the session
    later = koc.fetch_option_chain(k, "NIFTY", today=TODAY, snap_dir=snap_dir, cache_dir=cache_dir,
                                   now=datetime(2026, 12, 21, 11, 0, tzinfo=IST))
    expected_ce = 1_000_000 - first.chain.ce_oi
    assert later.baseline_date == TODAY
    assert later.chain.ce_chg_oi.tolist() == expected_ce.tolist()
    assert later.chain.pe_chg_oi.tolist() == (1_000_000 - first.chain.pe_oi).tolist()


def test_midsession_fetch_never_creates_a_baseline(tmp_path):
    snap_dir = tmp_path / "s"
    res = koc.fetch_option_chain(FakeKite(n_strikes=6), "NIFTY", today=TODAY, snap_dir=snap_dir,
                                 cache_dir=tmp_path / "c", now=datetime(2026, 12, 21, 11, 0, tzinfo=IST))
    assert res.baseline_date is None
    assert snap.list_snapshot_dates(snap_dir) == []        # OI at 11:00 is not "previous close"


def test_as_nse_tuple_matches_nse_shape(tmp_path):
    res = koc.fetch_option_chain(FakeKite(n_strikes=6), "NIFTY", today=TODAY, snap_dir=tmp_path / "s", cache_dir=tmp_path / "c")
    df, spot, exps = res.as_nse_tuple()
    assert spot == 24000.0 and exps == ["22-Dec-2026", "29-Dec-2026"] and list(df.columns) == SCHEMA


def test_chain_feeds_existing_analytics(tmp_path):
    from analysis.options import analyze_chain
    res = koc.fetch_option_chain(FakeKite(n_strikes=40), "NIFTY", today=TODAY, snap_dir=tmp_path / "s", cache_dir=tmp_path / "c")
    oa = analyze_chain(res.chain, res.spot)
    assert {"pcr", "max_pain", "bias_score"} <= set(oa)


def test_nse_fallback_logs_clearly(monkeypatch, caplog):
    from data import nse

    def boom(*a, **k):
        raise RuntimeError("stop here")
    monkeypatch.setattr(nse, "_session", boom)
    with pytest.raises(RuntimeError):
        nse.option_chain("NIFTY")
    assert "FALLBACK" in caplog.text
