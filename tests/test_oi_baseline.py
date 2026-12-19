from datetime import date

import pandas as pd
import pytest

from data import oi_snapshots as snap

EXP = date(2026, 12, 22)


def chain(ce, pe, strikes=(100, 150, 200)):
    return pd.DataFrame({"strike": list(strikes), "ce_oi": ce, "pe_oi": pe})


def test_change_is_current_minus_baseline():
    base = chain([10, 20, 30], [5, 5, 5])
    cur = chain([15, 20, 10], [5, 9, 0])
    out = snap.compute_oi_change(cur, base)
    assert out.ce_chg_oi.tolist() == [5, 0, -20]
    assert out.pe_chg_oi.tolist() == [0, 4, -5]


def test_strike_missing_from_baseline_counts_as_zero_baseline():
    base = chain([10], [10], strikes=(100,))
    cur = chain([10, 40], [10, 60], strikes=(100, 150))
    out = snap.compute_oi_change(cur, base)
    assert out.ce_chg_oi.tolist() == [0, 40] and out.pe_chg_oi.tolist() == [0, 60]


def test_no_baseline_means_zero_change_not_full_oi():
    out = snap.compute_oi_change(chain([10, 20, 30], [1, 2, 3]), None)
    assert (out.ce_chg_oi == 0).all() and (out.pe_chg_oi == 0).all()


def test_snapshot_roundtrip_and_path(tmp_path):
    c = chain([10, 20, 30], [1, 2, 3])
    assert snap.save_snapshot(c, "NIFTY", EXP, date(2026, 12, 21), tmp_path)
    assert (tmp_path / "oi_2026-12-21.parquet").exists()
    base, d = snap.load_baseline("NIFTY", EXP, date(2026, 12, 21), "auto", tmp_path)
    assert d == date(2026, 12, 21)
    assert base.ce_oi.tolist() == [10, 20, 30]


def test_baseline_is_not_overwritten_by_later_fetch(tmp_path):
    day = date(2026, 12, 21)
    snap.save_snapshot(chain([10, 20, 30], [1, 2, 3]), "NIFTY", EXP, day, tmp_path)
    assert not snap.save_snapshot(chain([99, 99, 99], [9, 9, 9]), "NIFTY", EXP, day, tmp_path)
    base, _ = snap.load_baseline("NIFTY", EXP, day, "auto", tmp_path)
    assert base.ce_oi.tolist() == [10, 20, 30]
    assert snap.save_snapshot(chain([99, 99, 99], [9, 9, 9]), "NIFTY", EXP, day, tmp_path, overwrite=True)


def test_snapshot_file_is_shared_across_symbols(tmp_path):
    day = date(2026, 12, 21)
    snap.save_snapshot(chain([1, 2, 3], [1, 2, 3]), "NIFTY", EXP, day, tmp_path)
    snap.save_snapshot(chain([7, 8, 9], [7, 8, 9]), "BANKNIFTY", EXP, day, tmp_path)
    assert snap.load_baseline("NIFTY", EXP, day, "auto", tmp_path)[0].ce_oi.tolist() == [1, 2, 3]
    assert snap.load_baseline("BANKNIFTY", EXP, day, "auto", tmp_path)[0].ce_oi.tolist() == [7, 8, 9]


def test_auto_falls_back_to_latest_earlier_snapshot(tmp_path, caplog):
    snap.save_snapshot(chain([1, 1, 1], [1, 1, 1]), "NIFTY", EXP, date(2026, 12, 17), tmp_path)
    snap.save_snapshot(chain([2, 2, 2], [2, 2, 2]), "NIFTY", EXP, date(2026, 12, 18), tmp_path)
    base, d = snap.load_baseline("NIFTY", EXP, date(2026, 12, 21), "auto", tmp_path)
    assert d == date(2026, 12, 18) and base.ce_oi.tolist() == [2, 2, 2]
    assert "several sessions" in caplog.text


def test_prior_mode_ignores_todays_snapshot(tmp_path):
    snap.save_snapshot(chain([1, 1, 1], [1, 1, 1]), "NIFTY", EXP, date(2026, 12, 18), tmp_path)
    snap.save_snapshot(chain([5, 5, 5], [5, 5, 5]), "NIFTY", EXP, date(2026, 12, 21), tmp_path)
    _, d = snap.load_baseline("NIFTY", EXP, date(2026, 12, 21), "prior", tmp_path)
    assert d == date(2026, 12, 18)


def test_baseline_is_per_expiry(tmp_path):
    day = date(2026, 12, 21)
    snap.save_snapshot(chain([1, 1, 1], [1, 1, 1]), "NIFTY", EXP, day, tmp_path)
    assert snap.load_baseline("NIFTY", date(2026, 12, 29), day, "auto", tmp_path) == (None, None)


def test_no_snapshots_at_all(tmp_path):
    assert snap.load_baseline("NIFTY", EXP, date(2026, 12, 21), "auto", tmp_path) == (None, None)
    assert snap.list_snapshot_dates(tmp_path / "missing") == []
