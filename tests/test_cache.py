from datetime import date, datetime, timedelta

import pandas as pd

from data import cache
from data.trading_calendar import IST

HOL = frozenset()
MON = datetime(2026, 12, 21, 10, 0, tzinfo=IST)   # previous trading day = Fri 18th


def test_save_and_load_roundtrip_with_fetched_at(tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    cache.save_dataset("x", df, "unit", tmp_path, fetched_at=MON)
    got, meta = cache.load_dataset("x", tmp_path)
    assert got.equals(df) and meta["fetched_at"].startswith("2026-12-21T10:00") and meta["rows"] == 2


def test_freshness_rules(tmp_path):
    cache.save_dataset("fresh", pd.DataFrame({"a": [1]}), fetched_at=MON - timedelta(hours=1), cache_dir=tmp_path)
    cache.save_dataset("fri", pd.DataFrame({"a": [1]}), fetched_at=datetime(2026, 12, 18, 8, 45, tzinfo=IST), cache_dir=tmp_path)
    cache.save_dataset("thu", pd.DataFrame({"a": [1]}), fetched_at=datetime(2026, 12, 17, 23, 59, tzinfo=IST), cache_dir=tmp_path)
    entries = [(n, tmp_path / f"{n}.meta.json") for n in ("fresh", "fri", "thu", "missing")]
    bad = dict(cache.stale_datasets(entries, now=MON, holidays=HOL))
    assert set(bad) == {"thu", "missing"}
    assert bad["missing"] == "never fetched"


def test_corrupt_meta_is_flagged_not_crashing(tmp_path):
    (tmp_path / "bad.meta.json").write_text("{not json")
    assert cache.stale_datasets([("bad", tmp_path / "bad.meta.json")], now=MON, holidays=HOL)[0][1] == "never fetched"
