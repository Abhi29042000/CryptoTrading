from datetime import date, datetime

import pytest

from data import trading_calendar as tc

HOL = frozenset({date(2026, 12, 25), date(2026, 4, 3)})


def test_weekends_are_not_trading_days():
    assert not tc.is_trading_day(date(2026, 12, 19), HOL)   # Saturday
    assert not tc.is_trading_day(date(2026, 12, 20), HOL)   # Sunday
    assert tc.is_trading_day(date(2026, 12, 21), HOL)       # Monday


def test_holidays_are_skipped():
    assert not tc.is_trading_day(date(2026, 12, 25), HOL)   # Friday + holiday
    assert tc.is_trading_day(date(2026, 12, 24), HOL)


def test_previous_and_next_trading_day_skip_weekends_and_holidays():
    assert tc.previous_trading_day(date(2026, 12, 21), HOL) == date(2026, 12, 18)       # Mon -> Fri
    assert tc.next_trading_day(date(2026, 12, 24), HOL) == date(2026, 12, 28)           # Thu -> (Fri hol, weekend) -> Mon
    assert tc.previous_trading_day(date(2026, 4, 6), HOL) == date(2026, 4, 2)           # Mon after Good Friday -> Thu


def test_market_hours_ist():
    ist = tc.IST
    assert not tc.is_market_open(datetime(2026, 12, 21, 9, 14, tzinfo=ist), HOL)
    assert tc.is_market_open(datetime(2026, 12, 21, 9, 15, tzinfo=ist), HOL)
    assert tc.is_market_open(datetime(2026, 12, 21, 15, 30, tzinfo=ist), HOL)
    assert not tc.is_market_open(datetime(2026, 12, 21, 15, 31, tzinfo=ist), HOL)
    assert not tc.is_market_open(datetime(2026, 12, 25, 11, 0, tzinfo=ist), HOL)        # holiday


def test_market_open_converts_other_timezones():
    from datetime import timezone
    # 04:00 UTC == 09:30 IST
    assert tc.is_market_open(datetime(2026, 12, 21, 4, 0, tzinfo=timezone.utc), HOL)


def test_seconds_until_open():
    ist = tc.IST
    assert tc.seconds_until_open_today(datetime(2026, 12, 21, 8, 45, tzinfo=ist), HOL) == 30 * 60
    assert tc.seconds_until_open_today(datetime(2026, 12, 21, 10, 0, tzinfo=ist), HOL) is None
    assert tc.seconds_until_open_today(datetime(2026, 12, 19, 8, 0, tzinfo=ist), HOL) is None


def test_load_holidays_from_csv_ignores_comments(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("# comment\ndate,name\n2026-12-25,Christmas\n")
    assert tc.load_holidays(p) == frozenset({date(2026, 12, 25)})


def test_missing_holiday_file_only_warns(tmp_path, caplog):
    assert tc.load_holidays(tmp_path / "nope.csv") == frozenset()
    assert "not found" in caplog.text


def test_shipped_holidays_csv_parses():
    import config
    hol = tc.load_holidays(config.HOLIDAYS_CSV)
    assert date(2026, 12, 25) in hol
