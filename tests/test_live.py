from datetime import datetime, timedelta

import pandas as pd
import pytest

import config
from data import cache, live, nse, retry
from data.kite_client import KiteData
from data.trading_calendar import IST
from jobs import morning
from tests.fakes import FakeKite

OPEN = datetime(2026, 12, 21, 11, 0, tzinfo=IST)
PRE = datetime(2026, 12, 21, 8, 50, tzinfo=IST)
CLOSED = datetime(2026, 12, 21, 16, 0, tzinfo=IST)
SAT = datetime(2026, 12, 19, 11, 0, tzinfo=IST)


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(retry, "_sleep", lambda s: None)
    for name, sub in (("CACHE_DIR", "cache"), ("SNAPSHOT_DIR", "snaps"), ("REPORT_DIR", "reports")):
        monkeypatch.setattr(config, name, tmp_path / sub)
    monkeypatch.setattr(config, "FII_DII_CSV", tmp_path / "fii.csv")
    monkeypatch.setattr(config, "FII_DII_DERIV_CSV", tmp_path / "deriv.csv")
    hol = tmp_path / "h.csv"
    hol.write_text("date,name\n2026-12-25,Christmas\n")
    monkeypatch.setattr(config, "HOLIDAYS_CSV", hol)
    return tmp_path


class CountingKite(FakeKite):
    hist_calls = 0

    def historical_data(self, *a, **k):
        type(self).hist_calls += 1
        return super().historical_data(*a, **k)


def seed_cache(kite):
    nse_df = pd.DataFrame({"open": [1.0] * 40, "high": [2.0] * 40, "low": [0.5] * 40, "close": [1.5] * 40, "volume": [1] * 40},
                          index=pd.date_range("2026-12-01", periods=40, freq="D", name="time"))
    cache.save_dataset(cache.candles_name("NIFTY", "day"), nse_df, "test")
    return nse_df


@pytest.mark.parametrize("when,phase", [(PRE, "pre_open"), (OPEN, "open"), (datetime(2026, 12, 21, 9, 15, tzinfo=IST), "open"),
                                        (datetime(2026, 12, 21, 15, 30, tzinfo=IST), "open"), (CLOSED, "after_close"),
                                        (SAT, "pre_open"), (datetime(2026, 12, 25, 12, 0, tzinfo=IST), "pre_open")])
def test_session_phase(when, phase):
    assert live.session_phase(when) == phase


def test_open_phase_fetches_live_candles_even_when_cached():
    CountingKite.hist_calls = 0
    k = CountingKite(n_strikes=10)
    seed_cache(k)
    d = live.load_live("NIFTY", "day", OPEN, KiteData(kite=k))
    assert d.candle_source == "kite" and CountingKite.hist_calls == 1 and len(d.df) == 40
    assert d.chain_source == "kite" and d.lot_size == 75 and d.spot == 24000.0


def test_pre_open_reads_the_morning_cache_without_polling_candles():
    CountingKite.hist_calls = 0
    k = CountingKite(n_strikes=10)
    cached = seed_cache(k)
    d = live.load_live("NIFTY", "day", PRE, KiteData(kite=k))
    assert d.candle_source == "cache" and CountingKite.hist_calls == 0 and d.df.equals(cached)


def test_pre_open_without_cache_falls_back_to_live_fetch():
    CountingKite.hist_calls = 0
    d = live.load_live("NIFTY", "day", PRE, KiteData(kite=CountingKite(n_strikes=10)))
    assert d.candle_source == "kite" and CountingKite.hist_calls == 1


def test_after_close_fetches_once_because_cache_lacks_todays_session():
    CountingKite.hist_calls = 0
    k = CountingKite(n_strikes=10)
    seed_cache(k)
    d = live.load_live("NIFTY", "day", CLOSED, KiteData(kite=k))
    assert d.candle_source == "kite" and CountingKite.hist_calls == 1


def test_uncached_interval_always_live():
    CountingKite.hist_calls = 0
    k = CountingKite(n_strikes=10)
    k.historical_data = lambda *a, **kw: FakeKite.historical_data(k, a[0], a[1], a[2], "15minute")
    d = live.load_live("NIFTY", "5minute", PRE, KiteData(kite=k))
    assert d.candle_source == "kite"


def test_expired_token_falls_back_to_cached_candles_with_warning():
    class Expired(FakeKite):
        def historical_data(self, *a, **k):
            from tests.fakes import TokenException
            raise TokenException("expired")
    k = Expired(n_strikes=10)
    seed_cache(k)
    d = live.load_live("NIFTY", "day", OPEN, KiteData(kite=k))
    assert d.candle_source == "cache" and any("cached candles" in w for w in d.warnings)


def test_no_cache_and_no_kite_raises():
    class Expired(FakeKite):
        def historical_data(self, *a, **k):
            raise ConnectionError
    with pytest.raises(ConnectionError):
        live.load_live("NIFTY", "day", OPEN, KiteData(kite=Expired(n_strikes=10)))


def test_kite_chain_failure_uses_logged_nse_fallback(monkeypatch, caplog):
    class NoQuote(FakeKite):
        def quote(self, keys):
            raise ConnectionError("quote down")
    fallback = pd.DataFrame({"strike": [100.0], "ce_oi": [1], "ce_chg_oi": [0], "ce_ltp": [1.0], "pe_oi": [1], "pe_chg_oi": [0], "pe_ltp": [1.0]})
    monkeypatch.setattr(nse, "option_chain", lambda sym: (fallback, 24010.0, ["22-Dec-2026"]))
    k = NoQuote(n_strikes=10)
    seed_cache(k)
    d = live.load_live("NIFTY", "day", OPEN, KiteData(kite=k))
    assert d.chain_source == "nse-fallback" and d.spot == 24010.0
    assert any("NSE fallback" in w for w in d.warnings)


def test_missing_baseline_is_warned():
    k = FakeKite(n_strikes=10)
    seed_cache(k)
    d = live.load_live("NIFTY", "day", OPEN, KiteData(kite=k))
    assert any("No OI baseline for today" in w for w in d.warnings)


def test_stale_banner_when_nothing_was_ever_fetched():
    txt = live.stale_banner_text(OPEN)
    assert txt and "never fetched" in txt and "NIFTY day candles" in txt


def test_stale_banner_clears_after_morning_job_and_returns_when_old(monkeypatch):
    monkeypatch.setattr(nse, "fii_dii", lambda: pd.DataFrame([{"fii_net": 1.0, "dii_net": 1.0, "date": pd.Timestamp("2026-12-18")}]))
    from tests.test_nse_archive import SAMPLE
    monkeypatch.setattr(nse, "fetch_participant_oi", lambda d: nse.parse_participant_oi(SAMPLE, d))
    code, _ = morning.run(kd=KiteData(kite=FakeKite(n_strikes=10)), now=PRE)
    assert code == 0
    now = datetime.now(IST)
    assert live.stale_banner_text(now) is None
    assert "older than the previous trading day" in live.stale_banner_text(now + timedelta(days=10))


def test_demo_mode_does_not_use_live_modules():
    """Demo path of the Streamlit app must still run end-to-end with no credentials."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [m.label for m in at.metric][:2] == ["Spot", "PCR"]
    assert not at.error                                   # no red stale-data banner in demo mode
