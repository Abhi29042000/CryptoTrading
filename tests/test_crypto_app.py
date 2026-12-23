"""Streamlit crypto page (demo data, in-memory journal): renders without errors; the leverage slider cannot exceed the cap;
the NSE page is still the default."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import crypto_app
from data.delta_settings import load_settings
from paper.journal import Journal

APP = str(Path(__file__).resolve().parents[1] / "app.py")
S = load_settings()


@pytest.fixture
def crypto_page(monkeypatch):
    monkeypatch.setattr(crypto_app, "_journal", lambda s, demo: Journal(":memory:", s))
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.sidebar.radio[0].set_value(crypto_app.MARKET_LABEL)
    at.run()
    at.sidebar.radio[1].set_value("Demo (synthetic BTC)")
    at.run()
    return at


def test_nse_is_still_the_default_market():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and at.sidebar.radio[0].value.startswith("NSE")
    assert any("Data source" in r.label for r in at.sidebar.radio)


def test_crypto_page_renders_in_demo_mode(crypto_page):
    assert not crypto_page.exception, [e.value for e in crypto_page.exception]
    assert any("No real-money orders" in w.value for w in crypto_page.sidebar.warning)
    assert len(crypto_page.tabs) == 6 and any("Paper trades" in t.label for t in crypto_page.tabs)


def test_leverage_slider_cannot_exceed_the_hard_cap(crypto_page):
    lev = [s for s in crypto_page.sidebar.slider if s.label.startswith("Leverage")][0]
    assert lev.max == S.risk.max_leverage == 3
    # force a value the browser widget would never send: Streamlit discards it, and the engine would refuse it anyway
    lev.set_value(5).run()
    after = [s for s in crypto_page.sidebar.slider if s.label.startswith("Leverage")][0]
    assert after.value <= S.risk.max_leverage and not crypto_page.exception
    assert "rc.validate_leverage(leverage, s)" in Path(crypto_app.__file__).read_text(encoding="utf-8")


def test_default_leverage_is_within_the_cap(crypto_page):
    lev = [s for s in crypto_page.sidebar.slider if s.label.startswith("Leverage")][0]
    assert lev.value <= S.risk.max_leverage


def test_journal_tab_shows_progress_not_statistics_until_fifty_trades(crypto_page):
    msgs = " ".join(w.value for w in crypto_page.warning)
    assert "of 50 closed paper trades" in msgs
