import logging
from datetime import date, datetime

import pandas as pd
import pytest
import requests

import config
from data import kite_option_chain as koc
from data import nse, retry
from data import oi_snapshots as snap
from data.kite_client import KiteData
from data.trading_calendar import IST
from jobs import morning, notify
from tests.fakes import FakeKite
from tests.test_nse_archive import SAMPLE

MON_0845 = datetime(2026, 12, 21, 8, 45, tzinfo=IST)


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Redirect every path the job writes to, silence sleeps, and mock NSE."""
    monkeypatch.setattr(retry, "_sleep", lambda s: None)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path / "snaps")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "FII_DII_CSV", tmp_path / "fii.csv")
    monkeypatch.setattr(config, "FII_DII_DERIV_CSV", tmp_path / "deriv.csv")
    hol = tmp_path / "holidays.csv"
    hol.write_text("date,name\n2026-12-25,Christmas\n")
    monkeypatch.setattr(config, "HOLIDAYS_CSV", hol)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "")
    monkeypatch.setattr(nse, "fii_dii", lambda: pd.DataFrame([{"fii_net": -1500.0, "dii_net": 2500.0, "date": pd.Timestamp("2026-12-18")}]))
    monkeypatch.setattr(nse, "fetch_participant_oi", lambda day: nse.parse_participant_oi(SAMPLE, day))
    return tmp_path


def job(kite=None, **kw):
    kite = kite or FakeKite(n_strikes=20)
    kw.setdefault("now", MON_0845)
    return morning.run(kd=KiteData(kite=kite), symbols=kw.pop("symbols", ["NIFTY"]), **kw), kite


def statuses(results):
    return {r.name: r.status for r in results}


def test_happy_path_writes_everything(sandbox):
    (code, res), kite = job()
    assert code == 0, [(r.name, r.status, r.detail) for r in res]
    assert set(statuses(res).values()) == {"ok"}
    assert (sandbox / "cache" / "candles_NIFTY_day.parquet").exists()
    assert (sandbox / "cache" / "candles_NIFTY_15minute.parquet").exists()
    assert (sandbox / "cache" / "candles_NIFTY_15minute.meta.json").exists()          # fetched_at stored
    assert (sandbox / "cache" / "instruments_NFO.parquet").exists()
    assert (sandbox / "snaps" / "oi_2026-12-21.parquet").exists()
    assert len(pd.read_csv(sandbox / "fii.csv")) == 1
    assert (sandbox / "fii.meta.json").exists()
    assert set(pd.read_csv(sandbox / "deriv.csv").client) == {"CLIENT", "DII", "FII", "PRO"}
    report = (sandbox / "reports" / "2026-12-21.md").read_text(encoding="utf-8")
    for needle in ("## NIFTY", "Floor pivots", "Bias score", "FII/DII cash flow bias", "FII derivatives positioning", "Job steps"):
        assert needle in report


def test_15m_candles_limited_to_recent_sessions(sandbox):
    job()
    df = pd.read_parquet(sandbox / "cache" / "candles_NIFTY_15minute.parquet")
    assert len(set(df.index.date)) <= morning.SESSIONS_15M


def test_expired_token_prints_login_url_and_stops(sandbox, caplog):
    caplog.set_level(logging.INFO)
    (code, res), kite = job(FakeKite(n_strikes=5, token_ok=False))
    assert code == morning.EXIT_TOKEN
    assert [r.name for r in res] == ["token"]
    assert "https://kite.zerodha.com/connect/login" in caplog.text
    assert "never automates login" in caplog.text
    assert kite.instrument_calls == 0 and not (sandbox / "reports").exists()


def test_one_failing_step_does_not_stop_the_rest(sandbox, monkeypatch):
    def boom():
        raise ConnectionError("nse down")
    monkeypatch.setattr(nse, "fii_dii", boom)
    (code, res), _ = job()
    st = statuses(res)
    assert code == morning.EXIT_STEP_FAILED
    assert st["flows"] == "failed"                                   # cash failed, participant OI part still stored
    assert st["baseline"] == "ok" and st["report"] == "ok" and st["candles"] == "ok"
    assert (sandbox / "deriv.csv").exists() and not (sandbox / "fii.csv").exists()
    assert (sandbox / "snaps" / "oi_2026-12-21.parquet").exists()
    report = (sandbox / "reports" / "2026-12-21.md").read_text(encoding="utf-8")
    assert "Some steps did not complete" in report and "flows" in report


def test_kite_quote_failure_isolated_to_baseline_step(sandbox):
    (code, res), _ = job(FakeKite(n_strikes=5, fail_quote_times=99))
    st = statuses(res)
    assert st["baseline"] == "failed" and st["candles"] == "ok" and st["flows"] == "ok" and st["report"] == "ok"
    report = (sandbox / "reports" / "2026-12-21.md").read_text(encoding="utf-8")
    assert "Option chain unavailable" in report                       # report still produced, honestly flagged


def test_kite_unreachable_skips_kite_steps_but_runs_the_rest(sandbox):
    class Down(FakeKite):
        def profile(self):
            raise ConnectionError("no route to host")
    (code, res), kite = job(Down(n_strikes=5))
    st = statuses(res)
    assert st["token"] == "failed"
    assert st["instruments"] == st["candles"] == st["baseline"] == "skipped"
    assert st["flows"] == "ok" and st["report"] == "ok"
    assert code == morning.EXIT_STEP_FAILED and kite.instrument_calls == 0


def test_dry_run_writes_nothing_and_sends_nothing(sandbox, monkeypatch):
    sent = []
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "c")
    monkeypatch.setattr(notify, "send_telegram", lambda *a, **k: sent.append(1))
    (code, res), _ = job(dry_run=True)
    assert code == 0 and sent == []
    written = [p for p in sandbox.rglob("*") if p.is_file() and p.name != "holidays.csv"]
    assert written == []


@pytest.mark.parametrize("when", [datetime(2026, 12, 19, 8, 45, tzinfo=IST),     # Saturday
                                  datetime(2026, 12, 20, 8, 45, tzinfo=IST),     # Sunday
                                  datetime(2026, 12, 25, 8, 45, tzinfo=IST)])    # NSE holiday (Friday)
def test_skips_weekends_and_holidays(sandbox, when):
    (code, res), kite = job(now=when)
    assert (code, res) == (0, [])
    assert kite.instrument_calls == 0 and not (sandbox / "reports").exists()


def test_force_runs_on_holiday(sandbox):
    (code, res), _ = job(now=datetime(2026, 12, 25, 8, 45, tzinfo=IST), force=True)
    assert res and code == 0


def test_rerun_does_not_duplicate_history_or_overwrite_baseline(sandbox):
    job()
    first = pd.read_parquet(sandbox / "snaps" / "oi_2026-12-21.parquet")
    kite2 = FakeKite(n_strikes=20, oi_fn=lambda k, s: 5)
    job(kite2)
    assert len(pd.read_csv(sandbox / "fii.csv")) == 1
    assert len(pd.read_csv(sandbox / "deriv.csv")) == 4
    second = pd.read_parquet(sandbox / "snaps" / "oi_2026-12-21.parquet")
    assert second.ce_oi.tolist() == first.ce_oi.tolist()


def test_baseline_not_saved_after_the_open_without_force(sandbox, caplog):
    (code, res), _ = job(now=datetime(2026, 12, 21, 10, 30, tzinfo=IST))
    assert not (sandbox / "snaps" / "oi_2026-12-21.parquet").exists()
    assert "baseline NOT saved" in caplog.text


def test_report_shows_yesterdays_oi_change_against_prior_snapshot(sandbox):
    # Prior snapshot (Fri 18th, i.e. Thursday's close) with every strike at 1,000 OI
    k = FakeKite(n_strikes=20)
    prior = koc.fetch_raw_chain(k, "NIFTY", today=date(2026, 12, 18)).chain
    prior = prior.assign(ce_oi=1000, pe_oi=1000)
    exp = date(2026, 12, 22)
    snap.save_snapshot(prior, "NIFTY", exp, date(2026, 12, 18))
    (code, res), _ = job(k)
    report = (sandbox / "reports" / "2026-12-21.md").read_text(encoding="utf-8")
    assert "vs snapshot 2026-12-18" in report


def test_telegram_sent_when_configured(sandbox, monkeypatch):
    sent = []
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "c")
    monkeypatch.setattr(notify, "send_telegram", lambda text, *a, **k: sent.append(text) or 1)
    (code, res), _ = job()
    assert len(sent) == 1 and "TradeDesk morning report" in sent[0]
    assert statuses(res)["notify"] == "ok"


def test_telegram_failure_is_tolerated_and_token_never_logged(sandbox, monkeypatch, caplog):
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "SECRET123")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "c")

    def fake_post(url, **kw):
        raise requests.ConnectionError(f"HTTPSConnectionPool: failed for {url}")
    monkeypatch.setattr(requests, "post", fake_post)
    (code, res), _ = job()
    assert statuses(res)["notify"] == "failed" and statuses(res)["report"] == "ok"
    assert "SECRET123" not in caplog.text
    assert all("SECRET123" not in r.detail for r in res)


def test_split_message_respects_limit_and_keeps_all_text():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(300))
    parts = notify.split_message(text, 1000)
    assert all(len(p) <= 1000 for p in parts) and "".join(parts) == text + ("" if text.endswith("\n") else "")


def test_participant_bias():
    from analysis.flows import participant_bias
    df = pd.concat([nse.parse_participant_oi(SAMPLE, date(2026, 12, 17)).assign(idx_fut_short=lambda d: d.idx_fut_short),
                    nse.parse_participant_oi(SAMPLE, date(2026, 12, 18))], ignore_index=True)
    out = participant_bias(df)
    assert out["bias_score"] == -0.5          # FII 90k long vs 160k short = 36% long; no day-over-day change
    assert participant_bias(df.iloc[0:0].assign(client=[]))["bias_score"] == 0.0
