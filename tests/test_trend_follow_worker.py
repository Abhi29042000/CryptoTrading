"""Stage 4: trend_follow inside the alert worker. Replays a long synthetic series candle by candle (loosened filters, so it trades
often enough to test mechanics; nothing here says anything about profitability)."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import golden_helpers as g
import worker as wk
from alerts.channels import Notifier
from alerts.digest import day_summary, format_digest
from alerts.format import AlertContext, format_observed
from alerts.store import AlertStore
from data import delta_settings as ds
from data import synthetic
from data.feeds import ReplayFeed, StaticFeed
from paper.journal import Journal
from strategy import trend_follow as tfs
from strategy import trend_follow_backtest as tb

N = 9000
CFG = ds.Alerts(terminal=True, sound=False, desktop=False, telegram=False, banner_minutes=60)


@pytest.fixture(scope="module")
def df():
    d = synthetic.make_btc(N, freq="15min", seed=5)
    d.index = pd.date_range("2026-01-01", periods=N, freq="15min", tz="UTC")
    return d


def settings(mode: str):
    base = g.pinned_settings()
    loose = dataclasses.replace(base.trend_follow, adx_min=10.0, vol_mult=0.5, use_macd=False, max_ext_atr=3.0, mode=mode)
    return dataclasses.replace(base, trend_follow=loose)


@pytest.fixture(scope="module")
def backtest(df):
    return tb.run_trend_follow(df, settings("paper"), 5000.0, 2.0)


def worker_for(df, s, start, tmp_path, name="w", feed=None):
    path = str(tmp_path / f"{name}.sqlite")
    out = []
    feed = feed or ReplayFeed(df, start, window=300, step=1)
    w = wk.Worker(feed, Journal(path, s), AlertStore(path), Notifier(CFG, out=out.append), s, "BTCUSD", "15m", (), 5000.0, 2.0)
    w._caught_up = True
    return w, out


def replay(w, ticks):
    for _ in range(ticks):
        w.tick()


@pytest.fixture(scope="module")
def start_and_ticks(backtest, df):
    t = backtest.trades.sort_values("signal_time")
    first = int(df.index.get_loc(t.signal_time.iloc[0]))
    last = int(df.index.get_loc(t.exit_time.iloc[1])) + 3
    return first - 4, last - first + 6


@pytest.fixture(scope="module")
def observe_run(df, tmp_path_factory, start_and_ticks):
    start, ticks = start_and_ticks
    w, out = worker_for(df, settings("observe"), start, tmp_path_factory.mktemp("obs"))
    replay(w, ticks)
    return w, out


@pytest.fixture(scope="module")
def paper_run(df, tmp_path_factory, start_and_ticks):
    start, ticks = start_and_ticks
    w, out = worker_for(df, settings("paper"), start, tmp_path_factory.mktemp("paper"))
    replay(w, ticks)
    return w, out


# --------------------------------------------------------------------------------------------- observe mode (the default)
def test_observe_mode_sends_observed_alerts_and_logs_nothing(observe_run):
    w, out = observe_run
    msgs = w.store.messages(("observed",), limit=50)
    assert len(msgs) >= 2 and w.counts["observed"] == len(msgs)
    assert w.journal.trades().empty, "observe mode must not create paper trades"
    texts = [o for o in out if "OBSERVE ONLY" in o]
    assert texts and not [o for o in out if " | LONG" in o or " | SHORT" in o], "no alert may look tradeable"
    assert all("Nothing to place or cancel" in t for t in texts)
    kinds = set(w.store.messages(limit=500).kind)
    assert "confirmed" not in kinds and "alert" not in kinds


def test_forming_and_failed_windows_are_logged_but_never_sent(observe_run):
    w, out = observe_run
    allm = w.store.messages(limit=1000)
    logged = allm[allm.kind.isin(["tf_forming", "tf_not_confirmed"])]
    assert len(logged) > 0 and set(logged.delivered) == {"observe_log"}
    assert not any("tf_" in o for o in out)
    d = day_summary(w.store, w.journal, w.s, w._now, "UTC")
    assert d["triggers"] == 0, "trend_follow must not inflate the existing digest's trigger count"


def test_observed_is_informational_so_pause_silences_it(df, tmp_path, start_and_ticks):
    start, ticks = start_and_ticks
    w, out = worker_for(df, settings("observe"), start, tmp_path)
    w.store.set("paused", "1")
    replay(w, ticks)
    assert w.counts["observed"] >= 1 and not [o for o in out if "OBSERVE ONLY" in o]
    assert all(str(x).startswith("suppressed:paused") for x in w.store.messages(("observed",), limit=50).delivered)


def test_digest_mentions_observed_only_when_there_are_some(observe_run):
    w, _ = observe_run
    day = pd.Timestamp(w.store.messages(("observed",), limit=1).created_at.iloc[0])           # the replay crosses midnight: ask about that day
    d = day_summary(w.store, w.journal, w.s, day, "UTC")
    assert d["observed"] >= 1
    d["observed"] = 3
    assert "trend_follow (observe only, not journaled): 3" in format_digest(d, "UTC")
    d["observed"] = 0
    assert "trend_follow" not in format_digest(d, "UTC")


def test_strategy_name_in_the_list_is_routed_to_the_separate_path(df, tmp_path):
    path = str(tmp_path / "x.sqlite")
    w = wk.Worker(ReplayFeed(df, 5000, window=300), Journal(path, settings("observe")), AlertStore(path), Notifier(CFG, out=lambda *_: None),
                  settings("observe"), "BTCUSD", "15m", ("trend_follow", "momentum"), 5000.0, 2.0)
    assert w.strategies == ("momentum",) and w.tf_on
    assert "trend_follow (observe)" in w.status_text()


def test_it_can_be_switched_off(df, tmp_path):
    s = settings("observe")
    s = dataclasses.replace(s, trend_follow=dataclasses.replace(s.trend_follow, enabled=False))
    w, out = worker_for(df, s, 5000, tmp_path)
    replay(w, 5)
    assert not w.tf_on and w.counts["observed"] == 0 and "trend_follow" not in w.status_text()


def test_a_feed_without_long_history_is_survivable(df, tmp_path):
    class NoLong(ReplayFeed):
        long_frame = None
    w, out = worker_for(df, settings("observe"), 5000, tmp_path, feed=NoLong(df, 5000, window=300))
    replay(w, 5)
    assert w.counts["tf_no_history"] == 5 and w.counts["observed"] == 0


def test_a_failing_history_fetch_does_not_stop_the_worker(df, tmp_path):
    class Boom(ReplayFeed):
        def long_frame(self, bars):
            raise ConnectionError("down")
    w, _ = worker_for(df, settings("observe"), 5000, tmp_path, feed=Boom(df, 5000, window=300))
    replay(w, 3)
    assert w.counts["tf_no_history"] == 3


def test_a_candle_is_evaluated_once_even_after_a_restart(df, tmp_path, start_and_ticks):
    start, ticks = start_and_ticks
    w, _ = worker_for(df, settings("observe"), start, tmp_path)
    replay(w, ticks)
    n1 = len(w.store.messages(("observed",), limit=100))
    w2, _ = worker_for(df, settings("observe"), start, tmp_path, name="w")                    # same database, replayed again
    replay(w2, ticks)
    assert len(w2.store.messages(("observed",), limit=100)) == n1


# --------------------------------------------------------------------------------------------- paper mode
def test_paper_mode_journals_trades_that_match_the_backtest(backtest, paper_run):
    w, out = paper_run
    tr = w.journal.trades()
    tr = tr[tr.strategy == "trend_follow"]
    assert len(tr) >= 2 and (tr.source == "worker").all()
    closed = tr[tr.status == "closed"].sort_values("signal_time")
    assert len(closed) >= 2
    bt = backtest.trades.set_index("signal_time")
    for r in closed.itertuples():
        b = bt.loc[r.signal_time]
        assert r.entry_time == b.entry_time and r.exit_time == b.exit_time and r.exit_reason == b.exit_reason, r
        assert r.entry_price == pytest.approx(b.entry) and r.net_pnl == pytest.approx(b.net_pnl, rel=1e-6, abs=1e-6)
        assert r.contracts == b.contracts and r.sl == pytest.approx(b.sl)
    assert any(" | LONG" in o or " | SHORT" in o for o in out), "paper mode uses the normal CONFIRMED alert"
    assert any("trails the Supertrend" in o for o in out)


def test_paper_mode_does_not_cancel_a_pending_trend_follow_trade_on_a_price_check(paper_run):
    w, _ = paper_run
    assert not any(why for _, why in w.journal.newly_cancelled)
    assert not (w.journal.trades().status == "cancelled").any()


def test_journal_skips_trend_follow_rows_without_the_long_history(df, paper_run):
    w, _ = paper_run
    w.journal.update_fills(df.iloc[:300], long=w._tf_long)                                  # make sure nothing is left pending/open
    before = w.journal.trades().copy()
    assert w.journal.update_fills(df.iloc[:300]) == 0                                       # no long=: rows must be left alone
    pd.testing.assert_frame_equal(before, w.journal.trades())


# --------------------------------------------------------------------------------------------- text and wiring
def test_format_observed_has_no_tradeable_markers():
    o = tfs.SignalOutcome("confirmed", "trend_follow", "SHORT", None, pd.Timestamp("2026-03-01 08:00", tz="UTC"),
                          pd.Timestamp("2026-03-01 08:30", tz="UTC"), explain={"checks": [("adx", True, "ADX 25 >= 20")]})
    c = AlertContext("BTCUSD", "15m", "Asia/Kolkata")
    t = format_observed(o, type("R", (), {"reason": "too small"})(), c)
    assert "OBSERVE ONLY" in t and " | SHORT" not in t and "Not sizeable: too small" in t and "ADX 25 >= 20" in t


def test_worker_still_imports_no_order_code():
    import subprocess
    code = "import sys, worker; assert 'data.delta_trader' not in sys.modules, 'order code loaded'"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
