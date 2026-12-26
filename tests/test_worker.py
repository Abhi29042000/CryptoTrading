"""Alert worker: closed-candle-only signalling, de-dup across restarts, invalidation/stale/API logic, risk gates, demo replay."""
from types import SimpleNamespace

import pandas as pd
import pytest

import worker as wk
from alerts.channels import Notifier
from alerts.store import AlertStore
from data import delta_settings as ds
from data import synthetic
from data.feeds import ReplayFeed, Snapshot
from paper.journal import Journal
from strategy import risk_crypto as rc
from strategy.crypto_engine import SignalOutcome

import dataclasses
_S0 = ds.load_settings()
# worker plumbing tests need a steady stream of signals; candle confirmation (tested in test_confirmation.py) removes ~90% of them
S = dataclasses.replace(_S0, strategy=dataclasses.replace(_S0.strategy, require_confirmation=False))
CFG = ds.Alerts(terminal=True, sound=False, desktop=False, telegram=False, banner_minutes=60)
BAR = pd.Timedelta(minutes=15)
DF = synthetic.make_btc(400, seed=11)


class ListFeed:
    """Scriptable feed: each poll returns the next item (a Snapshot or an Exception)."""
    exhausted = False

    def __init__(self, items, check_stale=False):
        self.items, self.check_stale = list(items), check_stale

    def poll(self):
        it = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(it, Exception):
            raise it
        return it


def snap(n=300, price=None, forming=True, now=None, df=DF):
    closed = df.iloc[:n]
    now = now or df.index[n] + pd.Timedelta(seconds=5)
    price = float(df.open.iloc[n]) if price is None else price
    if forming:                                                           # a forming candle mistakenly included in the data
        closed = df.iloc[:n + 1]
    return Snapshot(closed, None, price, 0.0, now, now)


def make(feed, tmp_path=None, strategies=("trend_pullback",), leverage=2, s=S, name="w"):
    path = ":memory:" if tmp_path is None else str(tmp_path / f"{name}.sqlite")
    out = []
    n = Notifier(CFG, out=out.append)
    w = wk.Worker(feed, Journal(path, s), AlertStore(path), n, s, "BTCUSD", "15m", strategies, 5_000, leverage)
    return w, out


def nothing(*_a):
    """A strategy that produced no outcome at all (the worker patches crypto_signal_detail, which returns a list)."""
    return [SignalOutcome("none", "trend_pullback")]


def position(i, name, side="LONG", entry=None, sl=None, tp1=None, rr=2.0):
    e = float(DF.open.iloc[i + 1]) if entry is None else entry
    d = 300.0 if side == "LONG" else -300.0
    return SimpleNamespace(side=side, time=DF.index[i], entry=e, sl=e - d if sl is None else sl,
                           tp1=e + d * rr * 0.9 if tp1 is None else tp1, tp2=e + d * rr * 1.5, rr=rr, score=4.0,
                           strategy=name, reasons=["test"])


def sig(side="LONG", entry=None, sl=None, tp1=None, rr=2.0):
    """Patch for crypto_signal_detail: always a confirmed, tradeable outcome."""
    def f(ctx, pats, levels, i, name, s):
        p = position(i, name, side, entry, sl, tp1, rr)
        return [SignalOutcome("confirmed", name, side, p, trigger_time=DF.index[i], confirm_time=DF.index[i])]
    return f


def confirmed_texts(out):
    """Only the tradeable tier carries ' | LONG' / ' | SHORT'; informational tiers use a middle dot."""
    return [o for o in out if " | LONG" in o or " | SHORT" in o]


# ------------------------------------------------------------------ closed candles only
def test_forming_candle_in_the_feed_is_dropped_before_signalling(monkeypatch):
    seen = []
    monkeypatch.setattr(wk, "crypto_signal_detail", lambda ctx, pats, lv, i, name, s: (seen.append(DF.index[i]), nothing())[1])
    w, _ = make(ListFeed([snap(300, forming=True)]))
    out = w.tick()
    assert out["candle"] == DF.index[299]                                  # candle 300 was still forming (now is only 5s after its open)
    assert seen == [DF.index[299]] and DF.index[300] not in seen


def test_one_evaluation_per_closed_candle(monkeypatch):
    calls = []
    monkeypatch.setattr(wk, "crypto_signal_detail", lambda *a: (calls.append(1), nothing())[1])
    w, _ = make(ListFeed([snap(300)]))
    for _ in range(5):                                                      # five polls inside the same candle
        w.tick()
    assert len(calls) == 1
    w.feed = ListFeed([snap(301)])
    w.tick()
    assert len(calls) == 2


# ------------------------------------------------------------------ de-duplication across restarts
def test_same_candle_is_never_alerted_twice_even_after_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(wk, "crypto_signal_detail", sig())
    w1, out1 = make(ListFeed([snap(300)]), tmp_path)
    assert w1.tick()["alerts"] == 1 and len(out1) == 1
    w2, out2 = make(ListFeed([snap(300)]), tmp_path)                        # "restart": fresh objects, same files
    assert w2.tick()["alerts"] == 0 and out2 == []
    assert len(w2.journal.trades()) == 1
    # even if the per-candle marker is lost, the (symbol, tf, strategy, candle) reservation still blocks it
    w2.store.set(f"last_candle:BTCUSD:15m", "")
    assert w2.tick()["alerts"] == 0 and w2.counts["duplicate"] == 1 and len(w2.journal.trades()) == 1


def test_store_reserve_is_at_most_once(tmp_path):
    a, b = AlertStore(tmp_path / "x.sqlite"), AlertStore(tmp_path / "x.sqlite")
    t = DF.index[10]
    assert a.reserve("BTCUSD", "15m", "breakout", t) and not b.reserve("BTCUSD", "15m", "breakout", t)
    assert b.reserve("BTCUSD", "15m", "reversal", t) and b.reserve("BTCUSD", "1h", "breakout", t)


# ------------------------------------------------------------------ live-price validation (skip with logged reason)
@pytest.mark.parametrize("side, price, word", [("LONG", 64_000.0 + 9_999, "TP1"), ("LONG", 60_000.0, "stop"),
                                               ("SHORT", 1.0, "TP1"), ("SHORT", 70_000.0, "stop")])
def test_setup_that_moved_away_is_skipped_without_alert_or_trade(monkeypatch, side, price, word, caplog):
    monkeypatch.setattr(wk, "crypto_signal_detail", sig(side, entry=64_000.0))
    w, out = make(ListFeed([snap(300, price=price)]))
    with caplog.at_level("INFO"):
        w.tick()
    seen = w.store.seen().iloc[0]
    assert seen.outcome == "skipped" and word in seen.reason and w.journal.trades().empty
    assert confirmed_texts(out) == [] and w.counts["alerted"] == 0           # no tradeable alert
    assert any("NO TRADE" in o and word in o for o in out)                   # but you are told why, by its own name
    assert not any("INVALIDATED" in o or "NOT CONFIRMED" in o for o in out)  # neither of those is what happened
    assert any("SKIPPED" in r.message and word in r.message for r in caplog.records)


def test_min_rr_is_enforced(monkeypatch):
    monkeypatch.setattr(wk, "crypto_signal_detail", sig(rr=1.2))
    w, out = make(ListFeed([snap(300)]))
    w.tick()
    assert w.store.seen().iloc[0].outcome == "skipped" and "below the minimum" in w.store.seen().iloc[0].reason
    assert confirmed_texts(out) == [] and any("not tradeable" in o for o in out)


# ------------------------------------------------------------------ risk rules
def test_leverage_above_the_cap_refuses_to_start():
    with pytest.raises(rc.LeverageError):
        make(ListFeed([snap(300)]), leverage=3.5)


def test_liquidation_buffer_rejection_is_recorded_and_not_alerted(monkeypatch):
    monkeypatch.setattr(wk, "crypto_signal_detail", sig(entry=float(DF.open.iloc[300]), sl=float(DF.open.iloc[300]) - 30_000, tp1=float(DF.open.iloc[300]) + 60_000, rr=2.0))
    w, out = make(ListFeed([snap(300)]))
    w.tick()
    seen = w.store.seen().iloc[0]
    assert seen.outcome in ("rejected", "skipped") and confirmed_texts(out) == []
    assert w.journal.trades(status="open").empty


def test_gate_blocks_before_any_signal_is_generated(monkeypatch):
    called = []
    monkeypatch.setattr(wk, "crypto_signal_detail", lambda *a: (called.append(1), nothing())[1])
    w, _ = make(ListFeed([snap(300)]))
    pos = position(299, "trend_pullback")
    w.journal.log_signal(pos, rc.plan_trade(pos, 5_000, 2, S), 5_000, "BTCUSD", "15m", "worker")
    w.tick()
    assert called == [] and w.store.seen().iloc[0].outcome == "blocked" and "position" in w.store.seen().iloc[0].reason.lower()


# ------------------------------------------------------------------ pending setup invalidated
def test_unfilled_limit_that_runs_away_sends_an_invalidated_message(monkeypatch):
    monkeypatch.setattr(wk, "crypto_signal_detail", sig("LONG", entry=float(DF.open.iloc[300])))
    w, out = make(ListFeed([snap(300)]))
    assert w.tick()["alerts"] == 1
    assert w.journal.trades().iloc[0].status == "pending"
    w.feed = ListFeed([snap(300, price=float(DF.open.iloc[300]) * 1.5)])                              # same candles, price rockets past TP1
    w.tick()
    assert w.counts["invalidated"] == 1 and any("INVALIDATED" in o for o in out)
    assert w.journal.trades().iloc[0].status == "cancelled"
    w.tick()
    assert w.counts["invalidated"] == 1                                                              # said once only


# ------------------------------------------------------------------ stale data / API failures
def test_stale_data_alerts_once_per_episode():
    old = snap(300, now=DF.index[299] + 10 * BAR)
    w, out = make(ListFeed([old], check_stale=True))
    w.tick(); w.tick()
    assert w.counts["stale"] == 1 and sum("STALE DATA" in o for o in out) == 1
    w.feed = ListFeed([snap(300)], check_stale=True)
    w.tick()
    assert w.stale is False


def test_three_api_failures_alert_and_recovery_is_announced():
    boom = ConnectionError("down")
    w, out = make(ListFeed([boom]))
    for _ in range(2):
        assert w.tick()["status"] == "api_failure"
    assert out == []
    w.tick()
    assert sum("DATA/API FAILURE" in o for o in out) == 1
    w.tick()
    assert sum("DATA/API FAILURE" in o for o in out) == 1                                   # not repeated on the 4th
    w.feed = ListFeed([snap(300)])
    w.tick()
    assert any("RECOVERED" in o for o in out) and w.failures == 0


# ------------------------------------------------------------------ heartbeat
def test_no_setup_heartbeat_after_n_hours_only():
    w, out = make(ListFeed([snap(300)]))
    w.tick()
    assert w.counts["heartbeat"] == 0
    hrs = S.worker.heartbeat_hours
    t = DF.index[300] + pd.Timedelta(hours=hrs, seconds=5)
    w.feed = ListFeed([Snapshot(DF.iloc[:300], None, 1.0, 0.0, t, t)])
    w.tick()
    assert w.counts["heartbeat"] == 1 and any("no setup" in o for o in out)


# ------------------------------------------------------------------ full demo replay
def test_demo_replay_produces_alerts_and_paper_trades():
    df = synthetic.make_btc(700, seed=11)
    out = []
    j = Journal(":memory:", S)
    w = wk.Worker(ReplayFeed(df, 560, 250, 1), j, AlertStore(":memory:"), Notifier(CFG, out=out.append), S, "BTCUSD", "15m",
                  tuple(S.strategy.strategies), 5_000, 2)
    w.run(0, sleep=lambda x: None)
    t = j.trades()
    assert w.counts["alerted"] >= 2 and len(out) >= 2
    assert len(t) >= 2 and set(t.source) == {"worker"} and (t.status == "closed").sum() >= 1
    assert all("Place the stop-loss on the exchange" in o for o in out if " | LONG" in o or " | SHORT" in o)
    assert len(t.signal_time.unique()) == len(t)                                                     # one trade per candle
