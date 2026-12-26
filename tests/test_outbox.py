"""Delivery queue: dedupe, retry with backoff, partial-channel retry, and drop-don't-queue suppression."""
import dataclasses

import pandas as pd
import pytest

from alerts.outbox import Outbox
from alerts.store import AlertStore
from data import delta_settings as ds

S = ds.load_settings()
CFG = dataclasses.replace(S.notifications.outbox, max_attempts=3, base_delay_seconds=10, max_delay_seconds=100)
T0 = pd.Timestamp("2026-12-25 09:15", tz="UTC")


class FakeNotifier:
    """Stands in for Notifier: `fail` names the channels that are broken right now."""

    def __init__(self, channels=("terminal", "telegram"), fail=()):
        self.channels, self.fail, self.sent, self.extras = set(channels), set(fail), [], []

    def enabled_channels(self, kind="", text="", extra=None):
        return set(self.channels)

    def send(self, kind, text, only=None, extra=None):
        target = self.channels if only is None else (self.channels & set(only))
        self.sent.append((kind, sorted(target)))
        self.extras.append(extra)
        return {ch: ch not in self.fail for ch in target}


def box(tmp_path=None, cfg=CFG):
    return Outbox(AlertStore(":memory:" if tmp_path is None else tmp_path / "a.sqlite"), cfg)


# ---------------------------------------------------------------- dedupe
def test_the_same_event_is_queued_once_even_across_restarts(tmp_path):
    b = box(tmp_path)
    key = "confirmed|momentum|LONG|2026-12-25T09:15:00+00:00"
    assert b.queue("confirmed", key, "first", T0) is not None
    assert b.queue("confirmed", key, "again", T0) is None
    again = Outbox(AlertStore(tmp_path / "a.sqlite"), CFG)                 # "restart": fresh objects, same file
    assert again.queue("confirmed", key, "third", T0) is None
    assert again.pending() == 1


def test_different_events_are_not_confused():
    b = box()
    for key in ("confirmed|momentum|LONG|T1", "confirmed|momentum|SHORT|T1", "setup_forming|momentum|LONG|T1",
                "confirmed|breakout|LONG|T1", "confirmed|momentum|LONG|T2"):
        assert b.queue("confirmed", key, "x", T0) is not None
    assert b.pending() == 5


# ---------------------------------------------------------------- delivery
def test_a_delivered_alert_is_not_sent_again():
    b, n = box(), FakeNotifier()
    b.queue("confirmed", "k", "text", T0)
    assert b.drain(n, T0) == {"sent": 1, "retry": 0, "failed": 0}
    assert b.pending() == 0 and b.drain(n, T0)["sent"] == 0 and len(n.sent) == 1


def test_a_failing_channel_is_retried_later_and_only_that_channel():
    b = box()
    n = FakeNotifier(fail=["telegram"])
    b.queue("confirmed", "k", "text", T0)
    assert b.drain(n, T0) == {"sent": 0, "retry": 1, "failed": 0}
    assert n.sent[-1] == ("confirmed", ["telegram", "terminal"])
    assert b.due(T0) == []                                                 # backed off: not due yet
    assert len(b.due(T0 + pd.Timedelta(seconds=10))) == 1                  # base delay
    n.fail.clear()
    assert b.drain(n, T0 + pd.Timedelta(seconds=10))["sent"] == 1
    assert n.sent[-1] == ("confirmed", ["telegram"])                       # the terminal is NOT written to twice
    assert b.pending() == 0


def test_backoff_doubles_and_is_capped_then_gives_up():
    b = box(cfg=dataclasses.replace(CFG, max_attempts=4, base_delay_seconds=10, max_delay_seconds=25))
    n = FakeNotifier(fail=["telegram"])
    b.queue("confirmed", "k", "text", T0)
    now, delays = T0, []
    for _ in range(3):
        b.drain(n, now)
        row = next(r for r in [dict(x) for x in _rows(b)] if r["id"] == 1)
        delays.append((pd.Timestamp(row["next_attempt_at"]) - now).total_seconds())
        now = pd.Timestamp(row["next_attempt_at"])
    assert delays == [10, 20, 25]                                          # 10, 20, then capped at 25
    assert b.drain(n, now) == {"sent": 0, "retry": 0, "failed": 1}         # 4th attempt: given up
    assert b.pending() == 0 and _rows(b)[0]["state"] == "failed"


def test_nothing_is_lost_when_every_channel_is_switched_off():
    b, n = box(), FakeNotifier(channels=())
    b.queue("heartbeat", "k", "text", T0)
    assert b.drain(n, T0)["sent"] == 1 and n.sent == []


def _rows(b):
    with b.store.connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM outbox ORDER BY id")]
