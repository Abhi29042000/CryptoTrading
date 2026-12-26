"""Shared fakes for the alert tests. Nothing here touches the network, a browser, a sound card or the desktop."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from alerts.telegram_api import TelegramError
from data import delta_settings as ds
from paper.journal import Journal
from strategy import risk_crypto as rc

S = ds.load_settings()
T0 = pd.Timestamp("2026-12-25 09:15", tz="UTC")


class FakeApi:
    """Stands in for TelegramApi. `updates` is what getUpdates will hand over next; `fail` makes get_updates raise."""
    chat_id = "42"

    def __init__(self, updates=(), fail=None):
        self.updates, self.fail = list(updates), fail
        self.offsets, self.sent, self.answered, self.removed = [], [], [], []

    def get_updates(self, offset=None):
        self.offsets.append(offset)
        if self.fail:
            raise self.fail
        out, self.updates = self.updates, []
        return out

    def send_message(self, text, buttons=None):
        self.sent.append(text)
        return 1

    def answer_callback(self, callback_id, text=""):
        self.answered.append((callback_id, text))

    def remove_buttons(self, chat_id, message_id):
        self.removed.append((chat_id, message_id))


class FakeHost:
    """The BotHost the bot talks to. Records calls; `paused` mimics the single flag the bot may change."""

    def __init__(self):
        self.calls, self.paused = [], False

    def status_text(self):
        self.calls.append("status")
        return "STATUS ok"

    def last_text(self):
        self.calls.append("last")
        return "LAST ok"

    def today_text(self):
        self.calls.append("today")
        return "TODAY ok"

    def set_paused(self, paused):
        self.calls.append("pause" if paused else "resume")
        self.paused = paused
        return "paused" if paused else "resumed"


class FakeRenderer:
    """A ChartRenderer that never starts a browser."""

    def __init__(self, ready=True, png=b"\x89PNG-fake"):
        self.ready, self.png, self.calls, self.stopped = ready, png, [], False

    def snapshot(self, df, ctx, pats, levels, **kw):
        self.calls.append(kw)
        return self.png if self.ready else None

    def stop(self):
        self.stopped = True


class RichCapture:
    """Captures what the Telegram channel was asked to send: (text, image, buttons) and the photo-only calls."""

    def __init__(self, fail_photo=False, fail_text=False):
        self.rich, self.photos, self.plain = [], [], []
        self.fail_photo, self.fail_text = fail_photo, fail_text

    def send_rich(self, text, image=None, buttons=None):
        if self.fail_text:
            raise TelegramError("sendMessage", 500)
        self.rich.append((text, image, buttons))

    def send_photo(self, text, image):
        if self.fail_photo:
            raise TelegramError("sendPhoto", 500)
        self.photos.append((text, image))

    def send_plain(self, text):
        self.plain.append(text)


def journal_with_trade(strategy="momentum", side="LONG"):
    """A Journal holding one worker trade; returns (journal, trade_id)."""
    j = Journal(":memory:", S)
    e = 50_000.0
    pos = SimpleNamespace(side=side, time=T0, entry=e, sl=e - 400, tp1=e + 800, tp2=e + 1200, rr=2.0, score=4.0,
                          strategy=strategy, reasons=["t"], trail=0.0)
    plan = rc.plan_trade(pos, 5_000, 2, S)
    assert plan, getattr(plan, "reason", "")
    return j, j.log_signal(pos, plan, 5_000, "BTCUSD", "15m", "worker")


def msg(text, chat=42, uid=1):
    return {"update_id": uid, "message": {"message_id": uid, "chat": {"id": chat}, "text": text}}


def tap(data, chat=42, uid=1, cid="cb1"):
    return {"update_id": uid, "callback_query": {"id": cid, "data": data, "message": {"message_id": 7, "chat": {"id": chat}}}}
