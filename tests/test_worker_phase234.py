"""The worker with charts, buttons, the bot, the digest and the startup alert all switched on."""
import dataclasses
from types import SimpleNamespace

import pandas as pd

import worker as wk
from alert_fakes import FakeApi, FakeRenderer, RichCapture, msg, tap
from alerts.channels import Notifier
from alerts.store import AlertStore
from alerts.telegram_bot import TelegramBot
from data import delta_settings as ds
from data import synthetic
from data.feeds import Snapshot
from paper.journal import Journal
from strategy.crypto_engine import SignalOutcome

S = ds.load_settings()
CFG = ds.Alerts(terminal=True, sound=False, desktop=False, telegram=True, banner_minutes=60)
DF = synthetic.make_btc(400, seed=11)
BAR = pd.Timedelta(minutes=15)


class OneFeed:
    exhausted, check_stale = False, False

    def __init__(self, n=300, now=None):
        self.n, self.now = n, now

    def poll(self):
        now = self.now or DF.index[self.n] + pd.Timedelta(seconds=5)
        return Snapshot(DF.iloc[: self.n + 1], None, float(DF.open.iloc[self.n]), 0.0, now, now)


def position(i, name):
    e = float(DF.open.iloc[i + 1])
    return SimpleNamespace(side="LONG", time=DF.index[i], entry=e, sl=e - 300, tp1=e + 540, tp2=e + 900, rr=2.0, score=4.0,
                           strategy=name, reasons=["test"], trail=0.0)


def confirmed(ctx, pats, lv, i, name, s):
    return [SignalOutcome("confirmed", name, "LONG", position(i, name), trigger_time=DF.index[i - 1], confirm_time=DF.index[i])]


def forming(ctx, pats, lv, i, name, s):
    return [SignalOutcome("forming", name, "LONG", None, DF.index[i], None, DF.index[i] + 2 * BAR, prospect=position(i, name))]


def make(monkeypatch, detail, renderer=None, bot=True, s=S, feed=None, strategies=("momentum",)):
    cap, out = RichCapture(), []
    n = Notifier(CFG, out=out.append, beep=lambda: None, desktop=lambda t, x: None, telegram=cap.send_plain,
                 telegram_configured=True, telegram_rich=cap.send_rich, telegram_photo=cap.send_photo)
    j, store = Journal(":memory:", s), AlertStore(":memory:")
    w = wk.Worker(feed or OneFeed(), j, store, n, s, "BTCUSD", "15m", strategies, 5_000, 2, renderer)
    if bot:
        w.attach_bot(TelegramBot(FakeApi(), store, j, w))
    monkeypatch.setattr(wk, "crypto_signal_detail", detail)
    return w, cap, out


# ---------------------------------------------------------------- charts
def test_confirmed_alert_carries_the_chart_and_the_decision_buttons(monkeypatch):
    r = FakeRenderer()
    w, cap, _ = make(monkeypatch, confirmed, r)
    w.tick()
    text, image, buttons = cap.rich[0]
    assert " | LONG" in text and image == r.png
    tid = int(w.journal.trades().iloc[0].id)
    assert [b["callback_data"] for b in buttons[0]] == [f"d:take:{tid}", f"d:skip:{tid}"]
    assert r.calls[0]["plan"] is not None and r.calls[0]["candles"] == S.notifications.chart.candles


def test_forming_alert_carries_a_chart_with_the_prospective_levels_but_no_buttons(monkeypatch):
    r = FakeRenderer()
    w, cap, _ = make(monkeypatch, forming, r)
    w.tick()
    text, image, buttons = cap.rich[0] if cap.rich else (cap.plain[0], None, None)
    assert "SETUP FORMING" in text and image == r.png and not buttons
    assert r.calls[0]["prospect"] is not None and r.calls[0].get("plan") is None


def test_no_renderer_or_a_failed_render_means_plain_text_and_the_alert_still_arrives(monkeypatch):
    for renderer in (None, FakeRenderer(ready=False)):
        w, cap, _ = make(monkeypatch, confirmed, renderer)
        w.tick()
        assert any(" | LONG" in t for t in [c[0] for c in cap.rich] + cap.plain)
        assert all(c[1] is None for c in cap.rich)


def test_no_chart_is_drawn_for_an_alert_that_is_not_delivered(monkeypatch):
    r = FakeRenderer()
    n = S.notifications
    quiet = dataclasses.replace(S, notifications=dataclasses.replace(n, quiet_hours=dataclasses.replace(n.quiet_hours, enabled=True, start="00:00", end="23:59")))
    w, cap, _ = make(monkeypatch, forming, r, s=quiet)
    w.tick()
    assert r.calls == [] and cap.rich == [] and cap.plain == []


def test_no_chart_is_drawn_when_telegram_is_not_configured(monkeypatch):
    r = FakeRenderer()
    w, cap, out = make(monkeypatch, confirmed, r)
    w.notifier = Notifier(ds.Alerts(True, False, False, False, 60), out=out.append)
    w.tick()
    assert r.calls == [] and any(" | LONG" in o for o in out)


def test_buttons_appear_only_when_the_bot_is_attached(monkeypatch):
    w, cap, _ = make(monkeypatch, confirmed, FakeRenderer(), bot=False)
    w.tick()
    assert cap.rich[0][2] is None or cap.rich == []


# ---------------------------------------------------------------- a tapped button reaches the journal
def test_a_tap_on_the_alert_is_recorded_in_the_journal_and_nowhere_else(monkeypatch):
    w, cap, _ = make(monkeypatch, confirmed, FakeRenderer())
    w.tick()
    tid = int(w.journal.trades().iloc[0].id)
    w.bot.api.updates = [tap(f"d:take:{tid}", uid=5)]
    w.store.set("tg_offset", "1")
    before = w.journal.trades().drop(columns=["updated_at"]).to_dict("records")
    w.tick()
    assert w.journal.decisions().iloc[0].decision == "take" and w.counts["bot_updates"] >= 1
    assert w.journal.trades().drop(columns=["updated_at"]).to_dict("records") == before


# ---------------------------------------------------------------- /pause and /resume
def test_pause_command_drops_informational_alerts_but_never_a_confirmed_one(monkeypatch):
    w, cap, out = make(monkeypatch, forming, FakeRenderer())
    w.store.set("tg_offset", "1")
    w.bot.api.updates = [msg("/pause", uid=2)]
    w.tick()
    assert w.paused and "PAUSED" in w.bot.api.sent[0] and cap.rich == [] and not any("SETUP FORMING" in o for o in out)
    assert w.counts["suppressed_paused"] == 1
    w.store.set("last_candle:BTCUSD:15m", "")
    monkeypatch.setattr(wk, "crypto_signal_detail", confirmed)
    w.strategies = ("breakout",)
    w.tick()
    assert any(" | LONG" in c[0] for c in cap.rich), "a confirmed setup must get through a pause"


def test_resume_reports_how_many_alerts_were_dropped(monkeypatch):
    w, cap, _ = make(monkeypatch, forming, FakeRenderer())
    w.store.set("tg_offset", "1")
    w.bot.api.updates = [msg("/pause", uid=2)]
    w.tick()
    w.bot.api.updates = [msg("/resume", uid=3)]
    w.tick()
    assert not w.paused and "1 alert(s) were dropped" in w.bot.api.sent[-1] and "none were queued" in w.bot.api.sent[-1]


def test_status_and_last_and_today_answer_with_real_state(monkeypatch):
    w, cap, _ = make(monkeypatch, confirmed, FakeRenderer())
    w.tick()
    s, last, today = w.status_text(), w.last_text(), w.today_text()
    assert "STATUS BTCUSD 15m" in s and "Worker alive" in s and "feed: ok" in s and "Last closed candle" in s
    assert "LAST ALERTS" in last and "confirmed" in last
    assert "Triggers" in today and "confirmed 1" in today


# ---------------------------------------------------------------- startup, heartbeat, digest
def test_a_first_start_and_a_restart_are_worded_differently_and_never_suppressed(monkeypatch):
    n = S.notifications
    quiet = dataclasses.replace(S, notifications=dataclasses.replace(n, quiet_hours=dataclasses.replace(n.quiet_hours, enabled=True, start="00:00", end="23:59")))
    w, cap, out = make(monkeypatch, lambda *a: [SignalOutcome("none", "x")], s=quiet)
    w.announce_start()
    w._drain(w._now)
    assert any("WORKER STARTED" in o for o in out)
    w.announce_start()
    w._now = w._now + pd.Timedelta(seconds=5)
    w.announce_start()
    w._drain(w._now)
    assert any("WORKER RESTARTED" in o and "Previous start" in o for o in out)


def test_heartbeat_reports_feed_status(monkeypatch):
    w, cap, out = make(monkeypatch, lambda *a: [SignalOutcome("none", "x")])
    w.tick()
    t = DF.index[300] + pd.Timedelta(hours=S.worker.heartbeat_hours, seconds=5)
    w.feed = OneFeed(300, now=t)
    w.tick()
    hb = [o for o in out if "Heartbeat" in o]
    assert hb and "Feed: ok, last good poll 0s ago, 0 failed poll(s) in a row" in hb[0]


def test_the_digest_goes_out_once_per_local_day_at_the_configured_time(monkeypatch):
    nothing = lambda *a: [SignalOutcome("none", "x")]
    w, cap, out = make(monkeypatch, nothing)
    day = pd.Timestamp("2026-12-25 15:31", tz="UTC")                                        # 21:01 IST, digest time is 21:00
    w.feed = OneFeed(300, now=day)
    w.tick()
    w.tick()
    assert sum("DAILY DIGEST" in o for o in out) == 1                                       # not on the second poll
    w.feed = OneFeed(300, now=day + pd.Timedelta(days=1))
    w.tick()
    assert sum("DAILY DIGEST" in o for o in out) == 2


def test_no_digest_before_its_time_or_when_switched_off(monkeypatch):
    nothing = lambda *a: [SignalOutcome("none", "x")]
    w, cap, out = make(monkeypatch, nothing)
    w.feed = OneFeed(300, now=pd.Timestamp("2026-12-25 15:00", tz="UTC"))                   # 20:30 IST
    w.tick()
    assert not any("DAILY DIGEST" in o for o in out)
    n = S.notifications
    off = dataclasses.replace(S, notifications=dataclasses.replace(n, digest=dataclasses.replace(n.digest, enabled=False)))
    w2, _, out2 = make(monkeypatch, nothing, s=off)
    w2.feed = OneFeed(300, now=pd.Timestamp("2026-12-25 16:00", tz="UTC"))
    w2.tick()
    assert not any("DAILY DIGEST" in o for o in out2)


def test_a_switched_off_tier_is_still_counted_for_the_digest(monkeypatch):
    n = S.notifications
    off = dataclasses.replace(S, notifications=dataclasses.replace(n, tiers=dataclasses.replace(n.tiers, not_confirmed=False)))
    lost = lambda *a: [SignalOutcome("not_confirmed", "momentum", "LONG", None, DF.index[299], DF.index[300], failed_rule="vwap", detail="close is below VWAP 1.0")]
    w, cap, out = make(monkeypatch, lost, s=off)
    w.tick()
    assert out == [] and cap.rich == [] and cap.plain == []                                 # not sent...
    row = w.store.messages(("not_confirmed",)).iloc[0]
    assert row.delivered == "tier_off" and row.rule == "vwap"                               # ...but recorded with its rule
