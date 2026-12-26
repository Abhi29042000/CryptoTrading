"""Telegram delivery of charts and buttons through the Notifier and the outbox, plus the per-tier sounds."""
import pandas as pd
import pytest

from alert_fakes import RichCapture
from alerts import channels
from alerts.channels import TONES, Notifier
from alerts.outbox import Outbox
from alerts.store import AlertStore
from alerts.telegram_api import CAPTION_LIMIT
from data import delta_settings as ds

S = ds.load_settings()
CFG = ds.Alerts(terminal=True, sound=True, desktop=False, telegram=True, banner_minutes=60)
T0 = pd.Timestamp("2026-12-25 09:15", tz="UTC")
BTN = [[{"text": "Taking it", "callback_data": "d:take:1"}]]
PNG = b"\x89PNG"


def notifier(cap, cfg=CFG, beeps=None):
    out = []
    return Notifier(cfg, out=out.append, beep=(lambda k: beeps.append(k)) if beeps is not None else (lambda k: None),
                    desktop=lambda t, x: None, telegram=cap.send_plain, telegram_configured=True,
                    telegram_rich=cap.send_rich, telegram_photo=cap.send_photo), out


def drain(box, n, now=T0):
    return box.drain(n, now)


def test_a_short_alert_goes_as_one_photo_message_with_its_buttons():
    cap = RichCapture()
    n, _ = notifier(cap)
    n.send("confirmed", "short", extra={"image": PNG, "buttons": BTN})
    assert cap.rich == [("short", PNG, BTN)] and cap.photos == [] and cap.plain == []


def test_a_long_alert_sends_text_with_buttons_and_the_photo_on_its_own_channel():
    cap = RichCapture()
    n, _ = notifier(cap)
    long = "x" * (CAPTION_LIMIT + 5)
    assert n.enabled_channels("confirmed", long, {"image": PNG}) == {"terminal", "telegram", "telegram_photo"}
    res = n.send("confirmed", long, extra={"image": PNG, "buttons": BTN})
    assert cap.rich == [(long, None, BTN)] and cap.photos == [(long, PNG)]          # text carries the buttons; photo stands alone
    assert res["telegram"] and res["telegram_photo"]


def test_no_image_and_no_buttons_uses_the_plain_path_unchanged():
    cap = RichCapture()
    n, _ = notifier(cap)
    n.send("heartbeat", "hello")
    assert cap.plain == ["hello"] and cap.rich == []


def test_buttons_without_an_image_still_go_with_the_text():
    cap = RichCapture()
    n, _ = notifier(cap)
    n.send("confirmed", "text", extra={"image": None, "buttons": BTN})
    assert cap.rich == [("text", None, BTN)]


def test_a_failed_photo_is_retried_alone_and_the_text_is_never_sent_twice():
    cap = RichCapture(fail_photo=True)
    n, _ = notifier(cap)
    box = Outbox(AlertStore(":memory:"), S.notifications.outbox)
    long = "y" * (CAPTION_LIMIT + 5)
    box.queue("confirmed", "k", long, T0, image=PNG, buttons=BTN)
    assert box.drain(n, T0) == {"sent": 0, "retry": 1, "failed": 0}
    assert len(cap.rich) == 1 and cap.photos == []
    cap.fail_photo = False
    assert box.drain(n, T0 + pd.Timedelta(seconds=30)) == {"sent": 1, "retry": 0, "failed": 0}
    assert len(cap.rich) == 1 and len(cap.photos) == 1                               # the text was NOT repeated


def test_the_outbox_keeps_the_image_until_delivery_then_frees_it():
    cap = RichCapture()
    n, _ = notifier(cap)
    box = Outbox(AlertStore(":memory:"), S.notifications.outbox)
    box.queue("setup_forming", "k", "t", T0, image=PNG)
    with box.store.connect() as c:
        assert c.execute("SELECT image FROM outbox").fetchone()[0] == PNG
    box.drain(n, T0)
    with box.store.connect() as c:
        assert c.execute("SELECT image FROM outbox").fetchone()[0] is None


def test_images_are_only_wanted_when_telegram_can_show_them():
    cap = RichCapture()
    assert notifier(cap)[0].wants_images
    off = Notifier(ds.Alerts(True, True, False, False, 60), out=lambda s: None, telegram_configured=True)
    assert not off.wants_images
    assert not Notifier(CFG, out=lambda s: None, telegram_configured=False).wants_images


# ---------------------------------------------------------------- distinct sound per tier
def test_each_tier_has_its_own_tone_and_quiet_tiers_have_none():
    assert TONES["confirmed"] != TONES["setup_forming"] != TONES["invalidated"] != TONES["api_failure"]
    assert len({tuple(v) for v in TONES.values()}) >= 5
    cap, beeps = RichCapture(), []
    n, _ = notifier(cap, beeps=beeps)
    for kind in ("confirmed", "setup_forming", "not_confirmed", "not_tradeable", "heartbeat", "stale"):
        n.send(kind, "x")
    assert beeps == ["confirmed", "setup_forming", "stale"]                         # informational tiers make no sound


def test_the_urgent_tier_is_louder_than_the_heads_up():
    assert len(TONES["confirmed"]) > len(TONES["setup_forming"]) and sum(f for f, _ in TONES["confirmed"]) > sum(f for f, _ in TONES["setup_forming"])
