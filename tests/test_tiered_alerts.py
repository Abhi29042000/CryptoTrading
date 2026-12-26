"""Tiered alerts end to end: the stages the engine reports, and what the worker does with them."""
import dataclasses
from types import SimpleNamespace

import pandas as pd
import pytest

import worker as wk
from alerts.channels import Notifier
from alerts.store import AlertStore
from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from data import delta_settings as ds
from data import synthetic
from data.feeds import Snapshot
from paper.journal import Journal
from strategy.crypto_engine import SignalOutcome, build_crypto_context, crypto_signal_detail, crypto_signal_ex

S = ds.load_settings()                                   # confirmation ON (the shipped default)
S_OFF = dataclasses.replace(S, strategy=dataclasses.replace(S.strategy, require_confirmation=False))
CFG = ds.Alerts(terminal=True, sound=False, desktop=False, telegram=False, banner_minutes=60)
DF = synthetic.make_btc(400, seed=11)
BAR = pd.Timedelta(minutes=15)


class OneFeed:
    exhausted = False
    check_stale = False

    def __init__(self, snap):
        self.snap = snap

    def poll(self):
        return self.snap


def snap(n=300):
    now = DF.index[n] + pd.Timedelta(seconds=5)
    return Snapshot(DF.iloc[:n + 1], None, float(DF.open.iloc[n]), 0.0, now, now)


def make(s=S, strategies=("momentum",), detail=None, monkeypatch=None):
    out = []
    w = wk.Worker(OneFeed(snap()), Journal(":memory:", s), AlertStore(":memory:"), Notifier(CFG, out=out.append), s,
                  "BTCUSD", "15m", strategies, 5_000, 2)
    if detail is not None:
        monkeypatch.setattr(wk, "crypto_signal_detail", detail)
    return w, out


def only(stage, **kw):
    kw.setdefault("trigger_time", DF.index[299])
    return lambda *a: [SignalOutcome(stage, "momentum", kw.pop("side", "LONG"), **kw)]


# ---------------------------------------------------------------- engine: stages and the legacy view
def test_crypto_signal_ex_is_exactly_the_first_outcome():
    """The 2-tuple wrapper must stay byte-identical: the app, the paper runner and the backtest still use it."""
    ctx, pats = build_crypto_context(DF, S), detect_patterns(DF)
    checked, lv = 0, support_resistance(DF.iloc[:60])
    for i in range(60, len(ctx)):
        if i % 25 == 0:
            lv = support_resistance(DF.iloc[: i + 1])                          # refresh levels occasionally
        for name in ("momentum", "breakout", "reversal"):
            pos, why = crypto_signal_ex(ctx, pats, lv, i, name, S)
            first = crypto_signal_detail(ctx, pats, lv, i, name, S)[0]
            assert why == (first.message or None), (i, name)
            assert (pos is None) == (first.position is None), (i, name)
            if pos is not None:                                                # a fresh object each call: compare by value
                assert pos.asdict() == first.position.asdict(), (i, name)
            checked += 1
    assert checked > 500


def test_stage_forming_is_reported_for_a_live_trigger_candle():
    ctx, pats = build_crypto_context(DF, S), detect_patterns(DF)
    lv = support_resistance(DF)
    found = []
    for i in range(60, len(ctx)):
        for o in crypto_signal_detail(ctx, pats, lv, i, "momentum", S):
            found.append(o.stage)
    assert "forming" not in found                                              # only the LAST bar can be 'forming'...
    seen = set()
    for end in range(120, len(DF), 7):                                         # ...so walk the frame, each slice ending live
        c = build_crypto_context(DF.iloc[:end], S)
        for o in crypto_signal_detail(c, detect_patterns(DF.iloc[:end]), lv, len(c) - 1, "momentum", S):
            seen.add(o.stage)
    assert "forming" in seen and {"none"} < seen


def test_a_candle_can_refuse_one_trigger_and_be_a_new_one(monkeypatch):
    """Both events must be reported: the refusal of bar i-1 AND the new trigger on bar i."""
    import strategy.crypto_engine as ce
    ctx = build_crypto_context(DF, S)
    i = len(ctx) - 1
    trig = SimpleNamespace(side="LONG", sl=float(ctx.low.iloc[i - 1]) - 50, tp1=float(ctx.close.iloc[i - 1]) + 500,
                           tp2=0.0, score=4.0, strategy="momentum", reasons=["x"], trail=0.0,
                           entry=float(ctx.close.iloc[i - 1]), time=ctx.index[i - 1], rr=2.0)
    monkeypatch.setattr(ce, "_trigger", lambda c, p, l, j, n: trig)
    monkeypatch.setattr(ce, "_confirm_detail", lambda *a: (None, "vwap", "close is below VWAP 1.0"))
    out = crypto_signal_detail(ctx, None, pd.DataFrame(), i, "momentum", S)
    assert [o.stage for o in out] == ["not_confirmed", "forming"]
    assert out[0].failed_rule == "vwap" and out[0].trigger_time == ctx.index[i - 1]
    assert out[1].trigger_time == ctx.index[i] and out[1].next_close == ctx.index[i] + 2 * BAR


# ---------------------------------------------------------------- worker: emission
def test_forming_trigger_alerts_without_opening_a_trade(monkeypatch):
    w, out = make(detail=only("forming", next_close=DF.index[299] + 2 * BAR), monkeypatch=monkeypatch)
    w.tick()
    assert w.counts["setup_forming"] == 1 and w.journal.trades().empty
    assert any("SETUP FORMING" in o and "No entry yet" in o for o in out)
    assert w.store.seen().iloc[0].outcome == "forming"


@pytest.mark.parametrize("stage, word", [("not_confirmed", "failed confirmation"), ("not_tradeable", "not tradeable")])
def test_a_dead_setup_says_which_kind_of_dead_it_was(monkeypatch, stage, word):
    w, out = make(detail=only(stage, detail="close is below VWAP 50,120.0"), monkeypatch=monkeypatch)
    w.tick()
    assert w.counts[stage] == 1 and word in "".join(out) and w.journal.trades().empty
    assert "INVALIDATED" not in "".join(out)


def test_each_tier_is_delivered_once_per_event(monkeypatch):
    w, out = make(detail=only("forming", next_close=DF.index[299] + 2 * BAR), monkeypatch=monkeypatch)
    for _ in range(4):
        w.tick()
    assert sum("SETUP FORMING" in o for o in out) == 1


def test_switching_a_tier_off_silences_it(monkeypatch):
    s = dataclasses.replace(S, notifications=dataclasses.replace(
        S.notifications, tiers=dataclasses.replace(S.notifications.tiers, setup_forming=False)))
    w, out = make(s=s, detail=only("forming", next_close=DF.index[299] + 2 * BAR), monkeypatch=monkeypatch)
    w.tick()
    assert out == [] and w.counts["setup_forming"] == 0


# ---------------------------------------------------------------- worker: quiet hours and pause
def _all_day_quiet(s):
    n = s.notifications
    return dataclasses.replace(s, notifications=dataclasses.replace(
        n, quiet_hours=dataclasses.replace(n.quiet_hours, enabled=True, start="00:00", end="23:59")))


def test_quiet_hours_drop_an_informational_alert_but_still_record_it(monkeypatch):
    w, out = make(s=_all_day_quiet(S), detail=only("not_confirmed", detail="chop"), monkeypatch=monkeypatch)
    w.tick()
    assert out == [] and w.outbox.pending() == 0                               # dropped, NOT queued for later
    row = w.store.messages(("not_confirmed",)).iloc[0]
    assert row.delivered == "suppressed:quiet"                                 # ...but the app and the digest still see it
    assert w.counts["suppressed_quiet"] == 1


def test_quiet_hours_never_silence_a_tradeable_setup(monkeypatch):
    w, out = make(s=_all_day_quiet(S), detail=lambda ctx, pats, lv, i, name, s: [
        SignalOutcome("confirmed", name, "LONG", wk_position(i, name), trigger_time=DF.index[i])], monkeypatch=monkeypatch)
    w.tick()
    assert w.counts["alerted"] == 1 and any(" | LONG" in o for o in out)


def test_paused_drops_delivery_but_keeps_evaluating_and_reminds_you(monkeypatch):
    w, out = make(detail=only("not_confirmed", detail="chop"), monkeypatch=monkeypatch)
    w.store.set("paused", "1")
    w.tick()
    assert out and all("ALERTS PAUSED" in o for o in out)                      # only the reminder got through
    assert w.counts["suppressed_paused"] == 1 and w.counts["paused_reminder"] == 1
    assert w.store.seen().iloc[0].outcome == "not_confirmed"                   # evaluation and journaling carried on
    w.feed = OneFeed(snap(301))
    w.tick()
    assert sum("ALERTS PAUSED" in o for o in out) == 1                         # not on every poll


def wk_position(i, name):
    e = float(DF.open.iloc[i + 1])
    return SimpleNamespace(side="LONG", time=DF.index[i], entry=e, sl=e - 300, tp1=e + 540, tp2=e + 900, rr=2.0,
                           score=4.0, strategy=name, reasons=["test"])
