"""Daily digest and /today: same numbers, grouped by failed rule, once per local day, honest about pauses."""
import dataclasses

import pandas as pd

from alert_fakes import S, journal_with_trade
from alerts import digest
from alerts.store import AlertStore

TZ = "Asia/Kolkata"
NOW = pd.Timestamp("2026-12-25 15:30", tz="UTC")                      # 21:00 IST


def seeded():
    j, tid = journal_with_trade()
    st = AlertStore(":memory:")
    at = pd.Timestamp("2026-12-25 05:00", tz="UTC")                   # 10:30 IST, inside today's local day
    for kind, rule, delivered, trade in [("setup_forming", "", "queued", None), ("setup_forming", "", "queued", None),
                                         ("setup_forming", "", "suppressed:quiet", None),
                                         ("not_confirmed", "vwap", "queued", None), ("not_confirmed", "vwap", "queued", None),
                                         ("not_confirmed", "extended", "queued", None), ("not_tradeable", "chop", "queued", None),
                                         ("confirmed", "", "queued", tid_of(tid))]:
        st.log_message(kind, f"{kind} text", "BTCUSD", "15m", "momentum", "LONG", trade_id=trade, delivered=delivered, at=at, rule=rule)
    return j, st, tid


def tid_of(t):
    return t


def test_the_day_is_the_local_day_not_the_utc_day():
    start, end = digest.local_day(pd.Timestamp("2026-12-25 20:00", tz="UTC"), TZ)        # 01:30 IST on the 26th
    assert (start, end) == (pd.Timestamp("2026-12-25 18:30", tz="UTC"), pd.Timestamp("2026-12-26 18:30", tz="UTC"))


def test_summary_counts_every_tier_and_groups_failures_by_rule():
    j, st, _ = seeded()
    d = digest.day_summary(st, j, S, NOW, TZ)
    assert d["triggers"] == 3 and d["confirmed"] == 1
    assert dict(d["not_confirmed"]) == {"vwap": 2, "extended": 1} and dict(d["not_tradeable"]) == {"chop": 1}
    assert d["suppressed"] == 1                                       # the quiet-hours one is counted, not lost


def test_taken_vs_skipped_vs_no_answer():
    j, st, tid = seeded()
    assert digest.day_summary(st, j, S, NOW, TZ)["no_response"] == 1
    j.record_decision(tid, "take")
    d = digest.day_summary(st, j, S, NOW, TZ)
    assert (d["taken"], d["skipped"], d["no_response"]) == (1, 0, 0)
    j.record_decision(tid, "skip")
    d = digest.day_summary(st, j, S, NOW, TZ)
    assert (d["taken"], d["skipped"], d["no_response"]) == (0, 1, 0)


def test_digest_text_has_every_section_and_the_gate_progress():
    j, st, _ = seeded()
    text = digest.format_digest(digest.day_summary(st, j, S, NOW, TZ), TZ)
    for must in ["DAILY DIGEST", "Triggers: 3", "Confirmed (tradeable): 1", "Not confirmed: 3", "vwap \u00d72", "extended \u00d71",
                 "Confirmed but not tradeable: 1", "chop \u00d71", "Paper trades:", "took 0, skipped 0, no answer 1",
                 f"Journal gate: 0/{S.paper.min_closed_trades_for_stats_message} closed paper trades", "were not delivered"]:
        assert must in text, must
    assert "PAUSED" not in text and "PAUSED" in digest.format_digest(digest.day_summary(st, j, S, NOW, TZ), TZ, paused=True)


def test_an_empty_day_is_reported_plainly_not_as_an_error():
    j, _ = journal_with_trade()
    text = digest.format_digest(digest.day_summary(AlertStore(":memory:"), j, S, NOW, TZ), TZ)
    assert "Triggers: 0" in text and "Not confirmed: 0  -  by failed rule: none" in text


def test_today_command_uses_the_same_numbers():
    j, st, _ = seeded()
    d = digest.day_summary(st, j, S, NOW, TZ)
    today = digest.format_today(d, TZ)
    assert "Triggers 3 | confirmed 1 | not confirmed 3" in today


def test_due_sends_once_per_local_day_at_or_after_the_time():
    before, after = pd.Timestamp("2026-12-25 15:29", tz="UTC"), pd.Timestamp("2026-12-25 15:31", tz="UTC")   # 20:59 / 21:01 IST
    assert digest.due(before, TZ, "21:00", None) is None
    assert digest.due(after, TZ, "21:00", None) == "2026-12-25"
    assert digest.due(after, TZ, "21:00", "2026-12-25") is None                          # already sent today
    assert digest.due(after + pd.Timedelta(days=1), TZ, "21:00", "2026-12-25") == "2026-12-26"


def test_the_gate_counts_closed_trades_only():
    j, _ = journal_with_trade()                                       # one PENDING trade
    st = AlertStore(":memory:")
    assert digest.day_summary(st, j, S, NOW, TZ)["gate"] == (0, S.paper.min_closed_trades_for_stats_message)
