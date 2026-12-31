"""The daily digest and the /today summary - both read the SAME numbers from SQLite, so they can never disagree.

Read-only: nothing here writes anything except the caller's own bookkeeping, and nothing here can reach an order path.
"""
from __future__ import annotations

from collections import Counter
from zoneinfo import ZoneInfo

import pandas as pd

from alerts.format import fmt_time
from alerts.outbox import _hhmm
from alerts.store import AlertStore
from data.delta_settings import DeltaSettings
from paper.journal import Journal


def local_day(now, tz: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end) of the local calendar day containing `now`, as UTC timestamps."""
    local = pd.Timestamp(now).tz_convert(ZoneInfo(tz))
    start = local.normalize()
    return start.tz_convert("UTC"), (start + pd.Timedelta(days=1)).tz_convert("UTC")


def day_summary(store: AlertStore, journal: Journal, s: DeltaSettings, now, tz: str) -> dict:
    """Everything the digest and /today report, as plain numbers."""
    start, end = local_day(now, tz)
    al = store.alerts_between(start, end)
    kinds = al.kind.replace({"alert": "confirmed"}) if len(al) else al.get("kind", pd.Series(dtype=str))
    out = {
        "start": start, "triggers": int((kinds == "setup_forming").sum()), "confirmed": int((kinds == "confirmed").sum()),
        "not_confirmed": Counter(al[kinds == "not_confirmed"].rule.replace("", "unspecified")) if len(al) else Counter(),
        "not_tradeable": Counter(al[kinds == "not_tradeable"].rule.replace("", "unspecified")) if len(al) else Counter(),
        "observed": int((kinds == "observed").sum()),
        "suppressed": int(al.delivered.fillna("").str.startswith("suppressed").sum()) if len(al) else 0,
    }
    tr = journal.trades()
    tr = tr[(tr.source == "worker") & ~tr.status.isin(["rejected", "cancelled"])] if len(tr) else tr
    opened = tr[(tr.entry_time >= start) & (tr.entry_time < end)] if len(tr) else tr
    closed = tr[(tr.status == "closed") & (tr.exit_time >= start) & (tr.exit_time < end)] if len(tr) else tr
    out.update(opened=len(opened), closed=len(closed), net_pnl=float(closed.net_pnl.sum()) if len(closed) else 0.0,
               wins=int((closed.net_pnl > 0).sum()) if len(closed) else 0, open_now=int(tr.status.isin(["pending", "open"]).sum()) if len(tr) else 0)
    dec = journal.decisions()
    todays = al[kinds == "confirmed"] if len(al) else al
    ids = [int(x) for x in todays.trade_id.dropna()] if len(todays) else []
    said = dec[dec.trade_id.isin(ids)]
    out.update(taken=int((said.decision == "take").sum()), skipped=int((said.decision == "skip").sum()),
               no_response=max(0, len(ids) - len(said)))
    gate_n = int(s.paper.min_closed_trades_for_stats_message)
    all_tr = journal.trades()
    out["gate"] = (int((all_tr.status == "closed").sum()) if len(all_tr) else 0, gate_n)
    return out


def _by_rule(c: Counter) -> str:
    return ", ".join(f"{rule} \u00d7{n}" for rule, n in c.most_common()) if c else "none"


def format_today(d: dict, tz: str) -> str:
    """/today: the same numbers as the digest, shorter."""
    return (f"Today ({fmt_time(d['start'], tz)} onwards)\n"
            f"Triggers {d['triggers']} | confirmed {d['confirmed']} | not confirmed {sum(d['not_confirmed'].values())} | "
            f"confirmed but not tradeable {sum(d['not_tradeable'].values())}\n"
            f"Paper trades opened {d['opened']}, closed {d['closed']} (net ${d['net_pnl']:+,.2f}), open now {d['open_now']}\n"
            f"Your answers: took {d['taken']}, skipped {d['skipped']}, no answer {d['no_response']}")


def format_digest(d: dict, tz: str, paused: bool = False, day_label: str = "") -> str:
    nc, nt = d["not_confirmed"], d["not_tradeable"]
    done, goal = d["gate"]
    lines = [f"DAILY DIGEST \u00b7 {day_label or fmt_time(d['start'], tz)}",
             f"Triggers: {d['triggers']}",
             f"Confirmed (tradeable): {d['confirmed']}",
             f"Not confirmed: {sum(nc.values())}  -  by failed rule: {_by_rule(nc)}",
             f"Confirmed but not tradeable: {sum(nt.values())}  -  {_by_rule(nt)}",
             f"Paper trades: opened {d['opened']}, closed {d['closed']} ({d['wins']} won), net P&L ${d['net_pnl']:+,.2f}, open now {d['open_now']}",
             f"Your answers on confirmed alerts: took {d['taken']}, skipped {d['skipped']}, no answer {d['no_response']}",
             f"Journal gate: {done}/{goal} closed paper trades" + ("  - reached; the app shows the statistics" if done >= goal else f"  - {goal - done} to go")]
    if d.get("observed"):
        lines.append(f"trend_follow (observe only, not journaled): {d['observed']} setup(s) it would have taken today.")
    if d["suppressed"]:
        lines.append(f"{d['suppressed']} alert(s) were not delivered (quiet hours or paused); they are in the app's history.")
    if paused:
        lines.append("ALERTS ARE PAUSED right now. Send /resume to receive setups again.")
    return "\n".join(lines)


def due(now, tz: str, digest_time: str, last_sent_date: str | None) -> str | None:
    """The local date to send a digest for, or None. Sends once per local day, at or after the configured time."""
    local = pd.Timestamp(now).tz_convert(ZoneInfo(tz))
    if local.time() < _hhmm(digest_time):
        return None
    today = local.date().isoformat()
    return None if last_sent_date == today else today
