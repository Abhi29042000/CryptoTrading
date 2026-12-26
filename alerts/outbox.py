"""Delivery queue for worker alerts.

Why: delivery used to happen inline and a failing channel was only logged, so a Telegram outage silently lost the
alert. Here every alert is written to SQLite first and drained afterwards, with exponential backoff per attempt and
retry of ONLY the channels that failed (so a retry never re-prints to the terminal or beeps twice).

Two policies decide whether an alert is delivered at all. Both DROP rather than queue, because a queue that is
released later dumps a pile of dead setups on you at breakfast:
  * quiet hours - a local-time window (wrapping past midnight is normal);
  * paused      - delivery switched off by the user.
Neither can touch `ALWAYS_DELIVER`: the tradeable tier and every health alert go out regardless, so silence always
means "nothing happened", never "something was hidden from you".
"""
from __future__ import annotations

import json
import logging
from datetime import time as dtime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from alerts.store import AlertStore
from data.delta_settings import Notifications, OutboxCfg

log = logging.getLogger(__name__)

# Never suppressed, whatever the hour and whoever paused what: the only tradeable tier, worker health, and the daily
# digest (you chose its time yourself; while paused it says so).
ALWAYS_DELIVER = frozenset({"alert", "confirmed", "api_failure", "stale", "recovered", "paused", "digest", "started"})


def _hhmm(v: str) -> dtime:
    hh, mm = str(v).split(":")
    return dtime(int(hh), int(mm))


def in_quiet_hours(now_utc, n: Notifications) -> bool:
    """Is `now_utc` inside the quiet window, read in the display timezone? Handles a window that wraps past midnight
    (23:00-07:00 means late evening OR early morning, not the empty set)."""
    q = n.quiet_hours
    if not q.enabled:
        return False
    local = pd.Timestamp(now_utc).tz_convert(ZoneInfo(n.timezone)).time()
    start, end = _hhmm(q.start), _hhmm(q.end)
    if start == end:
        return False                                            # a zero-length window silences nothing
    return (local >= start or local < end) if start > end else (start <= local < end)


def suppression(kind: str, now_utc, n: Notifications, paused: bool = False) -> str:
    """"" if the alert must be delivered, else why it is dropped ("paused" | "quiet")."""
    if kind in ALWAYS_DELIVER:
        return ""
    if paused:
        return "paused"
    return "quiet" if in_quiet_hours(now_utc, n) else ""


def tier_enabled(kind: str, n: Notifications) -> bool:
    """Config switches for the informational tiers. 'confirmed' is deliberately not switchable."""
    if kind in ("setup_forming", "forming"):                    # accept the engine's stage name as well as the alert kind
        return bool(n.tiers.setup_forming)
    if kind in ("not_confirmed", "not_tradeable"):
        return bool(n.tiers.not_confirmed)
    return True


class Outbox:
    def __init__(self, store: AlertStore, cfg: OutboxCfg):
        self.store, self.cfg = store, cfg

    # ------------------------------------------------------------------ queue
    def queue(self, kind: str, dedupe_key: str, text: str, now, image: Optional[bytes] = None,
              buttons: Optional[list] = None) -> Optional[int]:
        """Add one alert. Returns its id, or None if this exact event was already queued (dedupe_key is UNIQUE,
        so a restart mid-delivery can never produce a second copy). `image` / `buttons` ride along for Telegram."""
        ts = pd.Timestamp(now).isoformat()
        with self.store.connect() as c:
            cur = c.execute("INSERT OR IGNORE INTO outbox (created_at, kind, dedupe_key, text, state, attempts, next_attempt_at, updated_at, image, buttons) "
                            "VALUES (?,?,?,?, 'queued', 0, ?, ?, ?, ?)",
                            [ts, kind, dedupe_key, text, ts, ts, image, json.dumps(buttons) if buttons else None])
            return int(cur.lastrowid) if cur.rowcount == 1 else None

    def due(self, now, limit: int = 20) -> list[dict]:
        with self.store.connect() as c:
            rows = c.execute("SELECT * FROM outbox WHERE state='queued' AND next_attempt_at <= ? ORDER BY id LIMIT ?",
                             [pd.Timestamp(now).isoformat(), limit]).fetchall()
        return [dict(r) for r in rows]

    def pending(self) -> int:
        with self.store.connect() as c:
            return int(c.execute("SELECT COUNT(*) FROM outbox WHERE state='queued'").fetchone()[0])

    # ------------------------------------------------------------------ outcomes
    def _update(self, row_id: int, now, **cols) -> None:
        cols["updated_at"] = pd.Timestamp(now).isoformat()
        sets = ", ".join(f"{k}=?" for k in cols)
        with self.store.connect() as c:
            c.execute(f"UPDATE outbox SET {sets} WHERE id=?", [*cols.values(), row_id])

    def mark_sent(self, row_id: int, delivered: set[str], now) -> None:
        self._update(row_id, now, state="sent", delivered=",".join(sorted(delivered)), image=None)

    def mark_failed(self, row_id: int, attempts: int, error: str, delivered: set[str], now) -> bool:
        """Schedule the next attempt, or give up at max_attempts. Returns True while it is still being retried."""
        attempts += 1
        cfg = self.cfg
        if attempts >= cfg.max_attempts:
            self._update(row_id, now, state="failed", attempts=attempts, last_error=error[:200],
                         delivered=",".join(sorted(delivered)), image=None)
            log.warning("alert %d given up after %d attempts", row_id, attempts)
            return False
        delay = min(float(cfg.max_delay_seconds), float(cfg.base_delay_seconds) * 2 ** (attempts - 1))
        self._update(row_id, now, attempts=attempts, last_error=error[:200], delivered=",".join(sorted(delivered)),
                     next_attempt_at=(pd.Timestamp(now) + pd.Timedelta(seconds=delay)).isoformat())
        return True

    # ------------------------------------------------------------------ delivery
    def drain(self, notifier, now, limit: int = 20) -> dict:
        """Deliver everything due. Never raises and never sleeps: a retry waits for a later tick, so one dead channel
        cannot stall the poll loop."""
        counts = {"sent": 0, "retry": 0, "failed": 0}
        for row in self.due(now, limit):
            extra = {"image": row.get("image"), "buttons": json.loads(row["buttons"]) if row.get("buttons") else None}
            enabled = notifier.enabled_channels(row["kind"], row["text"], extra)
            done = {x for x in (row.get("delivered") or "").split(",") if x}
            todo = enabled - done
            if not todo:                                        # nothing left to try (e.g. every channel switched off)
                self.mark_sent(row["id"], done, now)
                counts["sent"] += 1
                continue
            res = notifier.send(row["kind"], row["text"], only=todo, extra=extra)
            done |= {ch for ch, ok in res.items() if ok}
            if enabled <= done:
                self.mark_sent(row["id"], done, now)
                counts["sent"] += 1
            else:
                missing = ",".join(sorted(enabled - done))
                counts["retry" if self.mark_failed(row["id"], int(row["attempts"]), f"channels failed: {missing}", done, now) else "failed"] += 1
        return counts
