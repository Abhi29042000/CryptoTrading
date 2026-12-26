"""SQLite state for the alert worker: de-duplication survives restarts; sent messages feed the Streamlit banner."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals_seen (
    symbol TEXT NOT NULL, timeframe TEXT NOT NULL, strategy TEXT NOT NULL, candle_time TEXT NOT NULL,   -- candle OPEN time (UTC iso)
    outcome TEXT NOT NULL, reason TEXT, created_at TEXT,
    PRIMARY KEY (symbol, timeframe, strategy, candle_time)
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL,      -- alert | invalidated | heartbeat | api_failure | stale | recovered
    symbol TEXT, timeframe TEXT, strategy TEXT, side TEXT, candle_time TEXT, trade_id INTEGER, text TEXT NOT NULL, delivered TEXT,
    rule TEXT                                                  -- failed confirmation rule / filter name (digest groups by it)
);
CREATE TABLE IF NOT EXISTS worker_kv (key TEXT PRIMARY KEY, value TEXT);
-- delivery queue: an alert survives a Telegram outage instead of being lost in a swallowed exception (see alerts/outbox.py)
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL,
    dedupe_key TEXT NOT NULL UNIQUE,                        -- kind|strategy|side|trigger candle: one delivery per event, ever
    text TEXT NOT NULL, state TEXT NOT NULL,                -- queued | sent | failed
    attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at TEXT NOT NULL, last_error TEXT,
    delivered TEXT, updated_at TEXT,
    image BLOB, buttons TEXT                                -- optional chart PNG and inline-keyboard JSON (Telegram only)
);
"""


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat()


class AlertStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._mem = sqlite3.connect(":memory:") if str(path) == ":memory:" else None
        if self._mem is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            for table, col, decl in (("alerts", "rule", "TEXT"), ("outbox", "image", "BLOB"), ("outbox", "buttons", "TEXT")):
                if col not in [r[1] for r in c.execute(f"PRAGMA table_info({table})").fetchall()]:     # databases from Phase 1
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        c = self._mem or sqlite3.connect(self.path, timeout=15)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            if self._mem is None:
                c.close()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """The same connection/transaction helper, for sibling stores in this file (alerts/outbox.py)."""
        with self._conn() as c:
            yield c

    # -------------------------------------------------------------- de-duplication
    def reserve(self, symbol: str, timeframe: str, strategy: str, candle_time) -> bool:
        """Claim (symbol, timeframe, strategy, candle) for processing. False = already handled (e.g. before a restart).
        Reserved BEFORE anything is sent, so a crash mid-way can lose an alert but never repeat one."""
        with self._conn() as c:
            cur = c.execute("INSERT OR IGNORE INTO signals_seen VALUES (?,?,?,?,?,?,?)",
                            [symbol, timeframe, strategy, pd.Timestamp(candle_time).isoformat(), "pending", None, _now()])
            return cur.rowcount == 1

    def set_outcome(self, symbol: str, timeframe: str, strategy: str, candle_time, outcome: str, reason: str = "") -> None:
        with self._conn() as c:
            c.execute("UPDATE signals_seen SET outcome=?, reason=? WHERE symbol=? AND timeframe=? AND strategy=? AND candle_time=?",
                      [outcome, reason, symbol, timeframe, strategy, pd.Timestamp(candle_time).isoformat()])

    def seen(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.DataFrame([dict(r) for r in c.execute("SELECT * FROM signals_seen ORDER BY candle_time")])

    # -------------------------------------------------------------- messages
    def log_message(self, kind: str, text: str, symbol: str = "", timeframe: str = "", strategy: str = "", side: str = "",
                    candle_time=None, trade_id: Optional[int] = None, delivered: str = "", at=None, rule: str = "") -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO alerts (created_at, kind, symbol, timeframe, strategy, side, candle_time, trade_id, text, delivered, rule) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            [pd.Timestamp(at).isoformat() if at is not None else _now(), kind, symbol, timeframe, strategy, side,
                             None if candle_time is None else pd.Timestamp(candle_time).isoformat(), trade_id, text, delivered, rule or ""])
            return int(cur.lastrowid)

    def messages(self, kinds: tuple[str, ...] | None = None, limit: int = 50) -> pd.DataFrame:
        q, args = "SELECT * FROM alerts", []
        if kinds:
            q += f" WHERE kind IN ({','.join('?' * len(kinds))})"
            args = list(kinds)
        with self._conn() as c:
            df = pd.DataFrame([dict(r) for r in c.execute(q + " ORDER BY id DESC LIMIT ?", [*args, limit])])
        return df

    def last_alert_id(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COALESCE(MAX(id), 0) FROM alerts").fetchone()[0])

    def count_alerts_after(self, alert_id: int, delivered: str) -> int:
        """How many alerts were logged after `alert_id` with this `delivered` value. Row ids only ever grow, so this does not
        depend on any clock (the worker's feed clock and the wall clock differ in replay and can differ by a poll in live use)."""
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM alerts WHERE id > ? AND delivered = ?", [int(alert_id), delivered]).fetchone()[0])

    def alerts_between(self, start, end) -> pd.DataFrame:
        """Every logged alert with created_at in [start, end), INCLUDING the ones that quiet hours or a pause kept from being
        delivered (their `delivered` says 'suppressed:...'). This is what the digest and /today are built from."""
        cols = ["id", "created_at", "kind", "strategy", "side", "trade_id", "delivered", "rule"]
        with self._conn() as c:
            rows = c.execute(f"SELECT {', '.join(cols)} FROM alerts WHERE created_at >= ? AND created_at < ? ORDER BY id",
                             [pd.Timestamp(start).isoformat(), pd.Timestamp(end).isoformat()]).fetchall()
        return pd.DataFrame([dict(r) for r in rows], columns=cols)

    # -------------------------------------------------------------- key/value (heartbeat, failure counters)
    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._conn() as c:
            r = c.execute("SELECT value FROM worker_kv WHERE key=?", [key]).fetchone()
        return r[0] if r else default

    def set(self, key: str, value: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO worker_kv VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [key, value])
