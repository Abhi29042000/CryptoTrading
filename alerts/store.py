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
    symbol TEXT, timeframe TEXT, strategy TEXT, side TEXT, candle_time TEXT, trade_id INTEGER, text TEXT NOT NULL, delivered TEXT
);
CREATE TABLE IF NOT EXISTS worker_kv (key TEXT PRIMARY KEY, value TEXT);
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
                    candle_time=None, trade_id: Optional[int] = None, delivered: str = "", at=None) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO alerts (created_at, kind, symbol, timeframe, strategy, side, candle_time, trade_id, text, delivered) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)",
                            [pd.Timestamp(at).isoformat() if at is not None else _now(), kind, symbol, timeframe, strategy, side,
                             None if candle_time is None else pd.Timestamp(candle_time).isoformat(), trade_id, text, delivered])
            return int(cur.lastrowid)

    def messages(self, kinds: tuple[str, ...] | None = None, limit: int = 50) -> pd.DataFrame:
        q, args = "SELECT * FROM alerts", []
        if kinds:
            q += f" WHERE kind IN ({','.join('?' * len(kinds))})"
            args = list(kinds)
        with self._conn() as c:
            df = pd.DataFrame([dict(r) for r in c.execute(q + " ORDER BY id DESC LIMIT ?", [*args, limit])])
        return df

    # -------------------------------------------------------------- key/value (heartbeat, failure counters)
    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._conn() as c:
            r = c.execute("SELECT value FROM worker_kv WHERE key=?", [key]).fetchone()
        return r[0] if r else default

    def set(self, key: str, value: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO worker_kv VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [key, value])
