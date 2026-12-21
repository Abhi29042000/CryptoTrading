"""SQLite paper-trading journal. Every generated signal is logged (taken or rejected by the risk engine); taken signals are
filled and closed by simulating later CLOSED candles with strategy/crypto_sim.py - the same rules the backtest uses.

NO real orders exist anywhere in this module: it only reads candles and writes a local database.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from data.delta_settings import DeltaSettings
from strategy import risk_crypto as rc
from strategy.crypto_sim import simulate_trade

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY,
    strategy TEXT NOT NULL, signal_time TEXT NOT NULL, side TEXT NOT NULL,
    status TEXT NOT NULL,                 -- pending | open | closed | rejected
    reject_code TEXT, reject_reason TEXT,
    entry REAL, sl REAL, tp1 REAL, tp2 REAL, contracts INTEGER, leverage REAL, notional REAL, margin REAL,
    liq_price REAL, risk_usd REAL, fees_est REAL, score REAL, reasons TEXT, plan_json TEXT, capital REAL,
    entry_time TEXT, entry_price REAL, exit_time TEXT, exit_reason TEXT,
    gross_pnl REAL, fees REAL, funding REAL, slippage REAL, net_pnl REAL, r_multiple REAL, bars_held INTEGER,
    remaining_contracts INTEGER, updated_at TEXT,
    UNIQUE (strategy, signal_time, side)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""
COLS = ["id", "strategy", "signal_time", "side", "status", "reject_code", "reject_reason", "entry", "sl", "tp1", "tp2", "contracts",
        "leverage", "notional", "margin", "liq_price", "risk_usd", "fees_est", "score", "reasons", "capital", "entry_time",
        "entry_price", "exit_time", "exit_reason", "gross_pnl", "fees", "funding", "slippage", "net_pnl", "r_multiple", "bars_held",
        "remaining_contracts", "updated_at"]


def _iso(ts) -> Optional[str]:
    return None if ts is None else pd.Timestamp(ts).tz_convert("UTC").isoformat()



class Journal:
    def __init__(self, path: str | Path, settings: DeltaSettings):
        self.path, self.s = Path(path), settings
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:") if str(path) == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        c = self._mem or sqlite3.connect(self.path)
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

    # ------------------------------------------------------------------ writing
    def log_signal(self, pos, plan: "rc.TradePlan | rc.Rejection", capital: float) -> Optional[int]:
        """Record a generated signal. Returns the row id, or None if this (strategy, bar, side) is already journaled."""
        taken = isinstance(plan, rc.TradePlan)
        reasons = json.dumps(list(pos.reasons))
        base = dict(strategy=pos.strategy, signal_time=_iso(pos.time), side=pos.side, capital=capital, reasons=reasons,
                    score=float(pos.score), updated_at=_iso(pd.Timestamp.now(tz="UTC")))
        if taken:
            row = dict(base, status="pending", entry=plan.entry, sl=plan.sl, tp1=plan.tp1, tp2=plan.tp2, contracts=plan.contracts,
                       leverage=plan.leverage, notional=plan.notional, margin=plan.margin, liq_price=plan.liquidation_price,
                       risk_usd=plan.risk_usd, fees_est=plan.fees_roundtrip_at_sl,
                       plan_json=json.dumps({**plan.asdict(), "time": _iso(plan.time)}))
        else:
            row = dict(base, status="rejected", reject_code=plan.code, reject_reason=plan.reason, entry=float(pos.entry),
                       sl=float(pos.sl), tp1=float(pos.tp1), tp2=float(pos.tp2))
        cols = ", ".join(row)
        with self._conn() as c:
            cur = c.execute(f"INSERT OR IGNORE INTO trades ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
            if cur.rowcount == 0:
                return None
            return int(cur.lastrowid)

    @staticmethod
    def _plan_from_json(txt: str) -> rc.TradePlan:
        d = json.loads(txt)
        d["time"] = pd.Timestamp(d["time"])
        d["reasons"] = tuple(d.get("reasons", ()))
        return rc.TradePlan(**d)

    def update_fills(self, candles: pd.DataFrame) -> int:
        """Re-simulate every pending/open paper trade on the CLOSED candles after its signal bar. Idempotent: the simulation
        is deterministic, so running it again with more candles only extends the result. Returns rows changed."""
        changed = 0
        with self._conn() as c:
            rows = c.execute("SELECT id, plan_json, signal_time, status FROM trades WHERE status IN ('pending','open')").fetchall()
            for r in rows:
                plan = self._plan_from_json(r["plan_json"])
                after = candles[candles.index > pd.Timestamp(r["signal_time"])]
                t = simulate_trade(plan, after, self.s, final=False)
                if t.status == "pending":
                    continue
                vals = dict(status=t.status, entry_time=_iso(t.entry_time), entry_price=t.entry_price, exit_time=_iso(t.exit_time),
                            exit_reason=t.exit_reason, gross_pnl=t.gross_pnl, fees=t.fees, funding=t.funding, slippage=t.slippage,
                            net_pnl=t.net_pnl, r_multiple=t.r_multiple, bars_held=t.bars_held,
                            remaining_contracts=t.remaining_contracts, updated_at=_iso(pd.Timestamp.now(tz="UTC")))
                c.execute(f"UPDATE trades SET {', '.join(k + '=?' for k in vals)} WHERE id=?", [*vals.values(), r["id"]])
                changed += 1
        return changed

    # ------------------------------------------------------------------ reading
    def trades(self, status: str | None = None) -> pd.DataFrame:
        with self._conn() as c:
            q = f"SELECT {', '.join(COLS)} FROM trades" + (" WHERE status=?" if status else "") + " ORDER BY signal_time, id"
            df = pd.DataFrame([dict(r) for r in c.execute(q, [status] if status else [])], columns=COLS)
        for col in ("signal_time", "entry_time", "exit_time"):
            df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def gate_state(self, now, bar: pd.Timedelta = pd.Timedelta(0)) -> tuple[list, list[rc.ClosedTrade], int]:
        """Risk-gate inputs as of `now`: (entry timestamps, closed trades, open-position count). Only what had happened by
        `now` counts, so catching up on old bars reproduces what the gate would have said at the time.
        `bar` = candle length: a trade whose exit happened inside the bar opening at exit_time is only KNOWN at exit_time + bar."""
        now = pd.Timestamp(now)
        df = self.trades()
        df = df[df.status != "rejected"]
        entries, closed, open_n = [], [], 0
        for r in df.itertuples():
            if r.signal_time > now:
                continue
            entries.append(r.entry_time if pd.notna(r.entry_time) and r.entry_time <= now else r.signal_time)
            if r.status == "closed" and pd.notna(r.exit_time) and r.exit_time + bar <= now:
                closed.append(rc.ClosedTrade(r.entry_time, r.exit_time, float(r.net_pnl)))
            else:
                open_n += 1
        return entries, closed, open_n

    def realised_pnl(self) -> float:
        with self._conn() as c:
            return float(c.execute("SELECT COALESCE(SUM(net_pnl), 0) FROM trades WHERE status='closed'").fetchone()[0])

    def get_meta(self, key: str) -> Optional[str]:
        with self._conn() as c:
            r = c.execute("SELECT value FROM meta WHERE key=?", [key]).fetchone()
        return r[0] if r else None

    def set_meta(self, key: str, value: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [key, value])

    def last_signal_time(self) -> Optional[pd.Timestamp]:
        with self._conn() as c:
            v = c.execute("SELECT MAX(signal_time) FROM trades").fetchone()[0]
        return pd.Timestamp(v) if v else None

    def export_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.trades().to_csv(path, index=False)
        return path
