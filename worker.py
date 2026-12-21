"""Signal-alert worker (PAPER TRADING ONLY - it never places an order; it tells you when a setup is valid and tracks it as a
simulated trade in the paper journal).

    python worker.py --market delta --symbol BTCUSD --tf 15m --strategy trend_pullback
    python worker.py --market demo --replay --tf 15m --strategy all        # offline: synthetic candles fed one at a time

Every poll (30-60 s): fetch candles -> drop the forming candle -> evaluate strategies ONLY on the newest CLOSED candle (once per
candle, de-duplicated in SQLite across restarts) -> validate against the live price -> apply the risk rules -> alert + open a
paper trade. Pending setups are re-checked each poll and an "invalidated" message is sent if they die before entry.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from alerts.channels import Notifier
from alerts.format import format_alert, format_heartbeat, format_invalidated, format_problem
from alerts.store import AlertStore
from alerts.validate import validate_setup
from analysis.indicators import atr as atr_series
from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from data import synthetic
from data.delta_settings import DeltaSettings, load_settings
from data.feeds import DeltaFeed, Feed, ReplayFeed, Snapshot, StaticFeed, closed_only
from paper.journal import Journal, db_path_for
from strategy import risk_crypto as rc
from strategy.crypto_engine import CRYPTO_STRATEGIES, build_crypto_context, crypto_signal_ex

log = logging.getLogger("worker")


class Worker:
    def __init__(self, feed: Feed, journal: Journal, store: AlertStore, notifier: Notifier, s: DeltaSettings, symbol: str,
                 timeframe: str, strategies: tuple[str, ...], capital: float, leverage: float):
        rc.validate_leverage(leverage, s)                                   # refuse to even start above the hard cap
        for name in strategies:
            if name not in CRYPTO_STRATEGIES:
                raise ValueError(f"unknown strategy {name!r}; choose from {sorted(CRYPTO_STRATEGIES)}")
        self.feed, self.journal, self.store, self.notifier, self.s = feed, journal, store, notifier, s
        self.symbol, self.tf, self.strategies = symbol, timeframe, strategies
        self.capital, self.leverage = capital, leverage
        self.bar = pd.Timedelta(seconds=s.resolution_seconds(timeframe))
        self.failures, self.stale, self.counts = 0, False, Counter()

    # ------------------------------------------------------------------ one poll
    def tick(self) -> dict:
        try:
            snap = self.feed.poll()
        except Exception as exc:  # noqa: BLE001 - network/API trouble must never kill the worker
            return self._api_failure(exc)
        self._api_ok()
        df = closed_only(snap.df, self.bar, snap.now)                       # never trust the feed: no forming candle past this line
        if df.empty:
            return {"status": "no_data"}
        self._check_stale(df, snap)
        self._maintain_pending(df, snap)
        last = df.index[-1]
        out: dict = {"status": "ok", "candle": last, "alerts": 0}
        key = f"last_candle:{self.symbol}:{self.tf}"
        if self.store.get(key) != last.isoformat():                         # first poll after a candle closed
            out["alerts"] = self._process_new_candle(df, snap)
            self.store.set(key, last.isoformat())
        self._heartbeat(df, snap)
        return out

    # ------------------------------------------------------------------ new closed candle -> alerts
    def _process_new_candle(self, df: pd.DataFrame, snap: Snapshot) -> int:
        i = len(df) - 1
        last, now = df.index[i], snap.now
        ctx, pats = build_crypto_context(df, self.s), detect_patterns(df)
        levels = support_resistance(df)
        atr = float(ctx.atr.iloc[i])
        sent = 0
        for name in self.strategies:
            if not self.store.reserve(self.symbol, self.tf, name, last):    # already handled (e.g. before a restart)
                self.counts["duplicate"] += 1
                continue
            outcome = lambda o, why="": self.store.set_outcome(self.symbol, self.tf, name, last, o, why)
            entries, closed, open_n = self.journal.gate_state(now, self.bar)
            equity = self.capital + sum(c.pnl_usd for c in closed)
            day_start = self.capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
            gate = rc.gate_check(now, day_start, entries, closed, open_n, self.s)
            if not gate:                                                    # one position at a time, daily loss, max trades, cooldown
                log.info("%s: no signal evaluated (%s)", name, gate.reason)
                outcome("blocked", gate.reason)
                self.counts["blocked"] += 1
                continue
            pos, why = crypto_signal_ex(ctx, pats, levels, i, name, self.s)
            if pos is None:
                outcome("no_signal", why or "")
                continue
            reason = validate_setup(pos.side, pos.entry, pos.sl, pos.tp1, atr, snap.price, self.s.worker.max_chase_atr)
            if reason is None and pos.rr + 1e-9 < self.s.strategy.min_rr:
                reason = f"RR {pos.rr} is below the minimum {self.s.strategy.min_rr}"
            if reason:
                log.info("SKIPPED %s %s %s: %s", self.symbol, pos.side, name, reason)
                outcome("skipped", reason)
                self.counts["skipped"] += 1
                continue
            plan = rc.evaluate(pos, equity, self.leverage, now, entries, closed, open_n, self.s, day_start_capital=day_start)
            if not plan:
                log.info("REJECTED %s %s %s: %s", self.symbol, pos.side, name, plan.reason)
                self.journal.log_signal(pos, plan, equity, self.symbol, self.tf, "worker")
                outcome("rejected", plan.reason)
                self.counts["rejected"] += 1
                continue
            trade_id = self.journal.log_signal(pos, plan, equity, self.symbol, self.tf, "worker")     # opens the paper trade
            text = format_alert(plan, atr, self.symbol, self.tf, last + self.bar, self.s.usd_inr, self.s.risk.risk_per_trade_pct,
                                self.s.worker.max_chase_atr)
            delivered = self.notifier.send("alert", text)
            self.store.log_message("alert", text, self.symbol, self.tf, name, plan.side, last, trade_id,
                                   ",".join(k for k, v in delivered.items() if v))
            outcome("alerted")
            self.counts["alerted"] += 1
            sent += 1
        return sent

    # ------------------------------------------------------------------ pending setups: fills / invalidation
    def _maintain_pending(self, df: pd.DataFrame, snap: Snapshot) -> None:
        self.journal.update_fills(df)                                       # fills / stops / targets on CLOSED candles only
        for tid, why in self.journal.newly_cancelled:
            self._invalidated(tid, why)
        pending = self.journal.trades("pending")
        if pending.empty:
            return
        atr = float(atr_series(df, 14).iloc[-1])
        for r in pending[pending.source == "worker"].itertuples():          # live price check while the limit order is still unfilled
            why = validate_setup(r.side, r.entry, r.sl, r.tp1, atr, snap.price, self.s.worker.max_chase_atr)
            if why and self.journal.cancel(int(r.id), why):
                self._invalidated(int(r.id), why)

    def _invalidated(self, trade_id: int, reason: str) -> None:
        row = self.journal.get_trade(trade_id)
        if not row or row["source"] != "worker":
            return
        text = format_invalidated(row, reason, self.symbol, self.tf)
        delivered = self.notifier.send("invalidated", text)
        self.store.log_message("invalidated", text, self.symbol, self.tf, row["strategy"], row["side"], row["signal_time"], trade_id,
                               ",".join(k for k, v in delivered.items() if v))
        self.counts["invalidated"] += 1

    # ------------------------------------------------------------------ health
    def _heartbeat(self, df: pd.DataFrame, snap: Snapshot) -> None:
        hours = self.s.worker.heartbeat_hours
        key = f"last_heartbeat:{self.symbol}:{self.tf}"
        last_hb = self.store.get(key)
        if last_hb is None:
            self.store.set(key, snap.now.isoformat())
            return
        if snap.now - pd.Timestamp(last_hb) < pd.Timedelta(hours=hours):
            return
        self.store.set(key, snap.now.isoformat())
        seen = self.store.seen()
        if len(seen) and ((seen.outcome == "alerted") & (pd.to_datetime(seen.candle_time, utc=True) > pd.Timestamp(last_hb))).any():
            return                                                          # there were setups: not a "no setup" period
        entries, _, open_n = self.journal.gate_state(snap.now, self.bar)
        today = sum(1 for e in entries if pd.Timestamp(e).normalize() == snap.now.normalize())
        text = format_heartbeat(self.symbol, self.tf, snap.price, df.index[-1], today, self.s.risk.max_trades_per_day, open_n, hours)
        self.notifier.send("heartbeat", text)
        self.store.log_message("heartbeat", text, self.symbol, self.tf)
        self.counts["heartbeat"] += 1

    def _api_failure(self, exc: Exception) -> dict:
        self.failures += 1
        log.warning("poll failed (%d in a row): %s", self.failures, type(exc).__name__)
        if self.failures == self.s.worker.api_failures_before_alert:
            text = format_problem("api_failure", self.symbol, self.tf,
                                  f"{self.failures} consecutive failures ({type(exc).__name__}). No new signals until data returns.")
            self.notifier.send("api_failure", text)
            self.store.log_message("api_failure", text, self.symbol, self.tf)
            self.counts["api_failure"] += 1
        return {"status": "api_failure", "failures": self.failures}

    def _api_ok(self) -> None:
        if self.failures >= self.s.worker.api_failures_before_alert:
            text = format_problem("recovered", self.symbol, self.tf, f"data is flowing again after {self.failures} failed polls")
            self.notifier.send("recovered", text)
            self.store.log_message("recovered", text, self.symbol, self.tf)
        self.failures = 0

    def _check_stale(self, df: pd.DataFrame, snap: Snapshot) -> None:
        if not self.feed.check_stale:
            return
        age = snap.now - df.index[-1]
        if age > 2 * self.bar:                                              # normal age of the last closed candle is 1-2 bars
            if not self.stale:
                text = format_problem("stale", self.symbol, self.tf,
                                      f"last closed candle opened {df.index[-1]:%Y-%m-%d %H:%M} UTC ({age / self.bar:.1f} bars ago). Signals are unreliable.")
                self.notifier.send("stale", text)
                self.store.log_message("stale", text, self.symbol, self.tf)
                self.counts["stale"] += 1
            self.stale = True
        else:
            self.stale = False

    # ------------------------------------------------------------------ loop
    def run(self, poll_seconds: float, sleep: Callable[[float], None] = time.sleep, max_ticks: Optional[int] = None) -> None:
        n = 0
        log.info("worker started: %s %s strategies=%s leverage<=%gx poll=%gs (paper trading only)", self.symbol, self.tf,
                 ",".join(self.strategies), self.leverage, poll_seconds)
        try:
            while not self.feed.exhausted and (max_ticks is None or n < max_ticks):
                self.tick()
                n += 1
                if self.feed.exhausted or (max_ticks is not None and n >= max_ticks):
                    break
                sleep(poll_seconds)
        except KeyboardInterrupt:
            log.info("stopped by user")
        log.info("worker finished after %d polls: %s", n, dict(self.counts))


# ---------------------------------------------------------------------------------------------- CLI
def build_demo_frame(s: DeltaSettings, timeframe: str) -> pd.DataFrame:
    freq = timeframe.replace("m", "min") if timeframe.endswith("m") else timeframe
    return synthetic.make_btc(s.session.default_history_bars, freq=freq)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TradeDesk signal-alert worker (paper trading only; never places orders)")
    p.add_argument("--market", choices=["delta", "demo"], default="delta")
    p.add_argument("--symbol", default="BTCUSD")
    p.add_argument("--tf", default=None, help="15m | 1h | 4h (default from config)")
    p.add_argument("--strategy", default="all", help="a strategy name, or 'all' (config order; the first to fire takes the single position slot)")
    p.add_argument("--poll", type=float, default=None, help="seconds between polls (30-60; default from config)")
    p.add_argument("--capital", type=float, default=None)
    p.add_argument("--leverage", type=float, default=None, help="cannot exceed risk.max_leverage")
    p.add_argument("--env", choices=["production", "testnet"], default=None)
    p.add_argument("--replay", action="store_true", help="demo only: feed synthetic candles one at a time, sped up")
    p.add_argument("--replay-bars", type=int, default=200, help="how many of the latest synthetic candles to replay")
    p.add_argument("--speed", type=int, default=None, help="demo replay: candles fed per poll")
    p.add_argument("--once", action="store_true", help="poll once and exit")
    p.add_argument("--db", default=None, help="override the SQLite path")
    p.add_argument("--no-sound", action="store_true"); p.add_argument("--no-desktop", action="store_true")
    p.add_argument("--no-telegram", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    s = load_settings(environment=a.env)
    if a.symbol != s.exchange.symbol:
        print(f"Only {s.exchange.symbol} is configured (config/delta.yaml); got {a.symbol}", file=sys.stderr)
        return 2
    tf = a.tf or s.session.default_timeframe
    if tf not in s.session.timeframes:
        print(f"--tf must be one of {list(s.session.timeframes)}", file=sys.stderr)
        return 2
    leverage = a.leverage if a.leverage is not None else s.risk.default_leverage
    try:
        rc.validate_leverage(leverage, s)
    except rc.LeverageError as exc:
        print(f"Refusing to start: {exc}", file=sys.stderr)
        return 2
    strategies = tuple(s.strategy.strategies) if a.strategy == "all" else (a.strategy,)
    demo = a.market == "demo"
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / "worker.log", encoding="utf-8")])
    poll = a.poll if a.poll is not None else s.worker.poll_seconds
    if demo:
        df = build_demo_frame(s, tf)
        if a.replay:
            feed: Feed = ReplayFeed(df, max(60, len(df) - a.replay_bars), s.worker.replay_window_bars, a.speed or s.worker.replay_candles_per_poll)
            poll = s.worker.replay_poll_seconds if a.poll is None else a.poll
        else:
            feed = StaticFeed(df)
    else:
        if not 30 <= poll <= 60:
            print("--poll must be between 30 and 60 seconds for live data", file=sys.stderr)
            return 2
        feed = DeltaFeed(s, tf)
    db = Path(a.db) if a.db else db_path_for(s, demo)
    cfg = s.alerts
    cfg = type(cfg)(**{**cfg.__dict__, "sound": cfg.sound and not a.no_sound, "desktop": cfg.desktop and not a.no_desktop,
                       "telegram": cfg.telegram and not a.no_telegram})
    notifier = Notifier(cfg)
    if cfg.telegram and not notifier.telegram_ready:
        log.info("Telegram disabled: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set")
    w = Worker(feed, Journal(db, s), AlertStore(db), notifier, s, a.symbol, tf, strategies,
               a.capital if a.capital is not None else s.risk.default_capital_usd, leverage)
    log.info("database: %s (%s data)", db, "synthetic demo" if demo else s.environment)
    w.run(poll, max_ticks=1 if a.once else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
