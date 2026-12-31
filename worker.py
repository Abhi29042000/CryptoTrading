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
import dataclasses
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import pandas as pd

from alerts import digest as digest_mod
from alerts.channels import Notifier
from alerts.format import (AlertContext, fmt_time, format_confirmed, format_heartbeat, format_invalidated, format_not_confirmed, format_observed,
                           format_catch_up, format_paused, format_problem, format_setup_forming, format_started)
from alerts.outbox import Outbox, suppression, tier_enabled
from alerts.store import AlertStore
from alerts.telegram_api import TelegramApi
from alerts.telegram_bot import TelegramBot, decision_buttons
from alerts.validate import validate_setup
from analysis.indicators import atr as atr_series
from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from charts.snapshot import ChartRenderer
from data import synthetic
from data.delta_settings import DeltaSettings, load_settings
from data.feeds import DeltaFeed, Feed, ReplayFeed, Snapshot, StaticFeed, closed_only
from paper import catchup
from paper.journal import Journal, db_path_for
from strategy import risk_crypto as rc
from strategy import trend_follow as tfs
from strategy.crypto_engine import CRYPTO_STRATEGIES, SignalOutcome, build_crypto_context, crypto_signal_detail

log = logging.getLogger("worker")


class Worker:
    def __init__(self, feed: Feed, journal: Journal, store: AlertStore, notifier: Notifier, s: DeltaSettings, symbol: str,
                 timeframe: str, strategies: tuple[str, ...], capital: float, leverage: float,
                 renderer: Optional[ChartRenderer] = None, trend_follow: Optional[bool] = None):
        rc.validate_leverage(leverage, s)                                   # refuse to even start above the hard cap
        # trend_follow has its own candle history, evaluation and alert kind, so it never goes through the generic loop below.
        want_tf = "trend_follow" in strategies
        strategies = tuple(n for n in strategies if n != "trend_follow")
        self.tf_on = bool(want_tf or (s.trend_follow.enabled if trend_follow is None else trend_follow))
        self._tf_long: Optional[pd.DataFrame] = None                        # trend_follow's long frame, as last fetched
        for name in strategies:
            if name not in CRYPTO_STRATEGIES:
                raise ValueError(f"unknown strategy {name!r}; choose from {sorted(CRYPTO_STRATEGIES)}")
        self.feed, self.journal, self.store, self.notifier, self.s = feed, journal, store, notifier, s
        self.symbol, self.tf, self.strategies = symbol, timeframe, strategies
        self.capital, self.leverage = capital, leverage
        self.bar = pd.Timedelta(seconds=s.resolution_seconds(timeframe))
        self.failures, self.stale, self.counts = 0, False, Counter()
        self.outbox = Outbox(store, s.notifications.outbox)
        self.n = s.notifications
        self._fail_episode = 0                                              # one api_failure/recovered pair per outage
        self._now = pd.Timestamp.now(tz="UTC")                              # the feed's clock (simulated in replay); one clock for queueing AND draining
        self.renderer = renderer                                            # None / not ready => every alert is plain text
        self.bot: Optional[TelegramBot] = None                              # attached by main() when Telegram is configured
        self.last_candle: Optional[pd.Timestamp] = None
        self.last_ok: Optional[pd.Timestamp] = None                         # feed clock at the last successful poll
        self.backfill_since: Optional[pd.Timestamp] = None                  # --backfill-since: replay from here instead of from the last handled candle
        self._caught_up = False                                             # catch-up runs once, on the first good poll

    # ------------------------------------------------------------------ alert plumbing
    @property
    def paused(self) -> bool:
        """Delivery switched off by the user. Evaluation, journaling and the outbox keep running."""
        return self.store.get("paused") == "1"

    def _emit(self, kind: str, text: str, dedupe: str, now, image_fn: Optional[Callable[[], Optional[bytes]]] = None,
              buttons: Optional[list] = None, rule: str = "", **cols) -> bool:
        """Record the alert and queue it for delivery. A suppressed alert is DROPPED, not held back: releasing a
        queue later would hand you a pile of setups that died hours ago. It is still written to the alerts table,
        so the app and the digest can show what you were not told. `image_fn` renders the chart lazily, so nothing is
        drawn for an alert that will not be delivered (or when no Telegram chat is there to receive it)."""
        why = suppression(kind, now, self.n, self.paused)
        self.store.log_message(kind, text, self.symbol, self.tf, cols.get("strategy", ""), cols.get("side", ""),
                               cols.get("candle_time"), cols.get("trade_id"), f"suppressed:{why}" if why else "queued", at=now, rule=rule)
        if why:
            self.counts[f"suppressed_{why}"] += 1
            return False
        image = image_fn() if (image_fn and self.notifier.wants_images) else None
        self.outbox.queue(kind, dedupe, text, now, image=image, buttons=buttons)
        return True

    def _chart(self, df, ctx, pats, levels, title: str, **kw) -> Callable[[], Optional[bytes]]:
        """A deferred snapshot of the last N candles (None when charts are off, unavailable, or the render fails)."""
        def render() -> Optional[bytes]:
            if not (self.renderer and self.renderer.ready):
                return None
            return self.renderer.snapshot(df, ctx, pats, levels, candles=self.n.chart.candles, title=title, **kw)
        return render

    def _drain(self, now) -> None:
        try:
            self.outbox.drain(self.notifier, now)
        except Exception as exc:                                            # noqa: BLE001 - delivery must never kill the loop
            log.warning("outbox drain failed: %s", type(exc).__name__)

    def _context(self, now, entries, closed) -> AlertContext:
        today = sum(1 for e in entries if pd.Timestamp(e).normalize() == now.normalize())
        pnl = sum(c.pnl_usd for c in closed if c.exit_time >= now.normalize())
        return AlertContext(self.symbol, self.tf, self.n.timezone, self.s.usd_inr, self.s.risk.risk_per_trade_pct,
                            self.s.risk.max_price_drift_pct, today, self.s.risk.max_trades_per_day, pnl)

    def _emit_tier(self, o: SignalOutcome, c: AlertContext, now, chart: Optional[tuple] = None) -> None:
        """One informational tier alert (setup_forming / not_confirmed / not_tradeable). `chart` = (df, ctx, pats, levels).
        A tier switched off in config is still LOGGED (delivered='tier_off') so the digest counts every trigger and every
        failed rule; it just is not sent."""
        kind = "setup_forming" if o.stage == "forming" else o.stage
        text = format_setup_forming(o, c) if o.stage == "forming" else format_not_confirmed(o, c)
        if not tier_enabled(kind, self.n):
            self.store.log_message(kind, text, self.symbol, self.tf, o.strategy, o.side, o.trigger_time, None, "tier_off", at=now,
                                   rule=o.failed_rule)
            return
        image_fn = None
        if o.stage == "forming" and chart is not None:                      # not_confirmed is text only: the chart would add nothing
            title = f"{self.symbol} {self.tf} \u00b7 SETUP FORMING \u00b7 {o.side} ({o.strategy})"
            image_fn = self._chart(*chart, title=title, trigger_time=o.trigger_time, prospect=o.prospect)
        self._emit(kind, text, f"{kind}|{o.strategy}|{o.side}|{pd.Timestamp(o.trigger_time).isoformat()}", now, image_fn=image_fn,
                   rule=o.failed_rule, strategy=o.strategy, side=o.side, candle_time=o.trigger_time)
        self.counts[kind] += 1

    # ------------------------------------------------------------------ one poll
    def tick(self) -> dict:
        self._poll_bot()                                                    # commands first: a /pause must take effect before this tick's alerts
        try:
            return self._tick()
        finally:
            self._maybe_digest()                                            # queue first, so it leaves in THIS poll, not the next
            self._drain(self._now)

    def _poll_bot(self) -> None:
        if self.bot is None:
            return
        try:
            self.counts["bot_updates"] += self.bot.poll()
        except Exception as exc:                                            # noqa: BLE001 - the bot must never take the worker down
            log.warning("telegram bot poll failed: %s", type(exc).__name__)

    def _tick(self) -> dict:
        try:
            snap = self.feed.poll()
        except Exception as exc:  # noqa: BLE001 - network/API trouble must never kill the worker
            return self._api_failure(exc)
        self._now, self.last_ok = snap.now, snap.now
        self._api_ok()
        df = closed_only(snap.df, self.bar, snap.now)                       # never trust the feed: no forming candle past this line
        if df.empty:
            return {"status": "no_data"}
        self.last_candle = df.index[-1]
        self._check_stale(df, snap)
        if not self._caught_up and not self.stale:
            self._caught_up = True
            self._catch_up(df, snap)
        self._maintain_pending(df, snap)
        last = df.index[-1]
        out: dict = {"status": "ok", "candle": last, "alerts": 0}
        key = f"last_candle:{self.symbol}:{self.tf}"
        if self.store.get(key) != last.isoformat():                         # first poll after a candle closed
            out["alerts"] = self._process_new_candle(df, snap)
            if self.tf_on:
                out["alerts"] += self._process_trend_follow(df, snap)
            self.store.set(key, last.isoformat())
        self._heartbeat(df, snap)
        self._paused_reminder(snap)
        return out

    # ------------------------------------------------------------------ new closed candle -> alerts
    def _process_new_candle(self, df: pd.DataFrame, snap: Snapshot) -> int:
        i = len(df) - 1
        last, now = df.index[i], snap.now
        ctx, pats = build_crypto_context(df, self.s), detect_patterns(df)
        levels = support_resistance(df)
        atr = float(ctx.atr.iloc[i])
        chart = (df, ctx, pats, levels)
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
                outcome("blocked", gate.reason)                             # deliberately silent: nothing here is actionable
                self.counts["blocked"] += 1
                continue
            c = dataclasses.replace(self._context(now, entries, closed), expiry=last + 2 * self.bar)
            outcomes = crypto_signal_detail(ctx, pats, levels, i, name, self.s)
            for extra in outcomes[1:]:                                      # this candle refused one trigger AND is a new one
                self._emit_tier(extra, c, now, chart)
            o = outcomes[0]
            if o.stage == "none":
                outcome("no_signal", o.message or "")
                continue
            if o.stage in ("forming", "not_confirmed", "not_tradeable"):
                self._emit_tier(o, c, now, chart)
                outcome({"forming": "forming"}.get(o.stage, o.stage), o.detail)
                continue
            pos = o.position
            reason = validate_setup(pos.side, pos.entry, pos.sl, pos.tp1, atr, snap.price, self.s.worker.max_chase_atr)
            if reason is None and pos.rr + 1e-9 < self.s.strategy.min_rr:
                reason = f"RR {pos.rr} is below the minimum {self.s.strategy.min_rr}"
            if reason:                                                      # confirmed, then the live price moved: NOT a confirmation failure
                log.info("SKIPPED %s %s %s: %s", self.symbol, pos.side, name, reason)
                self._emit_tier(dataclasses.replace(o, stage="not_tradeable", failed_rule="price", detail=reason), c, now, chart)
                outcome("skipped", reason)
                self.counts["skipped"] += 1
                continue
            plan = rc.evaluate(pos, equity, self.leverage, now, entries, closed, open_n, self.s, day_start_capital=day_start)
            if not plan:                                                    # confirmed but cannot be sized - worse than no alert if we called it tradeable
                log.info("REJECTED %s %s %s: %s", self.symbol, pos.side, name, plan.reason)
                self.journal.log_signal(pos, plan, equity, self.symbol, self.tf, "worker")
                self._emit_tier(dataclasses.replace(o, stage="not_tradeable", failed_rule="risk", detail=plan.reason), c, now, chart)
                outcome("rejected", plan.reason)
                self.counts["rejected"] += 1
                continue
            trade_id = self.journal.log_signal(pos, plan, equity, self.symbol, self.tf, "worker")     # opens the paper trade
            text = format_confirmed(plan, c)
            title = f"{self.symbol} {self.tf} \u00b7 CONFIRMED \u00b7 {plan.side} ({name})"
            buttons = (decision_buttons(trade_id, self.n.bot.app_url) if (self.bot is not None and trade_id) else None)
            self._emit("confirmed", text, f"confirmed|{name}|{plan.side}|{pd.Timestamp(o.trigger_time).isoformat()}", now,
                       image_fn=self._chart(df, ctx, pats, levels, title=title, plan=plan, trigger_time=o.trigger_time),
                       buttons=buttons, strategy=name, side=plan.side, candle_time=last, trade_id=trade_id)
            outcome("alerted")
            self.counts["alerted"] += 1
            sent += 1
        return sent

    # ------------------------------------------------------------------ trend_follow (observe by default)
    def _process_trend_follow(self, df: pd.DataFrame, snap: Snapshot) -> int:
        """One evaluation of trend_follow on the newest closed candle. mode='observe': ONE informational 'observed' alert per
        confirmed setup, nothing journaled. mode='paper': journaled and alerted like the other strategies. Never an order."""
        cfg, name, now = self.s.trend_follow, tfs.NAME, snap.now
        lf = self._tf_frame(df)
        if lf is None:
            self.counts["tf_no_history"] += 1
            return 0
        from strategy.trend_follow_backtest import make_ctx
        ctx = make_ctx(lf)
        i = len(ctx) - 1
        last = ctx.index[i]
        if not self.store.reserve(self.symbol, self.tf, name, last):
            self.counts["duplicate"] += 1
            return 0
        outcome = lambda o, why="": self.store.set_outcome(self.symbol, self.tf, name, last, o, why)
        o = tfs.detail(ctx, i, self.s)[0]
        if o.stage == "none":
            outcome("no_signal")
            return 0
        if o.stage != "confirmed":                                          # forming / not_confirmed: recorded for the study, never sent
            self.store.log_message(f"tf_{o.stage}", o.message or "", self.symbol, self.tf, name, o.side, o.trigger_time, None,
                                   "observe_log", at=now, rule=o.failed_rule)
            outcome(o.stage, o.detail)
            return 0
        s_eff, lev = tfs.effective_settings(self.s), tfs.effective_leverage(self.s, self.leverage)
        entries, closed, open_n = self.journal.gate_state(now, self.bar)
        equity = self.capital + sum(c.pnl_usd for c in closed)
        day_start = self.capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
        c = dataclasses.replace(self._context(now, entries, closed), expiry=last + 2 * self.bar, risk_pct=s_eff.risk.risk_per_trade_pct)
        if cfg.mode != "paper":
            plan = rc.evaluate(o.position, equity, lev, now, [], [], 0, s_eff, day_start_capital=day_start)     # sizing only: no gate, no journal
            text = format_observed(o, plan, c, cfg)
            self._emit("observed", text, f"observed|{name}|{o.side}|{pd.Timestamp(o.trigger_time).isoformat()}", now,
                       strategy=name, side=o.side, candle_time=last)
            outcome("observed")
            self.counts["observed"] += 1
            return 1
        gate = rc.gate_check(now, day_start, entries, closed, open_n, s_eff)
        if not gate:
            outcome("blocked", gate.reason)
            self.counts["blocked"] += 1
            return 0
        plan = rc.evaluate(o.position, equity, lev, now, entries, closed, open_n, s_eff, day_start_capital=day_start)
        if not plan:
            self.journal.log_signal(o.position, plan, equity, self.symbol, self.tf, "worker")
            outcome("rejected", plan.reason)
            self.counts["rejected"] += 1
            return 0
        trade_id = self.journal.log_signal(o.position, plan, equity, self.symbol, self.tf, "worker")
        buttons = decision_buttons(trade_id, self.n.bot.app_url) if (self.bot is not None and trade_id) else None
        self._emit("confirmed", format_confirmed(plan, c), f"confirmed|{name}|{plan.side}|{pd.Timestamp(o.trigger_time).isoformat()}", now,
                   buttons=buttons, strategy=name, side=plan.side, candle_time=last, trade_id=trade_id)
        outcome("alerted")
        self.counts["alerted"] += 1
        return 1

    # ------------------------------------------------------------------ catch-up: candles missed while the worker was off
    def _catch_up(self, df: pd.DataFrame, snap: Snapshot) -> None:
        """Record (paper journal only) the trades the system would have taken while this worker was not running. Never alerts
        a missed setup as tradeable and never touches an exchange; at most it sends ONE records-only summary."""
        explicit = self.backfill_since is not None
        since = self.backfill_since if explicit else self.store.get(f"last_candle:{self.symbol}:{self.tf}")
        if not since:
            return                                                          # first run ever: nothing was missed
        try:
            res = catchup.run(self.journal, df, self.s, self.symbol, self.tf, self.strategies, self.capital, self.leverage, since,
                              None if explicit else catchup.MAX_HOURS)
        except Exception as exc:                                            # noqa: BLE001 - a catch-up bug must never stop live signalling
            log.warning("catch-up failed: %s", type(exc).__name__)
            return
        if res is None:
            return
        log.info("catch-up: %d missed candle(s) checked, %d trade(s) recorded, %d refused", res.checked, len(res.trades), res.rejected)
        self.counts["catchup_trades"] += len(res.trades)
        if res.trades or res.rejected or res.checked >= 4:                  # a restart a minute later is not worth a message
            text = format_catch_up(res, AlertContext(self.symbol, self.tf, self.n.timezone))
            self._emit("digest", text, f"catchup|{pd.Timestamp(res.first).isoformat()}|{pd.Timestamp(res.last).isoformat()}", snap.now)

    # ------------------------------------------------------------------ pending setups: fills / invalidation
    def _shown_strategies(self) -> tuple[str, ...]:
        return self.strategies + ((f"trend_follow ({self.s.trend_follow.mode})",) if self.tf_on else ())

    def _tf_frame(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """trend_follow's long candle history (None when the feed has none or the fetch failed). Same newest candle as `df`."""
        if self._tf_long is not None and self._tf_long.index[-1] == df.index[-1]:
            return self._tf_long
        fn = getattr(self.feed, "long_frame", None)
        if fn is None:
            return None
        try:
            lf = closed_only(fn(self.s.trend_follow.history_bars), self.bar, self._now)
        except Exception as exc:                                            # noqa: BLE001 - a research strategy must never stop the others
            log.warning("trend_follow history unavailable: %s", type(exc).__name__)
            return None
        if lf.empty or lf.index[-1] != df.index[-1]:
            return None
        self._tf_long = lf
        return lf

    def _maintain_pending(self, df: pd.DataFrame, snap: Snapshot) -> None:
        tr = self.journal.trades()
        active_tf = (not tr.empty) and bool(((tr.strategy == tfs.NAME) & tr.status.isin(["pending", "open"])).any())
        self.journal.update_fills(df, long=self._tf_frame(df) if active_tf else None)     # fills / stops / targets on CLOSED candles only
        for tid, why in self.journal.newly_cancelled:
            self._invalidated(tid, why)
        pending = self.journal.trades("pending")
        if pending.empty:
            return
        atr = float(atr_series(df, 14).iloc[-1])
        for r in pending[(pending.source == "worker") & (pending.strategy != tfs.NAME)].itertuples():   # live price check (trend_follow enters at the next open) while the limit order is still unfilled
            why = validate_setup(r.side, r.entry, r.sl, r.tp1, atr, snap.price, self.s.worker.max_chase_atr)
            if why and self.journal.cancel(int(r.id), why):
                self._invalidated(int(r.id), why)

    def _invalidated(self, trade_id: int, reason: str) -> None:
        row = self.journal.get_trade(trade_id)
        if not row or row["source"] != "worker":
            return
        text = format_invalidated(row, reason, self.symbol, self.tf)
        self._emit("invalidated", text, f"invalidated|{trade_id}", self._now, strategy=row["strategy"], side=row["side"],
                   candle_time=row["signal_time"], trade_id=trade_id)
        self.counts["invalidated"] += 1

    # ------------------------------------------------------------------ Telegram bot host (read-only, except the pause flag)
    def status_text(self) -> str:
        entries, _, open_n = self.journal.gate_state(self._now, self.bar)
        today = sum(1 for e in entries if pd.Timestamp(e).normalize() == self._now.normalize())
        last = fmt_time(self.last_candle, self.n.timezone) if self.last_candle is not None else "none yet"
        return (f"STATUS {self.symbol} {self.tf} ({self.s.environment})\n"
                f"Worker alive | alerts {'PAUSED since ' + (self.store.get('paused_since') or '?') if self.paused else 'on'}\n"
                f"Last closed candle {last} | feed: {self._feed_status(self._now)}\n"
                f"Today {today}/{self.s.risk.max_trades_per_day} trades | open paper trades {open_n} | "
                f"alerts waiting to send {self.outbox.pending()}\n"
                f"Strategies: {', '.join(self._shown_strategies())}")

    def last_text(self) -> str:
        kinds = ("confirmed", "alert", "setup_forming", "not_confirmed", "not_tradeable", "invalidated")
        rows = self.store.messages(kinds, limit=3)
        if rows.empty:
            return "No setups yet since this database was created."
        lines = ["LAST ALERTS"]
        for r in rows.itertuples():
            age = int((pd.Timestamp.now(tz="UTC") - pd.Timestamp(r.created_at)).total_seconds() // 60)
            lines.append(f"{fmt_time(r.created_at, self.n.timezone)} ({age} min ago) \u00b7 {r.kind} \u00b7 "
                         f"{r.strategy or '-'} {r.side or ''}".rstrip() + f"\n   {str(r.text).splitlines()[0][:110]}")
        return "\n".join(lines)

    def today_text(self) -> str:
        return digest_mod.format_today(digest_mod.day_summary(self.store, self.journal, self.s, self._now, self.n.timezone), self.n.timezone)

    def set_paused(self, paused: bool) -> str:
        """The ONE state the bot can change: whether alerts are delivered. Evaluation and journaling never stop."""
        if paused:
            if self.paused:
                return f"Already paused since {self.store.get('paused_since') or '?'}."
            self.store.set("paused", "1")
            self.store.set("paused_since", fmt_time(self._now, self.n.timezone))
            self.store.set("paused_after_id", str(self.store.last_alert_id()))
            return ("Alerts PAUSED. Setups are still evaluated and journaled; only delivery stops, and anything suppressed "
                    "is dropped, not queued. Health alerts still arrive. Send /resume to start receiving setups again.")
        if not self.paused:
            return "Alerts are already on."
        dropped = self.store.count_alerts_after(int(self.store.get("paused_after_id") or 0), "suppressed:paused")
        self.store.set("paused", "0")
        self.store.set("paused_reminded", "")
        return f"Alerts RESUMED. {dropped} alert(s) were dropped while paused (none were queued). /today shows the totals."

    def attach_bot(self, bot: TelegramBot) -> None:
        self.bot = bot

    # ------------------------------------------------------------------ digest + startup
    def _maybe_digest(self) -> None:
        cfg = self.n.digest
        if not cfg.enabled:
            return
        try:
            day = digest_mod.due(self._now, self.n.timezone, cfg.time, self.store.get("last_digest"))
            if day is None:
                return
            self.store.set("last_digest", day)                              # marked BEFORE sending: a crash loses one digest, never repeats it
            d = digest_mod.day_summary(self.store, self.journal, self.s, self._now, self.n.timezone)
            self._emit("digest", digest_mod.format_digest(d, self.n.timezone, self.paused, day), f"digest|{day}", self._now)
            self.counts["digest"] += 1
        except Exception as exc:                                            # noqa: BLE001 - a digest bug must not stop signalling
            log.warning("daily digest failed: %s", type(exc).__name__)

    def announce_start(self) -> None:
        """Tell the user the worker is up (or came back up). A restart you did not ask for is a health event."""
        now = pd.Timestamp.now(tz="UTC") if self._now is None else self._now
        prev = self.store.get("last_started")
        self.store.set("last_started", pd.Timestamp(now).isoformat())
        ctx = AlertContext(self.symbol, self.tf, self.n.timezone)
        charts = "on" if (self.renderer and self.renderer.ready) else "off (text only)"
        text = format_started(ctx, self._shown_strategies(), self.s.environment, prev is not None,
                              fmt_time(prev, self.n.timezone) if prev else "", charts, "on" if self.bot else "off", self.paused)
        self._emit("started", text, f"started|{pd.Timestamp(now).isoformat()}", now)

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
        text = format_heartbeat(self.symbol, self.tf, snap.price, df.index[-1], today, self.s.risk.max_trades_per_day, open_n, hours,
                                self._feed_status(snap.now))
        self._emit("heartbeat", text, f"heartbeat|{snap.now.isoformat()}", snap.now)
        self.counts["heartbeat"] += 1

    def _feed_status(self, now) -> str:
        """One line on the data feed: arriving or not, how stale, how many polls failed in a row."""
        if self.last_ok is None:
            return "no successful poll yet"
        age = max(0, int((pd.Timestamp(now) - self.last_ok).total_seconds()))
        state = "STALE" if self.stale else ("DEGRADED" if self.failures else "ok")
        return f"{state}, last good poll {age}s ago, {self.failures} failed poll(s) in a row"

    def _paused_reminder(self, snap: Snapshot) -> None:
        """While paused, say so now and then: a paused worker must never be mistaken for a quiet market."""
        if not self.paused:
            self.store.set("paused_reminded", "")
            return
        hours = float(self.n.paused_reminder_hours)
        last = self.store.get("paused_reminded") or ""
        if last and snap.now - pd.Timestamp(last) < pd.Timedelta(hours=hours):
            return
        self.store.set("paused_reminded", snap.now.isoformat())
        c = AlertContext(self.symbol, self.tf, self.n.timezone)
        self._emit("paused", format_paused(c, self.store.get("paused_since") or ""), f"paused|{snap.now.isoformat()}", snap.now)
        self.counts["paused_reminder"] += 1

    def _api_failure(self, exc: Exception) -> dict:
        self.failures += 1
        log.warning("poll failed (%d in a row): %s", self.failures, type(exc).__name__)
        if self.failures == self.s.worker.api_failures_before_alert:
            text = format_problem("api_failure", self.symbol, self.tf,
                                  f"{self.failures} consecutive failures ({type(exc).__name__}). No new signals until data returns.")
            self._emit("api_failure", text, f"api_failure|{self._fail_episode}", self._now)
            self.counts["api_failure"] += 1
        return {"status": "api_failure", "failures": self.failures}

    def _api_ok(self) -> None:
        if self.failures >= self.s.worker.api_failures_before_alert:
            text = format_problem("recovered", self.symbol, self.tf, f"data is flowing again after {self.failures} failed polls")
            self._emit("recovered", text, f"recovered|{self._fail_episode}", self._now)
            self._fail_episode += 1                                         # next outage gets its own dedupe keys
        self.failures = 0

    def _check_stale(self, df: pd.DataFrame, snap: Snapshot) -> None:
        if not self.feed.check_stale:
            return
        age = snap.now - df.index[-1]
        if age > 2 * self.bar:                                              # normal age of the last closed candle is 1-2 bars
            if not self.stale:
                text = format_problem("stale", self.symbol, self.tf,
                                      f"last closed candle opened {df.index[-1]:%Y-%m-%d %H:%M} UTC ({age / self.bar:.1f} bars ago). Signals are unreliable.")
                self._emit("stale", text, f"stale|{df.index[-1].isoformat()}", snap.now)
                self.counts["stale"] += 1
            self.stale = True
        else:
            self.stale = False

    # ------------------------------------------------------------------ loop
    def run(self, poll_seconds: float, sleep: Callable[[float], None] = time.sleep, max_ticks: Optional[int] = None) -> None:
        n = 0
        log.info("worker started: %s %s strategies=%s leverage<=%gx poll=%gs (paper trading only)", self.symbol, self.tf,
                 ",".join(self.strategies), self.leverage, poll_seconds)
        self.announce_start()
        self._drain(self._now)
        try:
            while not self.feed.exhausted and (max_ticks is None or n < max_ticks):
                self.tick()
                n += 1
                if self.feed.exhausted or (max_ticks is not None and n >= max_ticks):
                    break
                sleep(poll_seconds)
        except KeyboardInterrupt:
            log.info("stopped by user")
        finally:
            if self.renderer:
                self.renderer.stop()                                        # never leave a headless Chrome running
        log.info("worker finished after %d polls: %s", n, dict(self.counts))


# ---------------------------------------------------------------------------------------------- CLI
def build_demo_frame(s: DeltaSettings, timeframe: str) -> pd.DataFrame:
    freq = timeframe.replace("m", "min") if timeframe.endswith("m") else timeframe
    return synthetic.make_btc(s.session.default_history_bars, freq=freq)


def sample_alerts(s: DeltaSettings, symbol: str, timeframe: str) -> list[tuple[str, str]]:
    """One realistic example of every alert kind, built from fake data - no feed, no journal, no network.
    Used by --test-alert to check wording and formatting (especially on a phone) without waiting days for a setup."""
    now = pd.Timestamp.now(tz="UTC").floor("min")
    bar = pd.Timedelta(seconds=s.resolution_seconds(timeframe))
    c = AlertContext(symbol, timeframe, s.notifications.timezone, s.usd_inr, s.risk.risk_per_trade_pct,
                     s.risk.max_price_drift_pct, trades_today=1, max_trades=s.risk.max_trades_per_day,
                     daily_pnl_usd=12.40, expiry=now + bar)
    entry, atr = 50_000.0, 420.0
    pos = SimpleNamespace(side="LONG", time=now, entry=entry, sl=entry - atr, tp1=entry + 2 * atr, tp2=entry + 4 * atr,
                          rr=2.0, score=4.5, strategy="momentum",
                          reasons=["Closed above the last 6 bars' high with EMA20 > EMA50",
                                   "Confirmed by the next candle: closed higher, above VWAP and EMA20"], trail=atr)
    plan = rc.plan_trade(pos, s.risk.default_capital_usd, s.risk.default_leverage, s)
    out = [("setup_forming", format_setup_forming(
                SignalOutcome("forming", "momentum", "LONG", trigger_time=now, next_close=now + 2 * bar), c))]
    if plan:
        out.append(("confirmed", format_confirmed(plan, c)))
    else:                                                                   # sizing refused even this sample: say so plainly
        out.append(("confirmed", f"(sample plan could not be sized: {plan.reason})"))
    out += [
        ("not_confirmed", format_not_confirmed(
            SignalOutcome("not_confirmed", "breakout", "SHORT", trigger_time=now - bar, confirm_time=now,
                          failed_rule="vwap", detail="close is below VWAP 50,120.0"), c)),
        ("not_tradeable", format_not_confirmed(
            SignalOutcome("not_tradeable", "reversal", "LONG", trigger_time=now - bar, confirm_time=now,
                          failed_rule="chop", detail="chop: ADX 14.2 < 18"), c)),
        ("invalidated", format_invalidated({"side": "LONG", "strategy": "momentum", "signal_time": now - bar},
                                           "price 51,900.0 has already reached TP1 50,840.0", symbol, timeframe)),
        ("heartbeat", format_heartbeat(symbol, timeframe, entry, now - bar, 1, s.risk.max_trades_per_day, 0,
                                       s.worker.heartbeat_hours)),
        ("stale", format_problem("stale", symbol, timeframe, "last closed candle opened 2 h ago. Signals are unreliable.")),
        ("api_failure", format_problem("api_failure", symbol, timeframe, "3 consecutive failures (ConnectionError).")),
        ("recovered", format_problem("recovered", symbol, timeframe, "data is flowing again after 3 failed polls")),
        ("paused", format_paused(c, "09:00 IST")),
    ]
    return out


def _sample_images(s: DeltaSettings, notifier: Notifier, symbol: str, timeframe: str) -> dict[str, bytes]:
    """Chart PNGs for the two tiers that carry one, drawn from synthetic candles. {} if charts are off or unavailable."""
    if not s.notifications.chart.enabled:
        return {}
    renderer = ChartRenderer(True, s.notifications.chart.width, s.notifications.chart.height)
    try:
        if not renderer.warm_up():
            return {}
        df = build_demo_frame(s, timeframe)
        ctx, pats, lv = build_crypto_context(df, s), detect_patterns(df), support_resistance(df)
        e, a = float(df.close.iloc[-1]), float(ctx.atr.iloc[-1])
        pos = SimpleNamespace(side="LONG", time=df.index[-1], entry=e, sl=e - 1.5 * a, tp1=e + 3 * a, tp2=e + 4.5 * a, rr=2.0,
                              score=4.5, strategy="momentum", reasons=["sample"], trail=a)
        plan = rc.plan_trade(pos, s.risk.default_capital_usd, s.risk.default_leverage, s)
        n = s.notifications.chart.candles
        out = {}
        for kind, kw in (("setup_forming", dict(trigger_time=df.index[-1], prospect=pos, title=f"{symbol} {timeframe} \u00b7 SETUP FORMING (sample)")),
                         ("confirmed", dict(plan=plan or None, trigger_time=df.index[-2], title=f"{symbol} {timeframe} \u00b7 CONFIRMED (sample)"))):
            png = renderer.snapshot(df, ctx, pats, lv, candles=n, **kw)
            if png:
                out[kind] = png
        return out
    finally:
        renderer.stop()


def run_test_alerts(s: DeltaSettings, notifier: Notifier, symbol: str, timeframe: str) -> int:
    """Send one of each alert through the real formatters and the real outbox, on a throwaway in-memory database so
    nothing is de-duplicated against your live alerts."""
    store = AlertStore(":memory:")
    box = Outbox(store, s.notifications.outbox)
    now = pd.Timestamp.now(tz="UTC")
    samples = sample_alerts(s, symbol, timeframe)
    images = _sample_images(s, notifier, symbol, timeframe) if notifier.wants_images else {}
    for kind, text in samples:
        box.queue(kind, f"test:{kind}", text, now, image=images.get(kind))
    counts = box.drain(notifier, now, limit=len(samples) + 1)
    if notifier.wants_images:
        log.info("--test-alert: %d chart image(s) attached (setup_forming, confirmed). Real confirmed alerts also carry the "
                 "Taking it / Skip buttons; the samples do not, because their trade ids are not in your journal.", len(images))
    log.info("--test-alert: %d sample alert(s), delivery %s", len(samples), dict(counts))
    if counts["sent"] < len(samples):
        log.warning("some samples were not delivered on every channel; see the lines above")
    return 0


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
    p.add_argument("--no-chart", action="store_true", help="never attach chart images (plain text alerts)")
    p.add_argument("--no-bot", action="store_true", help="do not poll Telegram for button taps and /commands")
    p.add_argument("--backfill-since", default=None, metavar="'YYYY-MM-DD HH:MM'",
                   help="UTC. On start, record (journal only, no alerts) the trades the system would have taken since then. "
                        "Without it, the worker catches up from the last candle it handled (at most 72 h back).")
    p.add_argument("--test-alert", action="store_true",
                   help="send one sample of every alert kind (fake data, throwaway database) and exit")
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
    if a.test_alert:
        return run_test_alerts(s, notifier, a.symbol, tf)
    renderer = None
    if s.notifications.chart.enabled and not a.no_chart and notifier.wants_images:
        renderer = ChartRenderer(True, s.notifications.chart.width, s.notifications.chart.height)
        renderer.warm_up()                                                  # logs the ONE "unavailable" line if it cannot work
    journal, store = Journal(db, s), AlertStore(db)
    w = Worker(feed, journal, store, notifier, s, a.symbol, tf, strategies,
               a.capital if a.capital is not None else s.risk.default_capital_usd, leverage, renderer)
    if s.notifications.bot.enabled and not a.no_bot and not demo and notifier.wants_images:      # same condition = Telegram is configured and on
        w.attach_bot(TelegramBot(TelegramApi.from_env(), store, journal, w))
    if a.backfill_since:
        try:
            since = pd.Timestamp(a.backfill_since)
        except ValueError:
            print("--backfill-since must look like '2026-12-28 00:00' (UTC)", file=sys.stderr)
            return 2
        w.backfill_since = since.tz_localize("UTC") if since.tzinfo is None else since.tz_convert("UTC")
    log.info("database: %s (%s data)", db, "synthetic demo" if demo else s.environment)
    w.run(poll, max_ticks=1 if a.once else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
