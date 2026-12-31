"""Alert texts (plain text, safe for terminal, desktop notifications and Telegram).

Wording rule (deliberate, do not blur): "invalidated" means a setup that was already journaled and then died before
entry (format_invalidated). A trigger that failed the confirmation rules is "failed confirmation"; one that confirmed
but could not be sized or was filtered out is "confirmed, but not tradeable". The three are different events and the
texts never use each other's words.

Only the CONFIRMED text contains " | LONG" / " | SHORT"; the other tiers use a middle dot, so a reader (or a test) can
tell a tradeable alert from an informational one at a glance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from alerts.validate import chase_limit


def _p(x: float) -> str:
    s = f"{x:,.1f}"
    return s[:-2] if s.endswith(".0") else s


@dataclass(frozen=True)
class AlertContext:
    """Everything the tier texts need beyond the signal itself. Times are formatted in `tz`; nothing stored is ever local."""
    symbol: str
    timeframe: str
    tz: str = "UTC"
    usd_inr: float = 1.0
    risk_pct: float = 1.0
    drift_pct: float = 0.3                 # config risk.max_price_drift_pct - the same limit delta_trader enforces
    trades_today: int = 0
    max_trades: int = 3
    daily_pnl_usd: float = 0.0
    expiry: Optional[pd.Timestamp] = None  # when the setup stops being actionable (next candle close)


def fmt_time(ts, tz: str = "UTC") -> str:
    """UTC timestamp -> 'HH:MM IST' in the display zone. Display only: never feed this back into a key or a comparison."""
    if ts is None:
        return "n/a"
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    local = t.tz_convert(ZoneInfo(tz))
    return f"{local:%H:%M} {local:%Z}".strip()


def _head(label: str, side: str, strategy: str, c: AlertContext) -> str:
    return f"{label} \u00b7 {c.symbol} {c.timeframe} \u00b7 {side} ({strategy})"


def format_setup_forming(o, c: AlertContext) -> str:
    """A trigger candle closed. NOT an entry - the next candle decides."""
    closed = o.trigger_time                          # trigger_time is the candle's OPEN time; it closed one bar later
    if o.trigger_time is not None and o.next_close is not None:
        closed = pd.Timestamp(o.trigger_time) + (pd.Timestamp(o.next_close) - pd.Timestamp(o.trigger_time)) / 2
    text = (f"{_head('SETUP FORMING', o.side, o.strategy, c)}\n"
            f"Trigger candle closed {fmt_time(closed, c.tz)}. No entry yet: the next candle must confirm it.\n"
            f"Decision when that candle closes, about {fmt_time(o.next_close, c.tz)}. Do nothing until then.")
    x = getattr(o, "explain", None)
    return text + _forming_detail(o.side, x) if x else text


def _forming_detail(side: str, x: dict) -> str:
    """What the engine calculated: why it triggered, and the exact test the next candle has to pass.
    Numbers only - no entry, no target, nothing to place. The same seven rules as strategy.crypto_engine._confirm_detail."""
    long = side == "LONG"
    reasons = [r.strip().rstrip(".") for r in x.get("reasons", []) if r and r.strip() and not r.startswith("Trailing stop")][:4]
    lines = ["", "Why it triggered: " + ("; ".join(reasons) if reasons else "n/a") + f" (score {x['score']:+g})."]
    side_of = "above" if long else "below"
    levels = [f"{n} {_p(v)}" for n, v in (("VWAP", x.get("vwap")), ("EMA20", x.get("ema20"))) if v is not None]
    lines.append(f"The next candle must: close {'bullish' if long else 'bearish'} and {side_of} the trigger close {_p(x['trigger_close'])}"
                 + (f"; stay {side_of} " + " and ".join(levels) if levels else "")
                 + f"; never trade {'down' if long else 'up'} to {_p(x['stop'])} (that cancels it)"
                 + f"; and close {'at or below' if long else 'at or above'} {_p(x['limit'])} "
                   f"(further than that is too extended, or the reward falls under {x['min_rr']:g}R).")
    mkt = []
    if x.get("adx") is not None:
        mkt.append(f"ADX {x['adx']:.1f} (needs {x['adx_min']:g}+)")
    mkt.append(f"{x['crosses']} VWAP crosses today (max {x['max_crosses']})")
    mkt.append(f"ATR {_p(x['atr'])}")
    lines.append("Market now: " + ", ".join(mkt) + ".")
    lines.append("These are the checks, not an entry: no entry, stop or target exists until the candle confirms.")
    return "\n".join(lines)


def format_not_confirmed(o, c: AlertContext) -> str:
    """Either a confirmation rule failed, or it confirmed and then could not be traded. Never called 'invalidated'."""
    if o.stage == "not_confirmed":
        return (f"{_head('NOT CONFIRMED', o.side, o.strategy, c)}\n"
                f"Trigger from {fmt_time(o.trigger_time, c.tz)} failed confirmation: {o.detail}\n"
                f"No trade. The setup is finished; nothing to place or cancel.")
    return (f"{_head('NO TRADE', o.side, o.strategy, c)}\n"
            f"Trigger from {fmt_time(o.trigger_time, c.tz)} was confirmed, but is not tradeable: {o.detail}\n"
            f"No trade. Confirmation passed; the setup was dropped after it.")


def format_confirmed(plan, c: AlertContext, score: float | None = None) -> str:
    """The only tradeable tier: confirmed AND sized by the risk engine."""
    long = plan.side == "LONG"
    lo, hi = plan.entry * (1 - c.drift_pct / 100), plan.entry * (1 + c.drift_pct / 100)
    stop_pct = plan.stop_distance / plan.entry * 100
    trail = float(getattr(plan, "trail_distance", 0.0) or 0.0)
    lines = [
        f"{c.symbol} {c.timeframe} | {plan.side} ({plan.strategy}) | confirmed {fmt_time(plan.time, c.tz)}",
        f"Entry {_p(plan.entry)} | SL {_p(plan.sl)} ({'-' if long else '+'}{stop_pct:.2f}%) | TP1 {_p(plan.tp1)} ({plan.rr:g}R)"
        + (f" | Trailing stop {_p(trail)}" if trail > 0 else f" | TP2 {_p(plan.tp2)}"),
        f"Size {plan.qty_btc:.3f} BTC ({plan.contracts} contracts) | Leverage {plan.leverage:g}x | "
        f"Risk {c.risk_pct:g}% = ${plan.risk_usd:,.2f} (\u20b9{plan.risk_usd * c.usd_inr:,.0f}) | Score {(score if score is not None else plan.score):+g}",
        "Why: " + ("; ".join(plan.reasons) if plan.reasons else "n/a"),
        f"Valid while price stays within {c.drift_pct:g}% of entry ({_p(lo)}-{_p(hi)})"
        + (f" and until {fmt_time(c.expiry, c.tz)}, when the next candle closes." if c.expiry is not None else "."),
        f"Today: {c.trades_today}/{c.max_trades} trades | realised P&L ${c.daily_pnl_usd:+,.2f}",
        "Place the stop-loss on the exchange.",
    ]
    if plan.strategy == "trend_follow":
        lines.insert(-1, "Exit: the stop trails the Supertrend line and only tightens; also out if Supertrend flips or the EMAs cross back. "
                         "TP1 is a reference level, TP2 a far cap. Entry is at the next candle's open.")
    if trail > 0:
        lines.insert(-1, f"Trailing stop starts at {_p(plan.sl)} and only tightens; TP1 is a far safety target.")
    return "\n".join(lines)


def format_observed(o, plan, c: AlertContext, cfg=None) -> str:
    """trend_follow in OBSERVE mode: what the strategy WOULD have done. Nothing is journaled and nothing is tradeable, so this
    never uses the ' | LONG' form that marks a CONFIRMED alert."""
    x = o.explain or {}
    long = o.side == "LONG"
    fast, slow = (cfg.ema_fast, cfg.ema_slow) if cfg is not None else (7, 21)
    passed = [t for _, ok, t in x.get("checks", []) if ok]
    lines = [f"{_head('OBSERVED', o.side, o.strategy, c)} \u00b7 OBSERVE ONLY",
             f"EMA{fast} crossed {'above' if long else 'below'} EMA{slow} at {fmt_time(o.trigger_time, c.tz)}; every check agrees as of the candle that just closed."]
    if hasattr(plan, "sl"):
        stop_pct = plan.stop_distance / plan.entry * 100
        lines.append(f"Would enter at the next candle's open (about {_p(plan.entry)}). Initial stop {_p(plan.sl)} ({'-' if long else '+'}{stop_pct:.2f}%), "
                     f"first reference level {_p(plan.tp1)} ({plan.rr:g}R).")
        lines.append(f"Would risk {c.risk_pct:g}% = ${plan.risk_usd:,.2f} (\u20b9{plan.risk_usd * c.usd_inr:,.0f}): {plan.qty_btc:.3f} BTC at {plan.leverage:g}x.")
    else:
        lines.append(f"Would enter at the next candle's open. Not sizeable: {getattr(plan, 'reason', 'n/a')}")
    lines.append("Exit rule: a trailing Supertrend stop that only tightens; also out if Supertrend flips or the EMAs cross back; "
                 "a far safety cap and a 3-day time limit.")
    if passed:
        lines.append("Checks passed: " + "; ".join(passed))
    lines.append("OBSERVE ONLY: nothing was logged and no paper trade exists. Nothing to place or cancel.")
    return "\n".join(lines)


def format_paused(c: AlertContext, since: str = "") -> str:
    """Sent while alerts are paused, so silence is never mistaken for a quiet market."""
    return (f"ALERTS PAUSED \u00b7 {c.symbol} {c.timeframe}\n"
            f"Setups are still being evaluated and journaled; only delivery is paused{(' since ' + since) if since else ''}.\n"
            "Suppressed alerts are dropped, not queued. Resume to start receiving them again.")


def format_alert(plan, atr: float, symbol: str, timeframe: str, candle_close: pd.Timestamp, usd_inr: float,
                 risk_pct: float, max_chase_atr: float) -> str:
    """The setup message. `candle_close` = close time of the signal candle (open + timeframe)."""
    lim = chase_limit(plan.side, plan.entry, atr, max_chase_atr)
    cmp = ">" if plan.side == "LONG" else "<"
    why = "; ".join(plan.reasons) if plan.reasons else "n/a"
    return (f"{symbol} {timeframe} | {plan.side} ({plan.strategy}) | candle closed {candle_close:%H:%M} UTC\n"
            f"Entry {_p(plan.entry)} (limit near; skip if price {cmp} {_p(lim)}) | SL {_p(plan.sl)} | TP1 {_p(plan.tp1)} | TP2 {_p(plan.tp2)}\n"
            f"RR {plan.rr:g} | Size {plan.qty_btc:.3f} BTC ({plan.contracts} contracts) | Leverage {plan.leverage:g}x | "
            f"Liq ~ {_p(plan.liquidation_price)} | Risk {risk_pct:g}% (${plan.risk_usd:,.2f} / ₹{plan.risk_usd * usd_inr:,.0f})\n"
            f"Why: {why}\n"
            f"Valid until: next candle close. Place the stop-loss on the exchange.")


def format_invalidated(row, reason: str, symbol: str, timeframe: str) -> str:
    return (f"INVALIDATED {symbol} {timeframe} | {row['side']} ({row['strategy']}) from candle {pd.Timestamp(row['signal_time']):%H:%M} UTC\n"
            f"Reason: {reason}\nDo not enter. Cancel any resting order for this setup.")


def format_heartbeat(symbol: str, timeframe: str, price: float, last_candle: pd.Timestamp, trades_today: int, max_trades: int,
                     open_trades: int, hours: float, feed_status: str = "") -> str:
    """`feed_status` e.g. "ok, polled 20s ago" - so a heartbeat also tells you the data is still arriving."""
    return (f"Heartbeat {symbol} {timeframe} | no setup in the last {hours:g}h | worker alive\n"
            f"Last price {_p(price)} | last closed candle {last_candle:%Y-%m-%d %H:%M} UTC | "
            f"trades today {trades_today}/{max_trades} | open paper trades {open_trades}"
            + (f"\nFeed: {feed_status}" if feed_status else ""))


def format_started(c: AlertContext, strategies: tuple[str, ...], env: str, restarted: bool, previous: str = "",
                   charts: str = "off", bot: str = "off", paused: bool = False) -> str:
    """Sent when the worker starts. A restart you did not expect is a health event, so this is never suppressed."""
    head = "WORKER RESTARTED" if restarted else "WORKER STARTED"
    return (f"{head} \u00b7 {c.symbol} {c.timeframe} ({env})\n"
            + (f"Previous start: {previous}\n" if restarted and previous else "")
            + f"Strategies: {', '.join(strategies)}\nCharts: {charts} | Buttons and commands: {bot}"
            + ("\nALERTS ARE PAUSED (send /resume to receive setups)." if paused else ""))


def format_problem(kind: str, symbol: str, timeframe: str, detail: str) -> str:
    title = {"api_failure": "DATA/API FAILURE", "stale": "STALE DATA", "recovered": "RECOVERED"}.get(kind, kind.upper())
    return f"{title} {symbol} {timeframe} | {detail}"


def format_catch_up(res, c: AlertContext) -> str:
    """Trades the worker would have taken while it was not running. RECORDS ONLY: the moment has passed, so nothing here is
    tradeable and no line uses the ' | LONG' / ' | SHORT' form that marks a live CONFIRMED alert."""
    start, end = fmt_time(res.first, c.tz), fmt_time(pd.Timestamp(res.last) + res.bar, c.tz)
    lines = [f"CATCH-UP \u00b7 {c.symbol} {c.timeframe} \u00b7 records only",
             f"The worker was not running. I checked {res.checked} missed candle(s), {start} to {end}."]
    if not res.trades:
        lines.append("No trade would have been taken in that time.")
    else:
        lines.append(f"{len(res.trades)} trade(s) the system would have taken, now recorded in the journal:")
        total, done = 0.0, 0
        for t in res.trades:
            fill = t["entry_price"] if pd.notna(t.get("entry_price")) else t["entry"]
            head = (f"#{t['id']} {t['side']} ({t['strategy']}) \u00b7 confirmed {fmt_time(pd.Timestamp(t['signal_time']) + res.bar, c.tz)} \u00b7 "
                    f"entry {_p(fill)} \u00b7 SL {_p(t['sl'])} \u00b7 TP {_p(t['tp1'])}")
            st = t["status"]
            if st == "closed":
                total, done = total + float(t["net_pnl"]), done + 1
                tail = (f"closed by {t['exit_reason']} at {_p(t['exit_price'])} in the {fmt_time(t['exit_time'], c.tz)} candle: "
                        f"{float(t['net_pnl']):+,.2f} USD ({float(t['r_multiple']):+.2f}R)")
            elif st == "open":
                tail = "still open: neither stop nor target reached yet"
            elif st == "cancelled":
                tail = f"entry never filled ({t['exit_reason']}); no trade"
            else:
                tail = "entry not filled yet"
            lines.append(f"{head}\n    {tail}")
        if done:
            lines.append(f"Closed so far: {done} trade(s), {total:+,.2f} USD.")
    if res.rejected:
        lines.append(f"{res.rejected} confirmed setup(s) were refused by the risk rules (also in the journal).")
    lines.append("RECORDS ONLY: those moments have passed. Nothing was alerted as tradeable and no order was placed. "
                 "Keep the worker running (or use a cloud server) to get live alerts.")
    return "\n".join(lines)
