"""Alert texts (plain text, safe for terminal, desktop notifications and Telegram)."""
from __future__ import annotations

import pandas as pd

from alerts.validate import chase_limit


def _p(x: float) -> str:
    s = f"{x:,.1f}"
    return s[:-2] if s.endswith(".0") else s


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
                     open_trades: int, hours: float) -> str:
    return (f"Heartbeat {symbol} {timeframe} | no setup in the last {hours:g}h | worker alive\n"
            f"Last price {_p(price)} | last closed candle {last_candle:%Y-%m-%d %H:%M} UTC | "
            f"trades today {trades_today}/{max_trades} | open paper trades {open_trades}")


def format_problem(kind: str, symbol: str, timeframe: str, detail: str) -> str:
    title = {"api_failure": "DATA/API FAILURE", "stale": "STALE DATA", "recovered": "RECOVERED"}.get(kind, kind.upper())
    return f"{title} {symbol} {timeframe} | {detail}"
