"""Is a planned setup still worth alerting / entering at the CURRENT price?"""
from __future__ import annotations

from typing import Optional


def validate_setup(side: str, entry: float, sl: float, tp1: float, atr: float, price: float, max_chase_atr: float) -> Optional[str]:
    """Reason to SKIP the setup at `price`, or None if it is still valid.
      * the stop or TP1 has already been reached/passed,
      * price has run more than `max_chase_atr` x ATR beyond the planned entry (chasing = worse RR than planned)."""
    if side == "LONG":
        if price <= sl:
            return f"price {price:,.1f} is already at/below the stop {sl:,.1f}"
        if price >= tp1:
            return f"price {price:,.1f} has already reached TP1 {tp1:,.1f}"
        limit = entry + max_chase_atr * atr
        if price > limit:
            return f"price {price:,.1f} is {(price - entry) / atr:.2f} ATR above entry {entry:,.1f} (limit {max_chase_atr:g} ATR = {limit:,.1f})"
    elif side == "SHORT":
        if price >= sl:
            return f"price {price:,.1f} is already at/above the stop {sl:,.1f}"
        if price <= tp1:
            return f"price {price:,.1f} has already reached TP1 {tp1:,.1f}"
        limit = entry - max_chase_atr * atr
        if price < limit:
            return f"price {price:,.1f} is {(entry - price) / atr:.2f} ATR below entry {entry:,.1f} (limit {max_chase_atr:g} ATR = {limit:,.1f})"
    else:
        raise ValueError(f"side must be LONG or SHORT, got {side!r}")
    return None


def chase_limit(side: str, entry: float, atr: float, max_chase_atr: float) -> float:
    """Price beyond which the setup must be skipped (shown in the alert text)."""
    return entry + max_chase_atr * atr if side == "LONG" else entry - max_chase_atr * atr
