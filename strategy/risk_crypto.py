"""Risk engine for the Delta BTC perpetual (paper trading). HIGHEST-PRIORITY module: everything that decides whether a
signal may become a trade lives here.

Rules enforced (all numbers from config/delta.yaml):
  * HARD leverage cap (risk.max_leverage = 3): `validate_leverage` raises LeverageError above it, and the cap is checked
    again inside `plan_trade`, so neither the UI slider nor a caller can bypass it.
  * Size from risk: risk_per_trade_pct of capital is what you lose if the stop is hit, INCLUDING round-trip fees and
    slippage; converted to whole contracts with the real contract value; notional is additionally capped so that
    notional / capital <= leverage <= max_leverage.
  * Liquidation (isolated margin) must be at least `liq_buffer_multiple` x the stop distance away from entry, and on the
    far side of the stop. NOTE the exchange's liquidation formula is not in Delta's public docs: `liquidation_price` is a
    conservative model (see config/delta.yaml margin.*, liquidation_model_verified: false).
  * Daily loss limit, max trades/day, cooldown after consecutive losses, one position at a time: `gate_check`.

1R (`risk_usd`) is the planned loss if the stop is hit: price risk (contracts x contract_value x |entry - stop|) plus
round-trip fees plus slippage, i.e. at most risk_per_trade_pct of capital. A stop-out is therefore about -1R; funding paid
while holding is the only cost not budgeted, so a stop-out can land slightly below -1R.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Sequence

import pandas as pd

from data.delta_settings import DeltaSettings

log = logging.getLogger(__name__)


class LeverageError(ValueError):
    """Requested leverage is above the hard cap (or not positive)."""


@dataclass(frozen=True)
class Rejection:
    code: str          # leverage | stop | size | liquidation | gate:<kind>
    reason: str

    def __bool__(self) -> bool:      # so `if plan:` is False for rejections
        return False


@dataclass(frozen=True)
class TradePlan:
    side: str
    time: pd.Timestamp
    strategy: str
    entry: float
    sl: float
    tp1: float
    tp2: float
    rr: float
    score: float
    contracts: int
    contract_value: float
    qty_btc: float
    leverage: float                # leverage the isolated position is opened with (<= cap)
    effective_leverage: float      # notional / capital (<= leverage)
    notional: float
    margin: float
    liquidation_price: float
    liq_distance_pct: float
    stop_distance: float
    risk_usd: float                # 1R: planned loss at the stop = price risk + round-trip fees + slippage (<= risk budget)
    price_risk_usd: float          # price risk alone: contracts x contract_value x stop distance
    fees_entry: float
    fees_exit_sl: float
    fees_roundtrip_at_sl: float
    slippage_est: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    trail_distance: float = 0.0    # >0: stop trails the best price by this much (never loosens); 0 = fixed stop

    def __bool__(self) -> bool:
        return True

    def asdict(self) -> dict:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


@dataclass(frozen=True)
class ClosedTrade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    pnl_usd: float                 # net of fees and funding


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    code: str = "ok"
    reason: str = ""

    def __bool__(self) -> bool:
        return self.allowed


# ------------------------------------------------------------------------------------------- leverage
def validate_leverage(leverage: float, s: DeltaSettings) -> float:
    cap = s.risk.max_leverage
    if not (leverage > 0):
        raise LeverageError(f"leverage must be positive, got {leverage}")
    if leverage > cap + 1e-12:
        raise LeverageError(f"leverage {leverage}x exceeds the hard cap of {cap}x (config/delta.yaml risk.max_leverage)")
    return float(leverage)


# ------------------------------------------------------------------------------------------- money maths
def round_to_tick(price: float, tick: float, mode: str = "nearest") -> float:
    q = price / tick
    n = {"nearest": round(q), "down": math.floor(q + 1e-9), "up": math.ceil(q - 1e-9)}[mode]
    return round(n * tick, 10)


def fee(notional: float, role: str, s: DeltaSettings) -> float:
    """Exchange commission incl. GST on `notional` USD."""
    return notional * s.fees.rate(role)


def liquidation_price(side: str, entry: float, contracts: int, leverage: float, s: DeltaSettings) -> float:
    """Isolated-margin liquidation estimate (linear USD contract). MODEL, not the exchange's published formula.

        margin M = notional / leverage;   entry fee is paid out of that balance
        k = maintenance_rate + liquidation_penalty + exit taker fee (incl. GST), all charged on the exit notional
        long : equity(P) = M - fee_in + qty*(P - E) = qty*P*k   ->  P = (E - (M - fee_in)/qty) / (1 - k)
        short: equity(P) = M - fee_in + qty*(E - P) = qty*P*k   ->  P = (E + (M - fee_in)/qty) / (1 + k)
    """
    if contracts <= 0:
        raise ValueError("contracts must be positive")
    qty = contracts * s.exchange.contract_value
    notional = qty * entry
    cushion = notional / leverage - fee(notional, "taker", s)           # worst case: entry paid as taker
    k = s.margin.maintenance_margin_rate + s.margin.liquidation_penalty_rate + s.fees.rate("taker")
    per_unit = cushion / qty
    if side == "LONG":
        return max(0.0, (entry - per_unit) / (1 - k))
    if side == "SHORT":
        return (entry + per_unit) / (1 + k)
    raise ValueError(f"side must be LONG or SHORT, got {side!r}")


def plan_trade(pos, capital: float, leverage: float, s: DeltaSettings, slippage_bps: float | None = None) -> TradePlan | Rejection:
    """Turn a strategy Position (side/entry/sl/tp1/tp2/rr/score/strategy/reasons) into a sized, risk-checked TradePlan,
    or a Rejection explaining why not. Raises LeverageError if `leverage` is above the hard cap."""
    leverage = validate_leverage(leverage, s)                           # engine-level enforcement (UI is not trusted)
    r, tick, cv = s.risk, s.exchange.tick_size, s.exchange.contract_value
    slip = (s.backtest.slippage_bps if slippage_bps is None else slippage_bps) / 1e4
    long = pos.side == "LONG"
    entry = round_to_tick(pos.entry, tick)
    sl = round_to_tick(pos.sl, tick, "down" if long else "up")           # round the stop AWAY from entry: never understate risk
    tp1 = round_to_tick(pos.tp1, tick)
    tp2 = round_to_tick(pos.tp2, tick)
    stop_dist = (entry - sl) if long else (sl - entry)
    if stop_dist <= 0:
        return Rejection("stop", f"stop {sl} is not on the loss side of entry {entry}")

    risk_budget = capital * r.risk_per_trade_pct / 100
    per_contract_loss = (stop_dist * cv + fee(entry * cv, s.backtest.entry_role, s) + fee(sl * cv, s.backtest.sl_exit_role, s)
                         + (entry + sl) * cv * slip)
    by_risk = math.floor(risk_budget / per_contract_loss)
    by_leverage = math.floor(capital * leverage / (entry * cv))         # effective leverage <= chosen leverage <= cap
    contracts = min(by_risk, by_leverage)
    if contracts < r.min_contracts:
        return Rejection("size", f"risk budget ${risk_budget:,.2f} buys {by_risk} contract(s) and the leverage cap allows "
                                 f"{by_leverage}; minimum is {r.min_contracts} (1 contract = {cv} BTC)")

    qty = contracts * cv
    notional = qty * entry
    liq = liquidation_price(pos.side, entry, contracts, leverage, s)
    liq_dist = abs(entry - liq)
    on_far_side = liq < sl if long else liq > sl
    if not on_far_side or liq_dist < r.liq_buffer_multiple * stop_dist:
        return Rejection("liquidation", f"liquidation {liq:,.1f} is only {liq_dist / stop_dist:.2f}x the stop distance away "
                                        f"(need >= {r.liq_buffer_multiple}x and beyond the stop)")
    f_in, f_out = fee(notional, s.backtest.entry_role, s), fee(qty * sl, s.backtest.sl_exit_role, s)
    return TradePlan(side=pos.side, time=pos.time, strategy=pos.strategy, entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=pos.rr,
                     score=pos.score, contracts=int(contracts), contract_value=cv, qty_btc=qty, leverage=leverage,
                     effective_leverage=notional / capital, notional=notional, margin=notional / leverage,
                     liquidation_price=liq, liq_distance_pct=liq_dist / entry * 100, stop_distance=stop_dist,
                     risk_usd=stop_dist * qty + f_in + f_out + (entry + sl) * qty * slip, price_risk_usd=stop_dist * qty, fees_entry=f_in, fees_exit_sl=f_out, fees_roundtrip_at_sl=f_in + f_out,
                     slippage_est=(entry + sl) * qty * slip, reasons=tuple(pos.reasons),
                     trail_distance=round_to_tick(float(getattr(pos, 'trail', 0.0) or 0.0), tick))


# ------------------------------------------------------------------------------------------- daily gate
def _utc(ts) -> pd.Timestamp:
    if isinstance(ts, pd.Timestamp) and ts.tzinfo is not None and str(ts.tzinfo) == "UTC":
        return ts
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def gate_check(now, day_start_capital: float, entries: Sequence, closed: Sequence[ClosedTrade], open_positions: int,
               s: DeltaSettings) -> GateDecision:
    """May a NEW trade be opened at `now`?  (UTC trading day.)
      entries: entry timestamps of every trade (open or closed) - counted for max_trades_per_day
      closed : closed trades with net USD pnl - for the daily loss limit and the consecutive-loss cooldown
    """
    r = s.risk
    now = _utc(now)
    day = now.normalize()
    if open_positions >= r.max_concurrent_positions:
        return GateDecision(False, "gate:open_position", f"{open_positions} position(s) already open (max {r.max_concurrent_positions})")
    realised = sum(c.pnl_usd for c in closed if _utc(c.exit_time) >= day and _utc(c.exit_time).normalize() == day)
    limit = day_start_capital * r.daily_loss_limit_pct / 100
    if realised <= -limit:
        return GateDecision(False, "gate:daily_loss", f"daily loss limit hit: realised ${realised:,.2f} <= -${limit:,.2f} "
                                                      f"({r.daily_loss_limit_pct}% of ${day_start_capital:,.0f}); no new signals until 00:00 UTC")
    today_entries = sum(1 for e in entries if _utc(e) >= day and _utc(e).normalize() == day)
    if today_entries >= r.max_trades_per_day:
        return GateDecision(False, "gate:max_trades", f"{today_entries} trades already taken today (max {r.max_trades_per_day})")
    n = r.cooldown_after_consecutive_losses
    tail = sorted(closed, key=lambda c: _utc(c.exit_time))[-n:] if n > 0 else []
    if n > 0 and len(tail) == n and all(c.pnl_usd < 0 for c in tail):
        until = _utc(tail[-1].exit_time) + pd.Timedelta(minutes=r.cooldown_minutes)
        if now < until:
            return GateDecision(False, "gate:cooldown", f"{n} consecutive losses: cooling down until {until:%Y-%m-%d %H:%M} UTC")
    return GateDecision(True)


def evaluate(pos, capital: float, leverage: float, now, entries: Sequence, closed: Sequence[ClosedTrade], open_positions: int,
             s: DeltaSettings, day_start_capital: float | None = None, slippage_bps: float | None = None) -> TradePlan | Rejection:
    """Gate first (cheap, account-level), then sizing/liquidation checks. This is the one call strategies/UI/paper use."""
    validate_leverage(leverage, s)
    g = gate_check(now, day_start_capital if day_start_capital is not None else capital, entries, closed, open_positions, s)
    if not g:
        log.info("signal blocked: %s", g.reason)
        return Rejection(g.code, g.reason)
    return plan_trade(pos, capital, leverage, s, slippage_bps)
