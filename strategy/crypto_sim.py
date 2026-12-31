"""Trade simulator shared by the crypto backtest AND the paper journal (so paper fills follow the same rules).

Rules (candle-based, deliberately pessimistic):
  * a signal is generated on a CLOSED bar; the order fills at the NEXT bar's open, plus adverse slippage (market/taker);
  * if SL and a target are both touched in one bar, the stop is assumed first;
  * TP1 closes `tp1_close_fraction` of the contracts (whole contracts; a 1-contract trade takes no partial) as a limit/maker
    fill and moves the stop to the entry price; the rest exits at TP2 / stop / time-stop (`max_bars_in_trade`);
  * stop and time-stop exits are market orders: adverse slippage + taker fee; target exits are limit orders: maker fee;
  * funding is charged at each settlement time (config funding.settlement_hours_utc) while the position is held;
  * every fee includes GST (config fees.gst_on_fees).
Fills are idealised - see the backtest warning in config/delta.yaml.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from data.delta_settings import DeltaSettings
from strategy.risk_crypto import TradePlan, fee


@dataclass
class SimTrade:
    plan: TradePlan
    status: str                                   # pending | open | closed
    entry_time: Optional[pd.Timestamp] = None
    entry_price: float = float("nan")
    exit_time: Optional[pd.Timestamp] = None      # OPEN time of the bar in which the last leg exited
    exit_reason: Optional[str] = None
    exit_index: Optional[int] = None              # position in the candle frame passed in
    gross_pnl: float = 0.0                        # price P&L incl. slippage, before fees/funding (open: marked to last close)
    fees: float = 0.0
    funding: float = 0.0                          # signed cost: positive = paid
    slippage: float = 0.0
    bars_held: int = 0
    remaining_contracts: int = 0
    legs: list = field(default_factory=list)

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.fees - self.funding

    @property
    def r_multiple(self) -> float:
        return self.net_pnl / self.plan.risk_usd if self.plan.risk_usd else 0.0


def _bar_seconds(idx: pd.DatetimeIndex) -> int:
    return int(pd.Series(idx).diff().median().total_seconds()) if len(idx) > 1 else 900


def funding_cost(side: str, qty_btc: float, price: float, rate_pct: float, s: DeltaSettings) -> float:
    """Signed funding for one settlement: positive = this position PAYS. rate_pct is percent per interval."""
    pays_when_positive = (side == "LONG") == s.funding.longs_pay_when_positive
    sign = 1.0 if pays_when_positive else -1.0
    return sign * qty_btc * price * rate_pct / 100.0


def settlement_times(start: pd.Timestamp, end: pd.Timestamp, s: DeltaSettings) -> list[pd.Timestamp]:
    """Funding settlement instants t with start < t < end (UTC): paid only if the position is held across the instant."""
    out, day = [], start.tz_convert("UTC").normalize() - pd.Timedelta(days=1)
    while day <= end:
        for h in s.funding.settlement_hours_utc:
            t = day + pd.Timedelta(hours=h)
            if start < t < end:
                out.append(t)
        day += pd.Timedelta(days=1)
    return out


def _funding_total(plan_side: str, legs: list[tuple[pd.Timestamp, int]], candles: pd.DataFrame, entry_time: pd.Timestamp,
                   end_time: pd.Timestamp, s: DeltaSettings, cv: float, contracts: int) -> float:
    """Sum funding over settlements in (entry_time, end_time), with the contract count that was open at each instant.
    legs: [(exit_time_of_leg, contracts_closed)] in order."""
    total = 0.0
    has_col = "funding_pct" in candles and candles["funding_pct"].notna().any()
    for t in settlement_times(entry_time, end_time, s):
        open_c = contracts - sum(c for (lt, c) in legs if lt <= t)
        if open_c <= 0:
            continue
        pos = max(int(candles.index.searchsorted(t, side="right")) - 1, 0)   # last bar opening at or before t
        price = float(candles["open"].iloc[pos]) if candles.index[pos] == t else float(candles["close"].iloc[pos])
        rate = s.funding.default_rate_pct
        if has_col:
            v = candles["funding_pct"].iloc[pos]
            rate = float(v) if pd.notna(v) else rate
        total += funding_cost(plan_side, open_c * cv, price, rate, s)
    return total


def _limit_fill(plan: TradePlan, candles: pd.DataFrame, valid_bars: int) -> tuple[str, int, float, str]:
    """Limit order at plan.entry, live for `valid_bars` candles after the signal candle.
    Returns (state, index, price, reason): state 'filled' | 'cancelled' | 'pending'.
      long : fills when low <= entry (at the open if the bar opens below the limit); short mirrors.
      cancelled early if a bar reaches TP1 without ever touching the entry (the move has gone; chasing is not allowed)."""
    long = plan.side == "LONG"
    op, hi, lo = (candles[c].to_numpy() for c in ("open", "high", "low"))
    for j in range(min(len(candles), valid_bars)):
        if (lo[j] <= plan.entry) if long else (hi[j] >= plan.entry):
            return "filled", j, (min(plan.entry, float(op[j])) if long else max(plan.entry, float(op[j]))), ""
        if (hi[j] >= plan.tp1) if long else (lo[j] <= plan.tp1):
            return "cancelled", j, float("nan"), f"TP1 {plan.tp1:,.1f} was reached before the entry {plan.entry:,.1f} was touched"
    if len(candles) >= valid_bars:
        return "cancelled", valid_bars - 1, float("nan"), f"limit {plan.entry:,.1f} not touched within {valid_bars} candle(s)"
    return "pending", -1, float("nan"), ""


def simulate_trade(plan: TradePlan, candles: pd.DataFrame, s: DeltaSettings, final: bool = True,
                   slippage_bps: float | None = None, entry_mode: str = "next_open", limit_valid_bars: int = 1,
                   _entry_override: float | None = None, dynamic: "DynamicExits | None" = None) -> SimTrade:
    """Simulate `plan` on `candles` = the CLOSED bars after the signal bar (ascending, UTC index).
    final=True (backtest): a trade still running when the data ends is closed at the last close.
    final=False (paper): it stays 'open', marked to the last close, and is simulated again when new bars arrive."""
    if dynamic is not None:                                             # trend_follow: stop path + indicator exits (see below); entry is always next_open
        return _simulate_dynamic(plan, candles, s, final, slippage_bps, dynamic)
    bt = s.backtest
    slip = (bt.slippage_bps if slippage_bps is None else slippage_bps) / 1e4
    if len(candles) == 0:
        return SimTrade(plan, "pending")
    if entry_mode == "limit" and _entry_override is None:
        state, j0, px, why = _limit_fill(plan, candles, limit_valid_bars)
        if state == "pending":
            return SimTrade(plan, "pending")
        if state == "cancelled":
            return SimTrade(plan, "cancelled", exit_time=candles.index[j0], exit_reason=why)
        t = simulate_trade(plan, candles.iloc[j0:], s, final, slippage_bps, "next_open", limit_valid_bars, _entry_override=px)
        if t.exit_index is not None:
            t.exit_index += j0
        return t
    d = 1 if plan.side == "LONG" else -1
    cv, n = plan.contract_value, plan.contracts
    tp1_n = int(math.floor(n * bt.tp1_close_fraction)) if n >= 2 else 0
    tp1_n = max(1, tp1_n) if n >= 2 else 0
    trail = float(getattr(plan, "trail_distance", 0.0) or 0.0)
    trailing = trail > 0                                                # trailing mode: no TP1 partial / breakeven jump
    if trailing:
        tp1_n = 0

    if _entry_override is None:
        entry_price = float(candles["open"].iloc[0]) * (1 + d * slip)   # adverse: pay up when long, sell lower when short
        entry_role = bt.entry_role
    else:                                                               # limit fill: exact price, maker fee, no slippage
        entry_price, entry_role = _entry_override, "maker"
    t = SimTrade(plan, "open", entry_time=candles.index[0], entry_price=entry_price, remaining_contracts=n)
    t.fees += fee(n * cv * entry_price, entry_role, s)
    t.slippage += abs(entry_price - float(candles["open"].iloc[0])) * n * cv if _entry_override is None else 0.0
    sl_now, tp1_done = plan.sl, False
    best = entry_price
    legs: list[tuple[pd.Timestamp, int]] = []
    op, hi, lo, cl = (candles[c].to_numpy() for c in ("open", "high", "low", "close"))
    ix = candles.index
    bar_s = _bar_seconds(candles.index)

    def close_leg(j: int, contracts: int, price: float, role: str, reason: str, market: bool) -> None:
        px = price * (1 - d * slip) if market else price                 # market exits are adverse too
        t.gross_pnl += (px - entry_price) * d * contracts * cv
        t.fees += fee(contracts * cv * px, role, s)
        if market:
            t.slippage += abs(px - price) * contracts * cv
        t.remaining_contracts -= contracts
        legs.append((ix[j] + pd.Timedelta(seconds=bar_s), contracts))
        t.legs.append(dict(time=ix[j], contracts=contracts, price=px, reason=reason))

    limit = min(len(candles), bt.max_bars_in_trade)
    for j in range(limit):
        stop_hit = lo[j] <= sl_now if d == 1 else hi[j] >= sl_now
        if stop_hit:
            stop_px = min(sl_now, op[j]) if d == 1 else max(sl_now, op[j])     # a gap through the stop fills at the open
            moved = (sl_now > plan.sl) if d == 1 else (sl_now < plan.sl)
            tag = "TRAIL" if (trailing and moved) else ("BE/SL" if tp1_done else "SL")
            close_leg(j, t.remaining_contracts, stop_px, bt.sl_exit_role, "BE" if tp1_done else tag, True)
            t.exit_index, t.exit_reason = j, tag
            break
        if not trailing and not tp1_done and (hi[j] >= plan.tp1 if d == 1 else lo[j] <= plan.tp1):
            if tp1_n:
                close_leg(j, tp1_n, plan.tp1, bt.tp_exit_role, "TP1", False)
            tp1_done, sl_now = True, entry_price                         # stop to breakeven (actual fill)
        if (tp1_done or trailing) and (hi[j] >= plan.tp2 if d == 1 else lo[j] <= plan.tp2):
            close_leg(j, t.remaining_contracts, plan.tp2, bt.tp_exit_role, "TP2", False)
            t.exit_index, t.exit_reason = j, "TP2"
            break
        if trailing:                                                     # ratchet AFTER this bar's stop check (pessimistic: same-bar high can't save you)
            best = max(best, float(hi[j])) if d == 1 else min(best, float(lo[j]))
            sl_now = max(sl_now, best - trail) if d == 1 else min(sl_now, best + trail)
        t.bars_held = j + 1
    if t.remaining_contracts > 0:
        timed_out = len(candles) >= bt.max_bars_in_trade
        if timed_out or final:
            j = limit - 1
            reason = "TIME" if timed_out else "DATA_END"
            close_leg(j, t.remaining_contracts, float(cl[j]), bt.sl_exit_role, reason, True)
            t.exit_index, t.exit_reason = j, reason
        else:                                                           # paper: still running - mark to market, no exit yet
            t.gross_pnl += (float(cl[-1]) - entry_price) * d * t.remaining_contracts * cv
            end_time = ix[-1] + pd.Timedelta(seconds=bar_s)
            t.funding = _funding_total(plan.side, legs, candles, t.entry_time, end_time, s, cv, n)
            t.bars_held = len(candles)
            return t
    t.status = "closed"
    t.exit_time = ix[t.exit_index]
    t.bars_held = t.exit_index + 1
    t.funding = _funding_total(plan.side, legs, candles, t.entry_time, ix[t.exit_index] + pd.Timedelta(seconds=bar_s), s, cv, n)
    return t


# ------------------------------------------------------------------------------------------------ dynamic exits (trend_follow)
@dataclass(frozen=True)
class DynamicExits:
    """Exit rules that depend on indicators, precomputed CAUSALLY by the strategy and aligned 1:1 with the candles passed in.

    stop_path[j]  the stop level in force DURING candle j; it must have been known at the close of candle j-1 (the strategy
                  builds it from the previous bar's Supertrend, ratcheted so it never loosens). stop_path[0] is the initial stop.
    exit_flags[j] "" or a reason (e.g. "ST_FLIP", "EMA_X"): the condition was seen at the CLOSE of candle j, so the position is
                  closed at the OPEN of candle j+1 (market order: adverse slippage + taker fee).
    max_bars      time stop for this strategy only (the global backtest.max_bars_in_trade is not used).
    partial_fraction  > 0: that share of the contracts is closed at plan.tp1 (limit/maker); after it the stop never sits
                  behind the entry price. 0 = no partial; plan.tp2 then acts only as a far safety cap."""
    stop_path: np.ndarray
    exit_flags: np.ndarray
    max_bars: int
    partial_fraction: float = 0.0


def _simulate_dynamic(plan: TradePlan, candles: pd.DataFrame, s: DeltaSettings, final: bool, slippage_bps: float | None,
                      dyn: DynamicExits) -> SimTrade:
    """Same fills, fees, slippage, funding and pessimism as simulate_trade, with a per-candle stop and indicator exits.
    Order inside a candle: stop first (if it is touched the stop wins, even if a target was also touched), then the partial
    target, then the far cap. Indicator exits happen at the next candle's open. Entry: the first candle's open + slippage."""
    bt = s.backtest
    slip = (bt.slippage_bps if slippage_bps is None else slippage_bps) / 1e4
    if len(candles) == 0:
        return SimTrade(plan, "pending")
    if len(dyn.stop_path) != len(candles) or len(dyn.exit_flags) != len(candles):
        raise ValueError("DynamicExits arrays must have one entry per candle")
    d = 1 if plan.side == "LONG" else -1
    cv, n = plan.contract_value, plan.contracts
    part_n = 0
    if dyn.partial_fraction > 0 and n >= 2:
        part_n = max(1, int(math.floor(n * dyn.partial_fraction)))
    op, hi, lo, cl = (candles[c].to_numpy() for c in ("open", "high", "low", "close"))
    ix = candles.index
    bar_s = _bar_seconds(ix)
    entry_price = float(op[0]) * (1 + d * slip)
    t = SimTrade(plan, "open", entry_time=ix[0], entry_price=entry_price, remaining_contracts=n)
    t.fees += fee(n * cv * entry_price, bt.entry_role, s)
    t.slippage += abs(entry_price - float(op[0])) * n * cv
    legs: list[tuple[pd.Timestamp, int]] = []
    done_partial = False

    def close_leg(j: int, contracts: int, price: float, role: str, reason: str, market: bool) -> None:
        px = price * (1 - d * slip) if market else price
        t.gross_pnl += (px - entry_price) * d * contracts * cv
        t.fees += fee(contracts * cv * px, role, s)
        if market:
            t.slippage += abs(px - price) * contracts * cv
        t.remaining_contracts -= contracts
        legs.append((ix[j] + pd.Timedelta(seconds=bar_s), contracts))
        t.legs.append(dict(time=ix[j], contracts=contracts, price=px, reason=reason))

    limit = min(len(candles), int(dyn.max_bars))
    for j in range(limit):
        sl = float(dyn.stop_path[j])
        if done_partial:                                                 # after the partial the stop is never behind the entry
            sl = max(sl, entry_price) if d == 1 else min(sl, entry_price)
        if (lo[j] <= sl) if d == 1 else (hi[j] >= sl):
            fill = min(sl, float(op[j])) if d == 1 else max(sl, float(op[j]))           # a gap through the stop fills at the open
            moved = (sl > plan.sl) if d == 1 else (sl < plan.sl)
            tag = "TRAIL" if moved else "SL"
            close_leg(j, t.remaining_contracts, fill, bt.sl_exit_role, tag, True)
            t.exit_index, t.exit_reason = j, tag
            break
        if part_n and not done_partial and ((hi[j] >= plan.tp1) if d == 1 else (lo[j] <= plan.tp1)):
            close_leg(j, part_n, plan.tp1, bt.tp_exit_role, "TP1", False)
            done_partial = True
        if (hi[j] >= plan.tp2) if d == 1 else (lo[j] <= plan.tp2):
            close_leg(j, t.remaining_contracts, plan.tp2, bt.tp_exit_role, "TP2", False)
            t.exit_index, t.exit_reason = j, "TP2"
            break
        t.bars_held = j + 1
        flag = str(dyn.exit_flags[j] or "")
        if flag and j + 1 < limit:                                       # seen at this close -> leave at the next open
            close_leg(j + 1, t.remaining_contracts, float(op[j + 1]), bt.sl_exit_role, flag, True)
            t.exit_index, t.exit_reason = j + 1, flag
            break
    if t.remaining_contracts > 0:
        timed_out = len(candles) >= dyn.max_bars
        if timed_out or final:
            j = limit - 1
            reason = "TIME" if timed_out else "DATA_END"
            close_leg(j, t.remaining_contracts, float(cl[j]), bt.sl_exit_role, reason, True)
            t.exit_index, t.exit_reason = j, reason
        else:                                                            # paper: still running - mark to market, no exit yet
            t.gross_pnl += (float(cl[-1]) - entry_price) * d * t.remaining_contracts * cv
            t.funding = _funding_total(plan.side, legs, candles, t.entry_time, ix[-1] + pd.Timedelta(seconds=bar_s), s, cv, n)
            t.bars_held = len(candles)
            return t
    t.status = "closed"
    t.exit_time = ix[t.exit_index]
    t.bars_held = t.exit_index + 1
    t.funding = _funding_total(plan.side, legs, candles, t.entry_time, ix[t.exit_index] + pd.Timedelta(seconds=bar_s), s, cv, n)
    return t
