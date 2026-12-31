"""Signal generation for the Delta BTC perpetual: reuses the NSE strategy rules where they are market-agnostic
(trend_pullback, breakout, reversal), adds a 24/7 vwap_pullback, a chop filter, and funding/OI score inputs.

Differences from the NSE path (strategy/engine.py):
  * 24/7: VWAP resets at config session.vwap_reset_hour_utc (default 00:00 UTC) or is a rolling window; no 09:15-15:30 IST
    windows, no weekend/holiday logic.
  * ATR stop clamp is per market (crypto default 1.0-3.0 ATR) and passed through the context.
  * Score = strategy score +/- funding and OI adjustments; the signal is dropped if the adjusted score < strategy.min_score.
  * Chop filter: no signal if ADX is low or the close crossed VWAP many times this session.
Position sizing is NOT done here - see strategy/risk_crypto.py.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from analysis.crypto_flows import flow_adjustment, snapshot_at
from analysis.indicators import adx, utc_session_keys, vwap_cross_count, vwap_crypto
from data.delta_settings import DeltaSettings
from strategy import engine

log = logging.getLogger(__name__)
BAND_K1, BAND_K2 = 1.5, 2.0
VWAP_PULLBACK_SCORE = 4.0
CRYPTO_STRATEGIES = {k: engine.STRATEGIES[k] for k in ("trend_pullback", "breakout", "reversal")}
MOMENTUM_LOOKBACK, MOMENTUM_TRAIL_ATR, MOMENTUM_SCORE, MOMENTUM_TARGET_R = 6, 1.0, 3.5, 3.0
CRYPTO_STRATEGIES["momentum"] = ("Small momentum burst: close breaks the last 6 bars' high/low with the EMA20/50 trend, a decent body closing near its extreme, volume at/above average; exits with a 1-ATR TRAILING stop")
CRYPTO_STRATEGIES["trend_follow"] = ("Trend following: 4h close above/below EMA200, EMA7/21 cross, Supertrend, MACD, volume and ADX agree; "
                                     "own validation (no next-candle confirmation); trails the Supertrend line. See strategy/trend_follow.py")
CRYPTO_STRATEGIES["vwap_pullback"] = ("24/7 VWAP pullback: price trending on one side of VWAP dips back to it and a rejection candle "
                                      "closes away from it (target: 1.5-sigma band)")


def build_crypto_context(df: pd.DataFrame, s: DeltaSettings) -> pd.DataFrame:
    """Indicator frame for BTC candles (UTC index). Needs columns open/high/low/close/volume; optional `oi`, `funding_pct`."""
    if df.index.tz is None:
        raise ValueError("crypto candles must have a tz-aware UTC index")
    ctx = engine.build_context(df, atr_clamp=s.strategy.atr_stop_clamp, min_rr=s.strategy.min_rr)
    se = s.session
    vb = vwap_crypto(ctx, se.vwap_mode, se.vwap_reset_hour_utc, se.vwap_rolling_bars, BAND_K1, BAND_K2)
    ctx["vwap"], ctx["vwap_sd"] = vb.vwap, vb.sd
    ctx["vwap_u1"], ctx["vwap_l1"], ctx["vwap_u2"], ctx["vwap_l2"] = vb.upper1, vb.lower1, vb.upper2, vb.lower2
    keys = utc_session_keys(ctx.index, se.vwap_reset_hour_utc) if se.vwap_mode == "session" else pd.Series(0, index=ctx.index)
    ctx["session"] = keys
    ctx["adx"] = adx(ctx, s.strategy.chop.adx_period)
    ctx["vwap_crosses"] = vwap_cross_count(ctx.close, ctx.vwap, keys)
    return ctx


def chop_reason(ctx: pd.DataFrame, i: int, s: DeltaSettings) -> Optional[str]:
    """Why the market is too choppy to trade at bar i, or None."""
    c = s.strategy.chop
    a, x = ctx["adx"].iloc[i], int(ctx["vwap_crosses"].iloc[i])
    if np.isfinite(a) and a < c.adx_min:
        return f"chop: ADX {a:.1f} < {c.adx_min:g}"
    if x > c.max_vwap_crosses:
        return f"chop: {x} VWAP crosses this session (limit {c.max_vwap_crosses})"
    return None


def _vwap_pullback_triggers(ctx: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    cache = ctx.attrs.setdefault("_crypto_vwap_pullback", {})
    if "t" in cache:
        return cache["t"]
    o, h, l, c, vw, a = ctx.open, ctx.high, ctx.low, ctx.close, ctx.vwap, ctx.atr
    g = ctx["session"]
    share = (c > vw).astype(float).groupby(g).transform(lambda x: x.rolling(6, min_periods=4).mean())
    slope = vw - vw.groupby(g).shift(3)
    long = (share >= 0.66) & (slope > 0) & (l <= vw + 0.2 * a) & (c > vw) & (c > o)
    short = (share <= 0.34) & (slope < 0) & (h >= vw - 0.2 * a) & (c < vw) & (c < o)
    cache["t"] = (long.fillna(False).astype(bool), short.fillna(False).astype(bool))
    return cache["t"]


def _vwap_pullback(ctx: pd.DataFrame, levels, i: int) -> Optional[engine.Position]:
    longs, shorts = _vwap_pullback_triggers(ctx)
    is_long, is_short = bool(longs.iloc[i]), bool(shorts.iloc[i])
    if is_long == is_short:
        return None
    r = ctx.iloc[i]
    side = "LONG" if is_long else "SHORT"
    target = r.vwap_u1 if is_long else r.vwap_l1
    why = (f"Dip to VWAP {r.vwap:,.1f} in a {'rising' if is_long else 'falling'} VWAP trend, rejection candle closed "
           f"{'above' if is_long else 'below'} it")
    return engine._plan(side, ctx, i, levels, (1 if is_long else -1) * VWAP_PULLBACK_SCORE, "vwap_pullback",
                        [why, f"VWAP crosses this session: {int(r.vwap_crosses)}"], 0, 1,
                        target1=None if pd.isna(target) else float(target))


def _momentum(ctx: pd.DataFrame, levels, i: int) -> Optional[engine.Position]:
    r = ctx.iloc[i]
    a, rng = float(r.atr), float(r.high - r.low)
    if not np.isfinite(a) or a <= 0 or rng <= 0 or pd.isna(r.ema20) or pd.isna(r.ema50):
        return None
    prev = ctx.iloc[i - MOMENTUM_LOOKBACK: i]
    body = abs(float(r.close - r.open))
    vol_ok = bool(pd.isna(r.vol_ma) or r.volume >= r.vol_ma)
    if body < 0.5 * a or not vol_ok:
        return None
    up = r.ema20 > r.ema50 and r.close > r.ema20 and r.close > prev.high.max() and (r.close - r.low) / rng >= 0.7 and r.close > r.open
    dn = r.ema20 < r.ema50 and r.close < r.ema20 and r.close < prev.low.min() and (r.high - r.close) / rng >= 0.7 and r.close < r.open
    if up == dn or (up and r.rsi >= 80) or (dn and r.rsi <= 20):
        return None
    side = "LONG" if up else "SHORT"
    pos = engine._plan(side, ctx, i, levels, (1 if up else -1) * MOMENTUM_SCORE, "momentum",
                       [f"Closed {'above' if up else 'below'} the last {MOMENTUM_LOOKBACK} bars' {'high' if up else 'low'} "
                        f"with EMA20 {'>' if up else '<'} EMA50; body {body / a:.1f} ATR, volume {r.volume / r.vol_ma:.1f}x average"
                        if pd.notna(r.vol_ma) and r.vol_ma else "Momentum break with EMA trend",
                        f"Trailing stop {MOMENTUM_TRAIL_ATR:g} ATR behind the best price (starts at the initial stop, never loosens)"], 0, 1)
    if pos is None:
        return None
    risk = abs(pos.entry - pos.sl)
    far = pos.entry + (1 if up else -1) * MOMENTUM_TARGET_R * risk          # safety target; the trailing stop is the normal exit
    pos.tp1 = pos.tp2 = float(far)
    pos.rr = float(MOMENTUM_TARGET_R)
    pos.trail = float(MOMENTUM_TRAIL_ATR * a)
    return pos


def may_fire(ctx: pd.DataFrame, pats: pd.DataFrame, i: int, strategy: str) -> bool:
    """Cheap NECESSARY conditions (numpy, no row access) so the expensive per-bar engine call is skipped on ~95% of bars.
    Each test is implied by the engine's own rule for that strategy, so this never removes a signal the engine would emit."""
    if pats is None:                                             # no pattern frame supplied: cannot pre-filter
        return True
    pf = ctx.attrs.get("_prefilter")
    if pf is None or pf["pats"] is not pats:
        body = (ctx.close - ctx.open).abs().to_numpy()
        pf = dict(pats=pats, bias=pats["bias"].to_numpy(), strength=pats["strength"].to_numpy(),
                  strong=(body >= ctx.atr.to_numpy()) & (ctx.volume.to_numpy() > 1.2 * ctx.vol_ma.to_numpy()))
        ctx.attrs["_prefilter"] = pf
    if strategy == "reversal":
        return bool(pf["bias"][i] != 0 and pf["strength"][i] >= 2)
    if strategy == "trend_pullback":
        return bool(pf["bias"][i] != 0)
    if strategy == "breakout":
        return bool(pf["strong"][i])
    return True


def _trigger(ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame, i: int, strategy: str) -> Optional[engine.Position]:
    """The strategy's raw setup on closed bar i (before confirmation, chop and score filters)."""
    if i < 55 or not may_fire(ctx, pats, i, strategy):
        return None
    if strategy == "vwap_pullback":
        return _vwap_pullback(ctx, levels, i)
    if strategy == "momentum":
        return _momentum(ctx, levels, i)
    return engine.generate_signal(ctx, pats, levels, i=i, strategy=strategy, capital=0, lot=1)


CONFIRM_RULES = ("direction", "follow_through", "stop_touched", "vwap", "ema20", "extended", "reward")


@dataclass(frozen=True)
class SignalOutcome:
    """What a strategy did on one closed candle - the structured form the alert worker needs.

    stage: none          nothing happened
           forming       a trigger candle just closed; the NEXT candle decides (no entry yet)
           not_confirmed a confirmation rule failed      -> failed_rule is one of CONFIRM_RULES
           not_tradeable confirmation passed but the setup was dropped (chop / score, or the worker's
                         live-price and risk checks) -> NOT a confirmation failure; word it differently
           confirmed     a tradeable Position
    `message` reproduces the legacy crypto_signal_ex() reason string verbatim, so that wrapper is unchanged."""
    stage: str
    strategy: str
    side: str = ""
    position: Optional[engine.Position] = None
    trigger_time: Optional[pd.Timestamp] = None      # open time of the TRIGGER candle
    confirm_time: Optional[pd.Timestamp] = None      # open time of the candle that confirmed / refused it
    next_close: Optional[pd.Timestamp] = None        # when the confirming candle closes (stage 'forming' only)
    failed_rule: str = ""
    detail: str = ""
    message: str = ""
    prospect: Optional[engine.Position] = None       # a 'forming' trigger's would-be levels, for the chart ONLY. Never a signal.
    explain: Optional[dict] = None                   # 'forming' only: what the engine calculated, for the alert TEXT (no entry/target)


def _explain_forming(ctx: pd.DataFrame, f: engine.Position, i: int, s: DeltaSettings) -> dict:
    """Plain numbers behind a forming trigger: why it fired and what the next candle has to do. Mirrors
    _confirm_detail's rules; deliberately carries NO entry or target - only the level that cancels the setup."""
    c = ctx.iloc[i]
    long = f.side == "LONG"
    d = 1 if long else -1
    hi = float(ctx.attrs.get("atr_clamp", (1.0, 3.0))[1]) * float(c.atr)
    rr = s.strategy.min_rr
    ext = f.sl + d * hi                                         # entry may not be further than the ATR clamp from the stop
    rr_lim = (f.tp1 + rr * f.sl) / (1 + rr)                     # ...nor so far that the target pays < min R:R
    limit = min(ext, rr_lim) if long else max(ext, rr_lim)
    num = lambda v: float(v) if pd.notna(v) else None
    return {"reasons": list(f.reasons), "score": float(f.score), "trigger_close": float(c.close), "vwap": num(c.vwap),
            "ema20": num(c.ema20), "stop": float(f.sl), "limit": float(limit), "atr": float(c.atr), "adx": num(c.adx),
            "adx_min": float(s.strategy.chop.adx_min), "crosses": int(c.vwap_crosses),
            "max_crosses": int(s.strategy.chop.max_vwap_crosses), "min_rr": float(rr)}


def _confirm_detail(ctx: pd.DataFrame, trig: engine.Position, i: int, s: DeltaSettings) -> tuple[Optional[engine.Position], str, str]:
    """(position, failed_rule, why). See _confirm for the rules; this adds the machine-readable rule key."""
    pos, why = None, ""
    rule = ""
    t, c = ctx.iloc[i - 1], ctx.iloc[i]
    long = trig.side == "LONG"
    d = 1 if long else -1
    if d * (c.close - c.open) <= 0:
        return None, "direction", f"confirmation candle closed {'down' if long else 'up'} (needs a {'bullish' if long else 'bearish'} close)"
    if d * (c.close - t.close) <= 0:
        return None, "follow_through", f"close {c.close:,.1f} did not move past the trigger close {t.close:,.1f}"
    if (c.low <= trig.sl) if long else (c.high >= trig.sl):
        return None, "stop_touched", f"stop {trig.sl:,.1f} was touched"
    for name, lvl, key in (("VWAP", c.vwap, "vwap"), ("EMA20", c.ema20, "ema20")):
        if pd.notna(lvl) and d * (c.close - lvl) <= 0:
            return None, key, f"close is {'below' if long else 'above'} {name} {lvl:,.1f}"
    risk = d * (c.close - trig.sl)
    hi = float(ctx.attrs.get("atr_clamp", (1.0, 3.0))[1]) * float(c.atr)
    if risk <= 0 or risk > hi:
        return None, "extended", f"entry too extended: {risk:,.1f} from the stop (max {hi:,.1f})"
    reward = d * (trig.tp1 - c.close)
    rr = reward / risk
    if reward <= 0 or rr < s.strategy.min_rr - 1e-9:
        return None, "reward", f"target {trig.tp1:,.1f} now pays only {rr:.2f}R (min {s.strategy.min_rr:g})"
    pos = engine.Position(trig.side, ctx.index[i], float(c.close), trig.sl, trig.tp1, trig.tp2, round(float(rr), 2), trig.score,
                          trig.strategy, 0, list(trig.reasons) + [f"Confirmed by the next candle ({ctx.index[i]:%H:%M} UTC): closed {'higher' if long else 'lower'}, "
                                                                  f"{'above' if long else 'below'} VWAP and EMA20"], trig.trail)
    return pos, rule, why


def _confirm(ctx: pd.DataFrame, trig: engine.Position, i: int, s: DeltaSettings) -> tuple[Optional[engine.Position], str]:
    """Confirmation by the candle AFTER the trigger candle (bar i confirms a trigger on bar i-1). All must hold:
      * it closes in the trade direction (bullish/bearish body) beyond the trigger candle's close;
      * its low/high never touched the trigger's stop;
      * price is still on the right side of VWAP and EMA20 (indicators agree);
      * entry (this close) is not stretched: risk to the original stop <= the ATR stop clamp, and the target still pays >= min R:R.
    Entry becomes this candle's close; the stop and target stay where the trigger put them.
    (position, why) form; _confirm_detail also returns the rule key.)"""
    pos, _rule, why = _confirm_detail(ctx, trig, i, s)
    return pos, why


def _filters(pos: engine.Position, ctx: pd.DataFrame, i: int, s: DeltaSettings, strategy: str,
             trigger_time, confirm_time) -> SignalOutcome:
    """Chop and score filters, applied to a trigger/confirmed position at bar i. Failing these is NOT a confirmation
    failure, so the outcome is 'not_tradeable' and the alert text must word it differently."""
    chop = chop_reason(ctx, i, s)
    if chop:
        return SignalOutcome("not_tradeable", strategy, pos.side, None, trigger_time, confirm_time,
                             failed_rule="chop", detail=chop, message=f"{strategy} {pos.side}: skipped, {chop}")
    f = s.strategy.flows
    snap = snapshot_at(ctx, i, f.oi_lookback_bars)
    delta, notes = flow_adjustment(pos.side, snap, f)
    mag = abs(pos.score) + delta
    if mag < s.strategy.min_score - 1e-9:
        detail = (f"score {abs(pos.score):g}{delta:+g} = {mag:g} < {s.strategy.min_score:g} ({'; '.join(notes) or 'flows'})")
        return SignalOutcome("not_tradeable", strategy, pos.side, None, trigger_time, confirm_time,
                             failed_rule="score", detail=detail, message=f"{strategy} {pos.side}: {detail}")
    pos.score = round(float(np.sign(pos.score) * mag), 2)
    pos.reasons = list(pos.reasons) + notes
    return SignalOutcome("confirmed", strategy, pos.side, pos, trigger_time, confirm_time)


def crypto_signal_detail(ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame, i: int, strategy: str,
                         s: DeltaSettings) -> list[SignalOutcome]:
    """Everything that happened for `strategy` on closed bar i, newest-decision first (see SignalOutcome).

    Usually one outcome. Two when bar i both refuses the trigger from bar i-1 AND is itself a new trigger -
    the caller must hear about both. The extra 'forming' outcome is only produced for the live (last) bar, so
    backtests pay nothing for it. crypto_signal_ex() is the legacy 2-tuple view of element 0."""
    if strategy not in CRYPTO_STRATEGIES:
        raise ValueError(f"unknown crypto strategy {strategy!r}; choose from {sorted(CRYPTO_STRATEGIES)}")
    i = i % len(ctx)
    if strategy == "trend_follow":                                 # its own checks and warm-up; imported here because trend_follow imports this module
        from strategy import trend_follow
        return trend_follow.detail(ctx, i, s)
    nothing = [SignalOutcome("none", strategy)]
    if i < 55:
        return nothing
    if not s.strategy.require_confirmation:
        pos = _trigger(ctx, pats, levels, i, strategy)
        return nothing if pos is None else [_filters(pos, ctx, i, s, strategy, ctx.index[i], None)]

    trig = _trigger(ctx, pats, levels, i - 1, strategy)
    forming: list[SignalOutcome] = []
    if i == len(ctx) - 1:                                          # live bar: a trigger here decides on the NEXT candle
        f = _trigger(ctx, pats, levels, i, strategy)
        if f is not None:
            bar = ctx.index[i] - ctx.index[i - 1]
            forming = [SignalOutcome("forming", strategy, f.side, None, ctx.index[i], None, ctx.index[i] + 2 * bar,
                                     message=f"{strategy} {f.side}: trigger candle just closed; waiting for the NEXT candle "
                                             f"to confirm before any entry", prospect=f, explain=_explain_forming(ctx, f, i, s))]
    if trig is None:
        return forming or nothing
    pos, rule, why = _confirm_detail(ctx, trig, i, s)
    if pos is None:
        return [SignalOutcome("not_confirmed", strategy, trig.side, None, ctx.index[i - 1], ctx.index[i], failed_rule=rule,
                              detail=why,
                              message=f"{strategy} {trig.side}: trigger at {ctx.index[i - 1]:%H:%M} UTC not confirmed: {why}")] + forming
    return [_filters(pos, ctx, i, s, strategy, ctx.index[i - 1], ctx.index[i])] + forming


def crypto_signal_ex(ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame, i: int, strategy: str,
                     s: DeltaSettings) -> tuple[Optional[engine.Position], Optional[str]]:
    """(position, None) if a signal fires on bar i, else (None, reason-or-None). Uses data up to bar i only.
    With strategy.require_confirmation (default) a trigger on bar i-1 only becomes a signal if bar i confirms it.
    Legacy 2-tuple view of crypto_signal_detail()[0]; unchanged for the app, the paper runner and the backtest."""
    o = crypto_signal_detail(ctx, pats, levels, i, strategy, s)[0]
    return o.position, (o.message or None)


def crypto_signal(ctx, pats, levels, i, strategy, s) -> Optional[engine.Position]:
    return crypto_signal_ex(ctx, pats, levels, i, strategy, s)[0]
