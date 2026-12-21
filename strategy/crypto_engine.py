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


def crypto_signal_ex(ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame, i: int, strategy: str,
                     s: DeltaSettings) -> tuple[Optional[engine.Position], Optional[str]]:
    """(position, None) if a signal fires on bar i, else (None, reason-or-None). Uses data up to bar i only."""
    if strategy not in CRYPTO_STRATEGIES:
        raise ValueError(f"unknown crypto strategy {strategy!r}; choose from {sorted(CRYPTO_STRATEGIES)}")
    i = i % len(ctx)
    if i < 55:
        return None, None
    if not may_fire(ctx, pats, i, strategy):
        return None, None
    if strategy == "vwap_pullback":
        pos = _vwap_pullback(ctx, levels, i)
    else:
        pos = engine.generate_signal(ctx, pats, levels, i=i, strategy=strategy, capital=0, lot=1)
    if pos is None:
        return None, None
    chop = chop_reason(ctx, i, s)
    if chop:
        return None, f"{strategy} {pos.side}: skipped, {chop}"
    f = s.strategy.flows
    snap = snapshot_at(ctx, i, f.oi_lookback_bars)
    delta, notes = flow_adjustment(pos.side, snap, f)
    mag = abs(pos.score) + delta
    if mag < s.strategy.min_score - 1e-9:
        return None, f"{strategy} {pos.side}: score {abs(pos.score):g}{delta:+g} = {mag:g} < {s.strategy.min_score:g} ({'; '.join(notes) or 'flows'})"
    pos.score = round(float(np.sign(pos.score) * mag), 2)
    pos.reasons = list(pos.reasons) + notes
    return pos, None


def crypto_signal(ctx, pats, levels, i, strategy, s) -> Optional[engine.Position]:
    return crypto_signal_ex(ctx, pats, levels, i, strategy, s)[0]
