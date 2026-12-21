"""Turns raw analysis (patterns + S/R + trend + options + flows) into concrete LONG / SHORT trade plans."""
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd
import config
from analysis.indicators import atr, ema, rsi, vwap, trend
from analysis.levels import nearest

STRATEGIES = {
    "confluence": "Weighted score of pattern + S/R + trend + RSI + VWAP + options + FII/DII",
    "reversal": "Reversal candle (hammer/engulfing/star...) printed AT a support/resistance level",
    "trend_pullback": "Trade with the EMA trend after a pullback to EMA20/support, confirmed by a candle",
    "breakout": "Strong-body close through S/R with above-average volume",
}


@dataclass
class Position:
    side: str                    # "LONG" | "SHORT"
    time: pd.Timestamp
    entry: float
    sl: float
    tp1: float
    tp2: float
    rr: float
    score: float
    strategy: str
    qty: int = 0
    reasons: list = field(default_factory=list)

    def asdict(self):
        return asdict(self)


def _size(entry, sl, capital, lot=1):
    risk_amt = capital * config.RISK_PER_TRADE_PCT / 100
    per_unit = abs(entry - sl)
    if per_unit <= 0:
        return 0
    return int(risk_amt // per_unit // lot) * lot


def build_context(df: pd.DataFrame, atr_clamp: tuple[float, float] | None = None, min_rr: float | None = None) -> pd.DataFrame:
    """Pre-computes indicator columns once so signal generation / backtest stays fast.
    atr_clamp: (min, max) stop distance in ATRs (default NSE 0.7-2.5; crypto passes its own). min_rr overrides config.MIN_RR."""
    d = df.copy()
    d.attrs["atr_clamp"] = tuple(atr_clamp) if atr_clamp else (0.7, 2.5)
    d.attrs["min_rr"] = config.MIN_RR if min_rr is None else min_rr
    d["atr"] = atr(d, config.ATR_PERIOD)
    d["ema20"], d["ema50"] = ema(d.close, 20), ema(d.close, 50)
    d["rsi"] = rsi(d.close)
    d["vwap"] = vwap(d)
    d["trend"] = trend(d)
    d["vol_ma"] = d.volume.rolling(20, min_periods=5).mean()
    return d


def _plan(side, ctx, i, levels, score, strategy, reasons, capital, lot):
    row = ctx.iloc[i]
    a = row.atr
    entry = row.close
    clamp_lo, clamp_hi = ctx.attrs.get("atr_clamp", (0.7, 2.5))
    sup, res = nearest(levels, entry) if levels is not None and len(levels) else (None, None)
    if side == "LONG":
        swing = ctx.low.iloc[max(0, i - 2): i + 1].min()
        sl = min(swing, sup if sup is not None and sup < entry else swing) - 0.25 * a
        risk = np.clip(entry - sl, clamp_lo * a, clamp_hi * a)
        sl = entry - risk
        tp1 = res if (res is not None and res - entry >= 1.0 * risk) else entry + 1.5 * risk
        tp2 = max(entry + 3 * risk, tp1 + 0.5 * risk)
    else:
        swing = ctx.high.iloc[max(0, i - 2): i + 1].max()
        sl = max(swing, res if res is not None and res > entry else swing) + 0.25 * a
        risk = np.clip(sl - entry, clamp_lo * a, clamp_hi * a)
        sl = entry + risk
        tp1 = sup if (sup is not None and entry - sup >= 1.0 * risk) else entry - 1.5 * risk
        tp2 = min(entry - 3 * risk, tp1 - 0.5 * risk)
    rr = abs(tp1 - entry) / risk
    if rr < ctx.attrs.get("min_rr", config.MIN_RR) - 1e-9:
        return None
    return Position(side, ctx.index[i], float(entry), float(sl), float(tp1), float(tp2), round(float(rr), 2),
                    round(float(score), 2), strategy, _size(entry, sl, capital, lot), reasons)


def generate_signal(ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame, i: int = -1,
                    strategy="confluence", opt_bias=0.0, flow_bias=0.0, opt_notes=None, flow_notes=None,
                    capital=config.DEFAULT_CAPITAL, lot=1) -> Position | None:
    n = len(ctx)
    i = i % n
    if i < 55:
        return None
    r, p = ctx.iloc[i], pats.iloc[i]
    a = r.atr
    sup, res = nearest(levels, r.close) if levels is not None and len(levels) else (None, None)
    near_sup = sup is not None and abs(r.low - sup) <= 0.6 * a or (sup is not None and abs(r.close - sup) <= 0.6 * a)
    near_res = res is not None and abs(r.high - res) <= 0.6 * a or (res is not None and abs(r.close - res) <= 0.6 * a)
    reasons = []
    pat_names = p["names"]

    if strategy == "reversal":
        if p.bias > 0 and p.strength >= 2 and near_sup:
            return _plan("LONG", ctx, i, levels, 3 + p.strength, strategy,
                         [f"{pat_names} at support {sup:.1f}"], capital, lot)
        if p.bias < 0 and p.strength >= 2 and near_res:
            return _plan("SHORT", ctx, i, levels, -(3 + p.strength), strategy,
                         [f"{pat_names} at resistance {res:.1f}"], capital, lot)
        return None

    if strategy == "trend_pullback":
        pulled_back_long = r.trend > 0 and r.low <= r.ema20 + 0.2 * a and r.close > r.ema20 and r.rsi < 60
        pulled_back_short = r.trend < 0 and r.high >= r.ema20 - 0.2 * a and r.close < r.ema20 and r.rsi > 40
        if pulled_back_long and p.bias > 0:
            return _plan("LONG", ctx, i, levels, 3 + p.strength, strategy,
                         [f"Uptrend pullback to EMA20, {pat_names}"], capital, lot)
        if pulled_back_short and p.bias < 0:
            return _plan("SHORT", ctx, i, levels, -(3 + p.strength), strategy,
                         [f"Downtrend pullback to EMA20, {pat_names}"], capital, lot)
        return None

    if strategy == "breakout":
        body = abs(r.close - r.open)
        strong = body >= 1.0 * a and r.volume > 1.2 * r.vol_ma
        prev_close = ctx.close.iloc[i - 1]
        for lv in levels.level if len(levels) else []:
            if prev_close <= lv < r.close - 0.2 * a and strong:
                return _plan("LONG", ctx, i, levels, 4, strategy, [f"Breakout above {lv:.1f} on volume"], capital, lot)
            if prev_close >= lv > r.close + 0.2 * a and strong:
                return _plan("SHORT", ctx, i, levels, -4, strategy, [f"Breakdown below {lv:.1f} on volume"], capital, lot)
        return None

    # ---------------- confluence scoring ----------------
    score = 0.0
    if p.bias != 0:
        w = p.bias * (0.5 + 0.5 * p.strength)       # strength 1..3 -> 1.0 .. 2.0
        score += w; reasons.append(f"Pattern: {pat_names} ({'+' if p.bias > 0 else ''}{w:.1f})")
        if p.bias > 0 and near_sup: score += 1.5; reasons.append(f"At support {sup:.1f} (+1.5)")
        if p.bias < 0 and near_res: score -= 1.5; reasons.append(f"At resistance {res:.1f} (-1.5)")
    if r.trend != 0:
        score += 0.75 * r.trend; reasons.append(f"EMA trend {'up' if r.trend > 0 else 'down'} ({0.75 * r.trend:+.2f})")
    if r.close > r.vwap: score += 0.5; reasons.append("Above VWAP (+0.5)")
    else: score -= 0.5; reasons.append("Below VWAP (-0.5)")
    if r.rsi < 35: score += 0.5; reasons.append(f"RSI oversold {r.rsi:.0f} (+0.5)")
    if r.rsi > 65: score -= 0.5; reasons.append(f"RSI overbought {r.rsi:.0f} (-0.5)")
    if opt_bias:
        score += 0.7 * opt_bias; reasons += [f"Options: {x}" for x in (opt_notes or [])[:3]]
        reasons.append(f"Options bias {opt_bias:+.1f} x0.7")
    if flow_bias:
        score += 0.5 * flow_bias; reasons += [f"Flows: {x}" for x in (flow_notes or [])[:2]]
        reasons.append(f"FII/DII bias {flow_bias:+.1f} x0.5")

    # require an actual trigger candle: confluence on its own (e.g. trend+VWAP) must not fire trades
    if p.bias == 0 or np.sign(score) != p.bias:
        return None
    if score >= config.MIN_SCORE:
        return _plan("LONG", ctx, i, levels, score, strategy, reasons, capital, lot)
    if score <= -config.MIN_SCORE:
        return _plan("SHORT", ctx, i, levels, score, strategy, reasons, capital, lot)
    return None
