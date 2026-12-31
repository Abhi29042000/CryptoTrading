"""`trend_follow`: a trend-following strategy for the BTC perpetual (entry candle 15m, trend filter 4h).

LONG needs ALL of these on the latest CLOSED candle (SHORT is the exact mirror):
  htf          4h close > 4h EMA200 (HTF values are shifted so a still-forming 4h candle is never used)
  adx          ADX > adx_min
  cross        EMA7 crossed above EMA21 within the last K bars (K = signal_window; 0 = this bar) and is still above it
  close_vs_ema the close is above both EMAs
  supertrend   Supertrend is up
  macd         MACD line > signal, histogram > 0 and rising
  volume       volume > vol_mult x volume SMA20
  extension    |close - EMA21| <= max_ext_atr x ATR
  rsi          RSI < rsi_long_max   (short: RSI > rsi_short_min)
  candle       optional candle-quality filter (off by default)

This strategy has its OWN validation. The next-candle confirmation rules and the chop / score filters that the other
strategies go through do not apply to it (see crypto_engine.crypto_signal_detail, which hands trend_follow to `detail()`).

Stages (same model as the other strategies):
  none           no EMA cross inside the window
  forming        a cross happened, some checks fail, and the window still has bars left
  not_confirmed  the window ran out (or the cross reversed) with a check still failing; failed_rule names it
  confirmed      every enabled check passes on this bar and this cross has not signalled before -> a Position

Everything is a pure function of candles up to and including bar i, so the backtest, the live worker and the paper
catch-up give the same answer for the same candles. The entry is the NEXT candle's open (the simulator does that);
the Position's entry is the signal candle's close, a reference used for sizing and the stop.

No order code lives here and none may be added: tests/test_trend_follow_safety.py enforces it.
"""
from __future__ import annotations

import dataclasses
import weakref
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from analysis import indicators as ind
from analysis import trend_indicators as ti
from data.delta_settings import DeltaSettings, TrendFollow
from strategy import engine
from strategy.crypto_engine import SignalOutcome

NAME = "trend_follow"
SCORE = 4.0                                    # constant: this strategy has no score filter of its own
CHECKS = ("htf", "adx", "close_vs_ema", "supertrend", "macd", "volume", "extension", "rsi", "candle")
_SWITCH = {"htf": "use_htf", "adx": "use_adx", "supertrend": "use_supertrend", "macd": "use_macd", "volume": "use_volume",
           "extension": "use_extension", "rsi": "use_rsi", "candle": "use_candle"}      # close_vs_ema belongs to the trigger: always on
RAW = ("ema_f", "ema_s", "atr", "rsi", "adx", "st_line", "st_dir", "macd", "macd_signal", "macd_hist", "vol_sma", "htf_close", "htf_ema")
OHLCV = ["open", "high", "low", "close", "volume"]


def enabled_checks(cfg: TrendFollow) -> tuple[str, ...]:
    return tuple(c for c in CHECKS if c == "close_vs_ema" or getattr(cfg, _SWITCH[c]))


def bars_needed(cfg: TrendFollow, bar_seconds: int, htf_seconds: int) -> int:
    """Entry-timeframe candles needed before every indicator (the 4h EMA200 above all) is valid, plus one 4h candle of slack."""
    per = htf_seconds // bar_seconds
    return (cfg.htf_warmup_bars + 1) * per


# ------------------------------------------------------------------------------------------ indicators -> frame
def build_frame(df: pd.DataFrame, cfg: TrendFollow, htf_seconds: int, bar_seconds: Optional[int] = None) -> pd.DataFrame:
    """Raw indicator columns for every candle (warm-up rows are NaN), then the per-condition boolean columns."""
    bs = bar_seconds or ti.bar_seconds_of(df.index)
    f = df[OHLCV].copy()
    f.attrs = {}                                   # ctx.attrs can hold Series/DataFrames (other strategies' caches); pandas compares attrs in concat and would crash
    f["ema_f"] = ti.valid_after(ind.ema(f.close, cfg.ema_fast), cfg.ema_fast - 1)
    f["ema_s"] = ti.valid_after(ind.ema(f.close, cfg.ema_slow), cfg.ema_slow - 1)
    f["atr"] = ti.valid_after(ind.atr(f, cfg.atr_period), cfg.atr_period - 1)
    f["rsi"] = ti.valid_after(ind.rsi(f.close, cfg.rsi_period), cfg.rsi_period)
    f["adx"] = ti.valid_after(ind.adx(f, cfg.adx_period), 2 * cfg.adx_period)
    st = ti.supertrend(f, cfg.st_period, cfg.st_mult)
    f["st_line"], f["st_dir"], f["st_flip"] = st.st_line, st.st_dir, st.st_flip
    m = ti.macd(f.close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    f["macd"], f["macd_signal"], f["macd_hist"] = m.macd, m.macd_signal, m.macd_hist
    f["vol_sma"] = ti.sma(f.volume, cfg.vol_sma)
    htf = ti.resample_complete(f[OHLCV], htf_seconds, bs)
    hema = ti.valid_after(htf.close.ewm(span=cfg.htf_ema, adjust=False).mean(), cfg.htf_warmup_bars - 1)
    al = ti.align_htf(pd.DataFrame({"htf_close": htf.close, "htf_ema": hema}), f.index, htf_seconds)
    f["htf_close"], f["htf_ema"] = al.htf_close, al.htf_ema
    return add_conditions(f, cfg)


def _since(event: np.ndarray) -> np.ndarray:
    """Bars since the last True in `event` (0 on the event bar itself); NaN before the first one."""
    pos = np.arange(len(event))
    last = np.maximum.accumulate(np.where(event, pos, -1))
    return np.where(last >= 0, pos - last, np.nan)


def add_conditions(f: pd.DataFrame, cfg: TrendFollow) -> pd.DataFrame:
    """Adds, for side X in {L, S}: X_age, X_hold, X_cross, X_<each check>, X_ok, X_signal, X_prior, X_blocked_by; plus `warm`.
    The check columns hold the plain truth of each check (a switched-off check is still computed, so you can see it); only
    X_ok / X_blocked_by apply the switches. Every comparison with a NaN is False, so a warm-up row can never pass."""
    f = f.copy()
    n = len(f)
    num = lambda c: f[c].to_numpy(dtype=float)
    f["warm"] = np.logical_and.reduce([np.isfinite(num(c)) for c in RAW])          # every indicator valid, whatever is switched on
    close, op, hi, lo = num("close"), num("open"), num("high"), num("low")
    ef, es = num("ema_f"), num("ema_s")
    pf, ps = np.r_[np.nan, ef[:-1]], np.r_[np.nan, es[:-1]]
    events = {"L": (pf <= ps) & (ef > es), "S": (pf >= ps) & (ef < es)}              # NaN compares False
    hold = {"L": ef > es, "S": ef < es}
    rng = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        body_ok = np.abs(close - op) >= cfg.candle_body_min * rng
        pos_in_range = (close - lo) / rng                                             # 1.0 = closed on the high
        common = {"adx": num("adx") > cfg.adx_min, "volume": num("volume") > cfg.vol_mult * num("vol_sma"),
                  "extension": np.abs(close - es) <= cfg.max_ext_atr * num("atr")}
    hist, hprev = num("macd_hist"), np.r_[np.nan, num("macd_hist")[:-1]]
    side_checks = {
        "L": {"htf": num("htf_close") > num("htf_ema"), "close_vs_ema": (close > ef) & (close > es), "supertrend": num("st_dir") == 1,
              "macd": (num("macd") > num("macd_signal")) & (hist > 0) & (hist > hprev), "rsi": num("rsi") < cfg.rsi_long_max,
              "candle": (rng > 0) & body_ok & (pos_in_range >= 1 - cfg.candle_zone)},
        "S": {"htf": num("htf_close") < num("htf_ema"), "close_vs_ema": (close < ef) & (close < es), "supertrend": num("st_dir") == -1,
              "macd": (num("macd") < num("macd_signal")) & (hist < 0) & (hist < hprev), "rsi": num("rsi") > cfg.rsi_short_min,
              "candle": (rng > 0) & body_ok & (pos_in_range <= cfg.candle_zone)}}
    warm = f["warm"].to_numpy()
    on = enabled_checks(cfg)
    for side in ("L", "S"):
        age = _since(events[side])
        cross = np.isfinite(age) & (age <= cfg.signal_window) & hold[side]
        f[f"{side}_age"], f[f"{side}_hold"], f[f"{side}_cross"] = age, hold[side], cross
        conds = {**common, **side_checks[side]}
        for name in CHECKS:
            f[f"{side}_{name}"] = conds[name]
        ok = warm & cross
        for name in on:
            ok = ok & conds[name]
        cid = np.cumsum(events[side])
        okc = pd.Series(ok.astype(int), index=f.index)
        prior = (okc.groupby(cid).cumsum() - okc).to_numpy()                          # earlier OK bars under the same cross
        f[f"{side}_ok"], f[f"{side}_prior"] = ok, prior
        f[f"{side}_signal"] = ok & (prior == 0)
        why = np.full(n, "", dtype=object)                                            # first reason this bar did not signal
        for name in reversed(on):
            why[~conds[name]] = name
        why[~cross] = "no_cross"
        why[~warm] = "warmup"
        why[ok & (prior > 0)] = "already_signalled"
        why[ok & (prior == 0)] = ""
        f[f"{side}_blocked_by"] = why
    return f


# ------------------------------------------------------------------------------------------ the decision
@dataclass(frozen=True)
class Decision:
    stage: str                                 # none | forming | not_confirmed | confirmed
    side: str = ""                             # "LONG" | "SHORT"
    key: str = ""                              # "L" | "S"
    age: int = 0                               # bars since the EMA cross
    failed: tuple[str, ...] = ()               # enabled checks that fail on this bar, in CHECKS order
    rule: str = ""                             # failed_rule for not_confirmed: first failing check, or "cross" if it reversed


def decide(f: pd.DataFrame, i: int, cfg: TrendFollow) -> Decision:
    """What the strategy says on closed bar i. Reads only precomputed columns of rows <= i."""
    if not bool(f["warm"].iloc[i]):
        return Decision("none")
    on = enabled_checks(cfg)
    row = f.iloc[i]
    for key, side in (("L", "LONG"), ("S", "SHORT")):                    # a confirmed signal outranks the other side's expiring window
        if bool(row[f"{key}_cross"]) and bool(row[f"{key}_signal"]):
            return Decision("confirmed", side, key, int(row[f"{key}_age"]))
    for key, side in (("L", "LONG"), ("S", "SHORT")):
        if bool(row[f"{key}_cross"]):
            age = int(row[f"{key}_age"])
            if bool(row[f"{key}_signal"]):
                return Decision("confirmed", side, key, age)
            if int(row[f"{key}_prior"]) > 0:
                continue                                                              # this cross already produced its signal
            failed = tuple(c for c in on if not bool(row[f"{key}_{c}"]))
            if age < cfg.signal_window:
                return Decision("forming", side, key, age, failed)
            return Decision("not_confirmed", side, key, age, failed, failed[0] if failed else "cross")
        if i > 0 and bool(f[f"{key}_cross"].iloc[i - 1]) and not bool(row[f"{key}_hold"]):
            prev = f.iloc[i - 1]
            if int(prev[f"{key}_prior"]) + int(bool(prev[f"{key}_ok"])) == 0:           # it never signalled before reversing
                return Decision("not_confirmed", side, key, int(prev[f"{key}_age"]) + 1, (), "cross")      # age as of bar i
    return Decision("none")


# ------------------------------------------------------------------------------------------ stop and position
def initial_stop(side: str, entry: float, st_line: float, atr: float, cfg: TrendFollow) -> float:
    """The tighter of the Supertrend line and entry -/+ sl_atr_mult x ATR, never closer than min_stop_atr x ATR."""
    if side == "LONG":
        stop = max(st_line, entry - cfg.sl_atr_mult * atr)
        return min(stop, entry - cfg.min_stop_atr * atr)
    stop = min(st_line, entry + cfg.sl_atr_mult * atr)
    return max(stop, entry + cfg.min_stop_atr * atr)


def _n(x: float) -> str:
    return f"{x:,.1f}"


def check_texts(f: pd.DataFrame, i: int, key: str, cfg: TrendFollow) -> dict[str, tuple[bool, str]]:
    """{check: (passed, plain-English text with the numbers)} for the ENABLED checks on bar i."""
    r, L = f.iloc[i], key == "L"
    up = "above" if L else "below"
    flips = ""
    if cfg.st_flip_lookback > 0:
        lo = max(0, i - cfg.st_flip_lookback + 1)
        fl = f["st_flip"].iloc[lo:i + 1]
        hit = fl[fl != 0]
        if len(hit):
            flips = f", flipped {i - f.index.get_loc(hit.index[-1])} bar(s) ago"
    texts = {
        "htf": f"4h close {_n(r.htf_close)} {up} 4h EMA{cfg.htf_ema} {_n(r.htf_ema)}",
        "adx": f"ADX {r.adx:.1f} (needs > {cfg.adx_min:g})",
        "close_vs_ema": f"close {_n(r.close)} {up} EMA{cfg.ema_fast} {_n(r.ema_f)} and EMA{cfg.ema_slow} {_n(r.ema_s)}",
        "supertrend": f"Supertrend {'up' if L else 'down'} at {_n(r.st_line)}{flips}",
        "macd": (f"MACD {r.macd:,.1f} {'>' if L else '<'} signal {r.macd_signal:,.1f}, histogram {r.macd_hist:,.1f} "
                 f"({'positive' if L else 'negative'}, {'rising' if L else 'falling'})"),
        "volume": f"volume {r.volume / r.vol_sma:.2f}x the {cfg.vol_sma}-bar average (needs > {cfg.vol_mult:g}x)",
        "extension": f"{abs(r.close - r.ema_s) / r.atr:.2f} ATR from EMA{cfg.ema_slow} (max {cfg.max_ext_atr:g})",
        "rsi": f"RSI {r.rsi:.1f} (needs {'<' if L else '>'} {cfg.rsi_long_max if L else cfg.rsi_short_min:g})",
        "candle": f"candle body {abs(r.close - r.open) / (r.high - r.low) * 100 if r.high > r.low else 0:.0f}% of range, "
                  f"closed in the {'top' if L else 'bottom'} {cfg.candle_zone * 100:.0f}%",
    }
    return {c: (bool(r[f"{key}_{c}"]), texts[c]) for c in enabled_checks(cfg)}


def make_position(f: pd.DataFrame, i: int, d: Decision, cfg: TrendFollow, when: pd.Timestamp) -> engine.Position:
    r = f.iloc[i]
    entry = float(r.close)
    stop = initial_stop(d.side, entry, float(r.st_line), float(r.atr), cfg)
    risk = abs(entry - stop)
    sgn = 1 if d.side == "LONG" else -1
    tp1, tp2 = entry + sgn * cfg.tp_r_multiple * risk, entry + sgn * cfg.max_target_r * risk
    texts = check_texts(f, i, d.key, cfg)
    reasons = [f"EMA{cfg.ema_fast} crossed {'above' if d.key == 'L' else 'below'} EMA{cfg.ema_slow} "
               f"{'on this bar' if d.age == 0 else f'{d.age} bar(s) ago'}"]
    reasons += [texts[c][1] for c in CHECKS if c in texts]
    reasons.append(f"Stop {_n(stop)} = tighter of Supertrend {_n(float(r.st_line))} and {cfg.sl_atr_mult:g} ATR "
                   f"({_n(entry - sgn * cfg.sl_atr_mult * float(r.atr))}), at least {cfg.min_stop_atr:g} ATR away")
    exits = ["stop hit"] + (["Supertrend flips against the trade"] if cfg.exit_on_st_flip else []) \
        + ([f"EMA{cfg.ema_fast}/EMA{cfg.ema_slow} cross back"] if cfg.exit_on_ema_cross else [])
    reasons.append(("Trailing stop follows the Supertrend line (tightens only). " if cfg.trail_supertrend else "")
                   + "Exits on: " + ", ".join(exits) + f". No fixed target (first level {cfg.tp_r_multiple:g}R"
                   + (f", {cfg.tp_partial_pct * 100:.0f}% taken there" if cfg.partial_tp else ", not taken") + ")")
    return engine.Position(d.side, when, entry, float(stop), float(tp1), float(tp2), float(cfg.tp_r_multiple), sgn * SCORE, NAME, 0, reasons)


# ------------------------------------------------------------------------------------------ settings overrides
def effective_settings(s: DeltaSettings) -> DeltaSettings:
    """Settings with this strategy's risk numbers applied. min(): a strategy can only be stricter than the global caps."""
    tf, r = s.trend_follow, s.risk
    return dataclasses.replace(s, risk=dataclasses.replace(
        r, risk_per_trade_pct=min(tf.risk_per_trade_pct, r.risk_per_trade_pct), max_leverage=min(tf.max_leverage, r.max_leverage)))


def effective_leverage(s: DeltaSettings, requested: float) -> float:
    return min(float(requested), s.trend_follow.max_leverage, s.risk.max_leverage)


# ------------------------------------------------------------------------------------------ engine entry point
_CACHE: dict[int, tuple] = {}                  # id(ctx) -> (weakref to ctx, key, frame); NOT ctx.attrs: pandas deep-copies and compares attrs


def frame_for(ctx: pd.DataFrame, s: DeltaSettings) -> pd.DataFrame:
    """The indicator frame for this candle history, computed once per ctx object (the worker / backtest build ctx once)."""
    cfg = s.trend_follow
    htf_s = s.resolution_seconds(cfg.htf_timeframe)
    key = (cfg, htf_s, len(ctx), ctx.index[-1] if len(ctx) else None)
    hit = _CACHE.get(id(ctx))
    if hit is not None and hit[0]() is ctx and hit[1] == key:
        return hit[2]
    frame = build_frame(ctx, cfg, htf_s)
    for k in [k for k, v in _CACHE.items() if v[0]() is None]:                 # drop entries whose ctx is gone
        del _CACHE[k]
    while len(_CACHE) >= 4:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[id(ctx)] = (weakref.ref(ctx), key, frame)
    return frame


def detail(ctx: pd.DataFrame, i: int, s: DeltaSettings) -> list[SignalOutcome]:
    """crypto_signal_detail() for trend_follow: one outcome for closed bar i (uses candles <= i only)."""
    cfg = s.trend_follow
    i = i % len(ctx)
    if len(ctx) < 3:
        return [SignalOutcome("none", NAME)]
    f = frame_for(ctx, s)
    d = decide(f, i, cfg)
    if d.stage == "none":
        return [SignalOutcome("none", NAME)]
    bar = ctx.index[1] - ctx.index[0]
    trig = ctx.index[i - d.age] if d.age <= i else ctx.index[i]
    texts = check_texts(f, i, d.key, cfg) if f["warm"].iloc[i] else {}
    explain = {"kind": NAME, "side": d.side, "age": d.age, "window": cfg.signal_window, "bars_left": max(0, cfg.signal_window - d.age),
               "cross_time": trig, "checks": [(c, ok, t) for c, (ok, t) in texts.items()]}
    if d.stage == "confirmed":
        pos = make_position(f, i, d, cfg, ctx.index[i])
        return [SignalOutcome("confirmed", NAME, d.side, pos, trig, ctx.index[i], explain=explain)]
    if d.stage == "forming":
        pend = ", ".join(d.failed)
        return [SignalOutcome("forming", NAME, d.side, None, trig, None, ctx.index[i] + 2 * bar,
                              message=f"{NAME} {d.side}: EMA cross {d.age} bar(s) ago; still waiting for: {pend}", explain=explain)]
    if d.rule == "cross":
        detail_txt = f"EMA{cfg.ema_fast} crossed back before every check agreed"
    else:
        detail_txt = "; ".join(texts[c][1] if c in texts else c for c in d.failed)
        detail_txt = f"{d.failed[0]} failed" + (f" ({detail_txt})" if detail_txt else "")
    return [SignalOutcome("not_confirmed", NAME, d.side, None, trig, ctx.index[i], failed_rule=d.rule, detail=detail_txt,
                          message=f"{NAME} {d.side}: not confirmed: {detail_txt}", explain=explain)]
