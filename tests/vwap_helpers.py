"""Hand-built intraday scenarios for the VWAP strategy tests (5-minute bars, IST session starting 09:15)."""
from __future__ import annotations

import pandas as pd

from analysis.indicators import vwap
from analysis.patterns import detect_patterns
from strategy.engine import build_context, generate_signal

NO_LEVELS = pd.DataFrame(columns=["level", "touches", "kind", "strength"])
BASE = 100.0


def B(o, c, v=1000, hp=0.05, lp=0.05):
    """One bar (open, high, low, close, volume) from open/close with wick padding."""
    return (o, max(o, c) + hp, min(o, c) - lp, c, v)


def mirror(bars):
    """Reflect prices around 200 - turns every LONG scenario into the matching SHORT one (volume unchanged)."""
    return [(200 - o, 200 - l, 200 - h, 200 - c, v) for o, h, l, c, v in bars]


def quiet_day():
    """A flat, low-volatility previous session (75 bars) so indicators are warmed up (the engine needs 55+ bars)."""
    return [B(BASE - 0.1, BASE + 0.1, hp=0.1, lp=0.1) if k % 2 == 0 else B(BASE + 0.1, BASE - 0.1, hp=0.1, lp=0.1) for k in range(75)]


def frame(day1, day2, start2="09:15", date1="2026-03-02", date2="2026-03-03", freq="5min"):
    i1 = pd.date_range(f"{date1} 09:15", periods=len(day1), freq=freq)
    i2 = pd.date_range(f"{date2} {start2}", periods=len(day2), freq=freq)
    return pd.DataFrame(list(day1) + list(day2), columns=["open", "high", "low", "close", "volume"], index=i1.append(i2))


def build(day2, start2="09:15", day1=None):
    df = frame(day1 or quiet_day(), day2, start2)
    return df, build_context(df), detect_patterns(df)


def signals(day2, strategy, start2="09:15", day1=None, **kw):
    """{bar offset within day 2: Position} for every bar that signals."""
    df, ctx, pats = build(day2, start2, day1)
    n1 = len(day1 or quiet_day())
    out = {}
    for k in range(len(day2)):
        pos = generate_signal(ctx, pats, NO_LEVELS, i=n1 + k, strategy=strategy, **kw)
        if pos:
            out[k] = pos
    return out


# ------------------------------------------------------------------ scenarios (all LONG; use mirror() for SHORT)
def orb_breakout(vol=2500):
    """OR 09:15-09:30 spans ~99.9-100.4; three quiet bars inside it; a strong bar closes 100.9 at index 6."""
    day = [B(100.0, 100.2), B(100.2, 100.1), B(100.1, 100.3),
           B(100.3, 100.2), B(100.2, 100.25), B(100.25, 100.2),
           B(100.2, 100.9, v=vol)]
    return day


def rising_then_dip(rise_bars=16, step=0.25, dip=0.5, vol=1000):
    """Steady rise (VWAP lags below price), a dip until the low reaches VWAP, then a green rejection bar.
    Returns (bars, trigger_index)."""
    bars, px = [], BASE
    for _ in range(rise_bars):
        bars.append(B(px, px + step, v=vol))
        px += step
    while True:
        df = frame(quiet_day(), bars)
        vw = vwap(df).iloc[-1]
        if px - dip - 0.05 <= vw + 0.05:                  # next dip bar's low would reach VWAP: stop dipping
            break
        bars.append(B(px, px - dip, v=vol))
        px -= dip
    df = frame(quiet_day(), bars)
    vw = vwap(df).iloc[-1]
    # rejection bar: dips to VWAP, closes back above it
    bars.append((px, px + 0.5, vw, px + 0.4, vol))
    return bars, len(bars) - 1


def falling_then_reclaim(fall_bars=6, step=0.4, vol_reclaim=2000):
    """Closes sink below VWAP for several bars, then one big green bar closes back above it."""
    bars, px = [], BASE
    for _ in range(fall_bars):
        bars.append(B(px, px - step))
        px -= step
    df = frame(quiet_day(), bars)
    vw = vwap(df).iloc[-1]
    bars.append((px, vw + 0.5, px - 0.05, vw + 0.3, vol_reclaim))
    return bars, len(bars) - 1


def wave(n, amp, period, base=BASE):
    import math
    bars, prev = [], base
    for k in range(n):
        c = base + amp * math.sin(2 * math.pi * (k + 1) / period)
        bars.append(B(prev, c))
        prev = c
    return bars


def reversion_flush():
    """Range-bound wave (VWAP flat), a sharp 3-point flush through the lower 2-sigma band, then a green bar back inside.
    Returns (bars, trigger_index)."""
    day = wave(40, 1.5, 20)
    day += [B(100, 98.2), B(98.2, 97.0, lp=0.1), (97.0, 97.8, 96.4, 97.7, 1500)]
    return day, len(day) - 1


def zigzag(n, hi=100.4, lo=99.6):
    """Closes alternate either side of VWAP, i.e. one VWAP cross per bar."""
    bars, prev = [], BASE
    for k in range(n):
        c = hi if k % 2 == 0 else lo
        bars.append(B(prev, c))
        prev = c
    return bars


def orb_with_chop(m):
    """Opening range, then m bars that flip across VWAP (inside the range), then the volume breakout."""
    day = [B(100.0, 100.2), B(100.2, 100.1), B(100.1, 100.3)]
    prev = 100.3
    for k in range(m):
        c = 100.15 if k % 2 == 0 else 100.25
        day.append(B(prev, c))
        prev = c
    day.append(B(prev, 100.9, v=2500))
    return day, len(day) - 1


def orb_three_breakouts():
    """Wide opening range (orh ~100.55). Three fresh volume breakouts at bars 3, 5, 7 (and 9); price dips back
    inside the range but stays above VWAP in between, so the chop filter does not interfere before bar 7."""
    day = [B(100.0, 100.5), B(100.5, 99.9), B(99.9, 100.4), B(100.4, 100.95, v=1600)]
    for _ in range(3):
        day += [B(100.95, 100.5, v=1000), B(100.5, 100.95, v=1600)]
    return day
