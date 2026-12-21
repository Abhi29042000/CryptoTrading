"""Funding-rate and open-interest inputs for the crypto score (the BTC counterpart of FII/DII + option-chain bias).

Funding (percent per 8h, see config/delta.yaml): crowded longs pay shorts when funding is strongly positive, so an
extreme positive rate penalises LONG signals; extreme negative penalises SHORTs.
Price vs OI over the lookback:
    price up   + OI up   -> new money behind the move: confirms (breakouts especially)
    price up   + OI down -> short covering, a weak move: penalty
    price down + OI up   -> confirms shorts;   price down + OI down -> long liquidation, weak for shorts
The functions return a score DELTA applied to |score| (positive = more conviction), plus human-readable notes.
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data.delta_settings import Flows

log = logging.getLogger(__name__)
HISTORY_COLUMNS = ["time_utc", "funding_pct", "oi_btc", "oi_contracts", "mark_price", "ltp"]


@dataclass(frozen=True)
class FlowSnapshot:
    funding_pct: float | None
    oi_change_pct: float | None
    price_change_pct: float | None


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def snapshot_at(ctx: pd.DataFrame, i: int, lookback: int) -> FlowSnapshot:
    """Flow inputs for bar i from ctx columns `funding_pct`, `oi` (BTC) and `close`. Causal: bars <= i only."""
    i = i % len(ctx)
    funding = _num(ctx["funding_pct"].iloc[i]) if "funding_pct" in ctx else None
    price = None
    if i >= lookback:
        p0 = float(ctx.close.iloc[i - lookback])
        price = (float(ctx.close.iloc[i]) / p0 - 1) * 100 if p0 else None
    oi_chg = None
    if "oi" in ctx and i >= lookback:
        o0, o1 = _num(ctx["oi"].iloc[i - lookback]), _num(ctx["oi"].iloc[i])
        oi_chg = (o1 / o0 - 1) * 100 if o0 and o1 is not None else None
    return FlowSnapshot(funding, oi_chg, price)


def funding_adjustment(side: str, funding_pct: float | None, f: Flows) -> tuple[float, str | None]:
    if funding_pct is None:
        return 0.0, None
    crowd = funding_pct if side == "LONG" else -funding_pct          # >0: this side is the crowded, paying side
    if crowd >= f.funding_extreme_pct:
        return -f.funding_extreme_penalty, f"Funding {funding_pct:+.4f}%/8h is extreme against a {side} (-{f.funding_extreme_penalty:g})"
    if crowd >= f.funding_elevated_pct:
        return -f.funding_elevated_penalty, f"Funding {funding_pct:+.4f}%/8h is elevated against a {side} (-{f.funding_elevated_penalty:g})"
    return 0.0, None


def oi_adjustment(side: str, price_chg: float | None, oi_chg: float | None, f: Flows) -> tuple[float, str | None]:
    if price_chg is None or oi_chg is None:
        return 0.0, None
    move = price_chg if side == "LONG" else -price_chg                # >0: price is moving in the signal's direction
    if move < f.price_min_change_pct or abs(oi_chg) < f.oi_min_change_pct:
        return 0.0, None
    if oi_chg > 0:
        return f.oi_confirm_bonus, f"Price {price_chg:+.2f}% with OI {oi_chg:+.2f}%: new positions confirm the move (+{f.oi_confirm_bonus:g})"
    return -f.oi_weak_penalty, f"Price {price_chg:+.2f}% with OI {oi_chg:+.2f}%: positions closing, weak move (-{f.oi_weak_penalty:g})"


def flow_adjustment(side: str, snap: FlowSnapshot, f: Flows) -> tuple[float, list[str]]:
    d1, n1 = funding_adjustment(side, snap.funding_pct, f)
    d2, n2 = oi_adjustment(side, snap.price_change_pct, snap.oi_change_pct, f)
    return d1 + d2, [n for n in (n1, n2) if n]


# ------------------------------------------------------------------------------------------ history CSV
def append_history(path: Path, ticker) -> bool:
    """Append one row (funding, OI, mark, ltp) from a `delta_client.Ticker` to the history CSV. De-duplicates on the
    exchange timestamp so repeated Streamlit reruns do not write the same row. Returns True if a row was written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pd.Timestamp(ticker.exchange_time).tz_convert("UTC").isoformat()
    last = None
    if path.exists() and path.stat().st_size:
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        last = rows[-1][0] if len(rows) > 1 else None
    if last == t:
        return False
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(HISTORY_COLUMNS)
        w.writerow([t, ticker.funding_rate_pct, ticker.oi_btc, ticker.oi_contracts, ticker.mark_price, ticker.ltp])
    log.info("flows history: funding %.4f%% OI %.3f BTC -> %s", ticker.funding_rate_pct, ticker.oi_btc, path.name)
    return True


def load_history(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS[1:], index=pd.DatetimeIndex([], tz="UTC", name="time_utc"))
    df = pd.read_csv(path, parse_dates=["time_utc"])
    return df.set_index("time_utc")
