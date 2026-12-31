"""Exit rules for `trend_follow`: a trailing stop that follows the Supertrend line, plus indicator exits.

Everything is built from the indicator frame (strategy.trend_follow.build_frame) and is CAUSAL:
  * the stop in force during candle b was computed from the Supertrend value at the close of candle b-1;
  * an exit condition seen at the close of candle b closes the trade at the OPEN of candle b+1 (the simulator does that);
  * the stop only ever tightens.
The same arrays feed the backtest and the paper journal, so both simulate the same trade. No order code here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.delta_settings import TrendFollow
from strategy.crypto_sim import DynamicExits


def exit_arrays(f: pd.DataFrame, signal_pos: int, side: str, initial_stop: float, cfg: TrendFollow,
                n_candles: int | None = None) -> DynamicExits:
    """Stop path and exit flags for a trade signalled on row `signal_pos` of the indicator frame `f`.

    The candles the simulator receives are f.iloc[signal_pos + 1 : signal_pos + 1 + L]; candle j of those is frame row
    e + j with e = signal_pos + 1 (j = 0 is the entry candle, filled at its open)."""
    e = signal_pos + 1
    L = (len(f) - e) if n_candles is None else n_candles
    if L <= 0:
        return DynamicExits(np.array([], float), np.array([], object), cfg.max_bars_in_trade, cfg.tp_partial_pct if cfg.partial_tp else 0.0)
    rows = np.arange(e, e + L)
    long = side == "LONG"
    want = 1.0 if long else -1.0

    path = np.full(L, float(initial_stop))
    if cfg.trail_supertrend and L > 1:
        prev = rows[1:] - 1                                          # the stop for candle b is set from the close of candle b-1
        line = f["st_line"].to_numpy(dtype=float)[prev]
        dirn = f["st_dir"].to_numpy(dtype=float)[prev]
        usable = np.isfinite(line) & (dirn == want)                  # a Supertrend that already flipped is the exit rule's business
        if long:
            cand = np.where(usable, line, -np.inf)
            path[1:] = np.maximum(float(initial_stop), np.maximum.accumulate(cand))
        else:
            cand = np.where(usable, line, np.inf)
            path[1:] = np.minimum(float(initial_stop), np.minimum.accumulate(cand))

    flags = np.full(L, "", dtype=object)
    ef, es = f["ema_f"].to_numpy(dtype=float), f["ema_s"].to_numpy(dtype=float)
    if cfg.exit_on_ema_cross:
        pf, ps = ef[rows - 1], es[rows - 1]
        cross_back = (pf >= ps) & (ef[rows] < es[rows]) if long else (pf <= ps) & (ef[rows] > es[rows])
        flags[cross_back] = "EMA_X"
    if cfg.exit_on_st_flip:                                          # written last so a Supertrend flip wins when both happen
        flips = f["st_flip"].to_numpy(dtype=float)[rows]
        flags[flips == -want] = "ST_FLIP"
    return DynamicExits(path, flags, int(cfg.max_bars_in_trade), float(cfg.tp_partial_pct) if cfg.partial_tp else 0.0)
