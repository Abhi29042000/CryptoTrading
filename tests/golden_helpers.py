"""Pinned settings + a deterministic snapshot of the EXISTING strategies, used to prove that adding trend_follow
changed nothing for them. Nothing here reads config values that matter: every number is pinned below, so editing
config/delta.yaml cannot break (or silently weaken) the regression test.

Regenerate the golden file ONLY on a known-good tree:  python tests/golden_helpers.py --write
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from data import synthetic
from data.delta_settings import load_settings
from strategy.backtest_crypto import run_backtest_crypto
from strategy.crypto_engine import build_crypto_context, crypto_signal_detail

GOLDEN = Path(__file__).parent / "golden" / "existing_strategies.json"
EXISTING = ("trend_pullback", "breakout", "reversal", "vwap_pullback", "momentum")


def pinned_settings():
    s = load_settings(environment="production")
    risk = dataclasses.replace(s.risk, max_leverage=3.0, default_leverage=2.0, risk_per_trade_pct=1.0, daily_loss_limit_pct=3.0,
                               max_trades_per_day=3, cooldown_after_consecutive_losses=2, cooldown_minutes=240,
                               max_concurrent_positions=1, liq_buffer_multiple=1.5, max_price_drift_pct=0.3, min_contracts=1,
                               default_capital_usd=5000.0)
    chop = dataclasses.replace(s.strategy.chop, adx_period=14, adx_min=18.0, max_vwap_crosses=6)
    strat = dataclasses.replace(s.strategy, atr_stop_clamp=(1.0, 3.0), min_rr=1.5, min_score=3.0, require_confirmation=True, chop=chop)
    bt = dataclasses.replace(s.backtest, max_bars_in_trade=96, tp1_close_fraction=0.5, slippage_bps=2.0, entry_role="taker",
                             sl_exit_role="taker", tp_exit_role="maker", entry_mode="next_open", refresh_levels_every=24)
    fees = dataclasses.replace(s.fees, taker_rate=0.0005, maker_rate=0.0002, gst_on_fees=0.18)
    return dataclasses.replace(s, risk=risk, strategy=strat, backtest=bt, fees=fees)


def frame(n: int = 2500) -> pd.DataFrame:
    """Seeded synthetic candles on a FIXED calendar. make_btc anchors its timestamps to the wall clock (end=now), which moves
    session / funding alignment and made the first version of this golden file flaky: only the index is replaced here."""
    df = synthetic.make_btc(n, freq="15min", seed=11)
    df.index = pd.date_range("2026-11-01 00:00", periods=n, freq="15min", tz="UTC")
    return df


def _variants():
    s = pinned_settings()
    loose = dataclasses.replace(s, strategy=dataclasses.replace(s.strategy, require_confirmation=False, min_score=1.0))
    return {"confirm": s, "noconfirm": loose}


def snapshot() -> dict:
    df = frame()
    out: dict = {"trades": {}, "stages": {}, "stats": {}}
    for label, s in _variants().items():
        ctx, pats = build_crypto_context(df, s), detect_patterns(df)
        cache: dict = {}
        for name in EXISTING:
            r = run_backtest_crypto(df, name, s, ctx=ctx, pats=pats, levels_cache=cache)
            t = r.trades
            out["trades"][f"{label}:{name}"] = [] if t.empty else [
                dict(signal_time=str(a.signal_time), entry_time=str(a.entry_time), exit_time=str(a.exit_time), side=a.side,
                     entry=round(float(a.entry), 4), sl=round(float(a.sl), 4), tp1=round(float(a.tp1), 4), contracts=int(a.contracts),
                     exit_reason=a.exit_reason, net_pnl=round(float(a.net_pnl), 6), R=round(float(a.R), 6)) for a in t.itertuples()]
            out["stats"][f"{label}:{name}"] = {k: (None if v != v else v) for k, v in r.stats.items() if isinstance(v, (int, float))}
        levels, li = None, -999                                             # stage sequence of every strategy, bar by bar
        for i in range(56, len(df) - 1):
            if i - li >= 24:
                levels, li = support_resistance(df.iloc[: i + 1]), i
            for name in EXISTING:
                o = crypto_signal_detail(ctx, pats, levels, i, name, s)[0]
                if o.stage != "none":
                    out["stages"].setdefault(f"{label}:{name}", []).append(
                        [i, o.stage, o.failed_rule, o.side, None if o.position is None else round(float(o.position.entry), 4)])
    return out


if __name__ == "__main__":
    snap = snapshot()
    if "--write" in sys.argv:
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(snap, indent=1, sort_keys=True), encoding="utf-8")
    print({k: len(v) for k, v in snap["trades"].items()}, {k: len(v) for k, v in snap["stages"].items()})
