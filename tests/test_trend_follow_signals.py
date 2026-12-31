"""Stage 2 of trend_follow: the checks, the K-bar signal window, the stages, the Position, the config, and replay parity.

Tests build their own TrendFollow objects and hand-made indicator frames; nothing depends on the values in config/delta.yaml
(the few tests that read the YAML only check that the section parses).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.delta_settings import DeltaSettings, TrendFollow, load_settings, parse, parse_trend_follow
from strategy import crypto_engine as ce
from strategy import trend_follow as tf

LONG_CHECKS = ["htf", "adx", "close_vs_ema", "supertrend", "macd", "volume", "extension", "rsi"]


# ------------------------------------------------------------------------------------------ hand-made indicator frames
def base(n: int = 14, cross: int = 3) -> pd.DataFrame:
    """Every indicator column, set so a LONG signal is valid on bar `cross` (the bar EMA7 crosses above EMA21)."""
    idx = pd.date_range("2026-03-01", periods=n, freq="15min", tz="UTC", name="time")
    r = np.arange(n)
    f = pd.DataFrame(index=idx)
    f["open"], f["high"], f["low"], f["close"] = 98.0, 101.0, 97.5, 100.0
    f["volume"], f["vol_sma"] = 200.0, 100.0
    f["ema_s"], f["ema_f"] = 99.5, np.where(r < cross, 99.0, 99.8)
    f["atr"], f["rsi"], f["adx"] = 1.0, 60.0, 25.0
    f["st_line"], f["st_dir"], f["st_flip"] = 96.0, 1.0, 0.0
    f["macd_hist"], f["macd_signal"] = 0.5 + 0.1 * r, 1.0
    f["macd"] = f.macd_signal + f.macd_hist
    f["htf_close"], f["htf_ema"] = 110.0, 100.0
    return f


def mirror(f: pd.DataFrame) -> pd.DataFrame:
    """The same market upside-down: prices p -> 200 - p, so a LONG setup becomes the matching SHORT setup."""
    m = f.copy()
    for c in ("open", "close", "ema_f", "ema_s", "st_line", "htf_close", "htf_ema"):
        m[c] = 200.0 - f[c]
    m["high"], m["low"] = 200.0 - f["low"], 200.0 - f["high"]
    m["st_dir"] = -f["st_dir"]
    m["st_flip"] = -f["st_flip"]
    for c in ("macd", "macd_signal", "macd_hist"):
        m[c] = -f[c]
    m["rsi"] = 100.0 - f["rsi"]
    return m


def setrow(f: pd.DataFrame, row: int, **cols) -> pd.DataFrame:
    f = f.copy()
    for k, v in cols.items():
        f.iloc[row, f.columns.get_loc(k)] = v
    return f


def conds(f, cfg):
    return tf.add_conditions(f, cfg)


def stages(f, cfg):
    g = conds(f, cfg)
    return [tf.decide(g, i, cfg) for i in range(len(g))]


# ------------------------------------------------------------------------------------------ each check in isolation
BREAK = {   # one mutation per check, applied to the cross bar (row 3): breaks that check and nothing else
    "htf": dict(htf_close=90.0), "adx": dict(adx=15.0), "close_vs_ema": dict(close=99.6, high=101.0),
    "supertrend": dict(st_dir=-1.0), "macd": dict(macd_hist=0.1), "volume": dict(volume=100.0),
    "extension": dict(close=102.0, high=103.0), "rsi": dict(rsi=80.0), "candle": dict(high=110.0),
}


def test_all_checks_pass_long_and_short():
    for f, key, side in ((base(), "L", "LONG"), (mirror(base()), "S", "SHORT")):
        cfg = TrendFollow(signal_window=0)
        g = conds(f, cfg)
        assert g[f"{key}_signal"].iloc[3] and g[f"{key}_blocked_by"].iloc[3] == ""
        d = tf.decide(g, 3, cfg)
        assert (d.stage, d.side) == ("confirmed", side)
        assert not g[f"{key}_signal"].iloc[[0, 1, 2, 4, 5]].any()


@pytest.mark.parametrize("mirrored", [False, True], ids=["long", "short"])
@pytest.mark.parametrize("check", list(BREAK))
def test_each_check_blocks_the_signal_by_itself(check, mirrored):
    cfg = TrendFollow(signal_window=0, use_candle=(check == "candle"))
    f = setrow(base(), 3, **BREAK[check])
    key = "L"
    if mirrored:
        f, key = mirror(f), "S"
    g = conds(f, cfg)
    others = [c for c in LONG_CHECKS + ["candle"] if c != check and (c != "candle" or cfg.use_candle)]
    assert not g[f"{key}_{check}"].iloc[3], f"{check} should be False"
    assert g[[f"{key}_{c}" for c in others if c != "candle"]].iloc[3].all(), "only the broken check may be False"
    assert not g[f"{key}_signal"].iloc[3] and g[f"{key}_blocked_by"].iloc[3] == check
    d = tf.decide(g, 3, cfg)
    assert d.stage == "not_confirmed" and d.rule == check and d.failed == (check,), d


@pytest.mark.parametrize("check", [c for c in BREAK if c not in ("candle", "close_vs_ema")])    # close_vs_ema is part of the trigger
def test_a_switched_off_check_stops_blocking_but_its_column_still_shows_the_truth(check):
    sw = {"htf": "use_htf", "adx": "use_adx", "supertrend": "use_supertrend", "macd": "use_macd", "volume": "use_volume",
          "extension": "use_extension", "rsi": "use_rsi"}
    f = setrow(base(), 3, **BREAK[check])
    cfg = TrendFollow(signal_window=0, **{sw[check]: False})
    g = conds(f, cfg)
    assert not g[f"L_{check}"].iloc[3] and g["L_signal"].iloc[3] and g["L_blocked_by"].iloc[3] == ""


def test_candle_filter_is_off_by_default_and_works_when_on():
    f = setrow(base(), 3, **BREAK["candle"])
    assert conds(f, TrendFollow(signal_window=0))["L_signal"].iloc[3], "off by default: a weak candle does not block"
    assert not conds(f, TrendFollow(signal_window=0, use_candle=True))["L_signal"].iloc[3]
    ok = conds(base(), TrendFollow(signal_window=0, use_candle=True))
    assert ok["L_signal"].iloc[3] and ok["L_candle"].iloc[3]
    doji = setrow(base(), 3, open=99.99, close=100.0)                       # body is 0.3% of the range
    assert not conds(doji, TrendFollow(signal_window=0, use_candle=True))["L_candle"].iloc[3]


def test_every_check_has_a_boolean_column_for_both_sides():
    g = conds(base(), TrendFollow())
    for side in "LS":
        for c in tf.CHECKS + ("cross", "ok", "signal", "hold"):
            assert f"{side}_{c}" in g.columns and g[f"{side}_{c}"].dtype == bool, (side, c)
        assert f"{side}_blocked_by" in g.columns and "warm" in g.columns


# ------------------------------------------------------------------------------------------ cross detection and the K window
def test_cross_needs_previous_ema7_at_or_below_ema21():
    f = base()
    f["ema_f"] = 99.8                                         # EMA7 is above EMA21 on every bar: there is no cross at all
    g = conds(f, TrendFollow())
    assert not g.L_cross.any() and not g.L_signal.any()
    assert (g.L_blocked_by[g.warm] == "no_cross").all()
    touch = base()
    touch["ema_f"] = np.where(np.arange(len(touch)) < 3, 99.5, 99.8)    # previous bar exactly equal (<=) still counts as a cross
    assert conds(touch, TrendFollow(signal_window=0))["L_signal"].iloc[3]
    flat = base()
    flat["ema_f"] = np.where(np.arange(len(flat)) < 3, 99.5, 99.5)     # equal and staying equal: never "above"
    assert not conds(flat, TrendFollow())["L_cross"].any()


def test_K0_means_same_bar_only():
    f = setrow(base(), 3, volume=100.0)                       # cross bar fails volume, bar 4 would pass
    cfg = TrendFollow(signal_window=0)
    s = stages(f, cfg)
    assert (s[3].stage, s[3].rule) == ("not_confirmed", "volume")
    assert [x.stage for x in s[4:]] == ["none"] * (len(s) - 4), "no late signal with K=0"


def test_K3_the_other_checks_may_agree_later_and_it_signals_once():
    f = setrow(base(), 3, volume=100.0)
    s = stages(f, TrendFollow(signal_window=3))
    assert (s[3].stage, s[3].age, s[3].failed) == ("forming", 0, ("volume",))
    assert (s[4].stage, s[4].age, s[4].side) == ("confirmed", 1, "LONG")
    assert [x.stage for x in s[5:]] == ["none"] * (len(s) - 5), "one signal per cross, not one per bar"


def test_signal_on_the_last_bar_of_the_window_and_window_expiry():
    cfg = TrendFollow(signal_window=3)
    f = base()
    for r in (3, 4, 5):
        f = setrow(f, r, volume=100.0)
    s = stages(f, cfg)
    assert [s[r].stage for r in (3, 4, 5, 6)] == ["forming", "forming", "forming", "confirmed"] and s[6].age == 3
    for r in (3, 4, 5, 6):
        f = setrow(f, r, volume=100.0)
    s = stages(f, cfg)
    assert [s[r].stage for r in (3, 4, 5)] == ["forming"] * 3
    assert (s[6].stage, s[6].rule, s[6].age) == ("not_confirmed", "volume", 3)
    assert s[7].stage == "none", "after the window the cross is finished"


def test_cross_that_reverses_before_the_checks_agree_is_reported_once():
    f = setrow(base(), 3, volume=100.0)
    f = setrow(f, 4, ema_f=99.2)                              # EMA7 falls back under EMA21
    f.loc[f.index[5]:, "ema_f"] = 99.2
    s = stages(f, TrendFollow(signal_window=3))
    assert s[3].stage == "forming"
    assert (s[4].stage, s[4].rule, s[4].age) == ("not_confirmed", "cross", 1)      # cross was on bar 3, reversal seen on bar 4
    assert s[5].side != "LONG", "the dead long cross must not be reported again (the fall itself opens a SHORT window)"
    assert s[4].side == "LONG" and not any(x.side == "LONG" for x in s[5:])


def test_a_cross_that_already_signalled_is_not_reported_as_failed_when_it_reverses():
    f = base()
    f.loc[f.index[5]:, "ema_f"] = 99.2
    s = stages(f, TrendFollow(signal_window=3))
    assert s[3].stage == "confirmed" and s[4].stage == "none", "bar 4: the long cross already signalled, nothing more to say"
    assert not any(x.stage == "not_confirmed" and x.side == "LONG" for x in s), "a signalled cross is never later reported as failed"


def test_a_second_cross_starts_a_new_window_and_can_signal_again():
    n = 16
    f = base(n)
    ef = np.full(n, 99.8)
    ef[:3] = 99.0
    ef[6:9] = 99.0                                            # back below, then cross again on bar 9
    f["ema_f"] = ef
    g = conds(f, TrendFollow(signal_window=0))
    assert list(np.flatnonzero(g.L_signal.to_numpy())) == [3, 9]


def test_short_side_forms_and_confirms_the_mirror_way():
    f = mirror(setrow(base(), 3, volume=100.0))
    s = stages(f, TrendFollow(signal_window=3))
    assert (s[3].stage, s[3].side, s[3].failed) == ("forming", "SHORT", ("volume",))
    assert (s[4].stage, s[4].side) == ("confirmed", "SHORT")


@pytest.mark.parametrize("seed", range(6))
def test_long_and_short_are_exact_mirrors_under_random_damage(seed):
    rng = np.random.default_rng(seed)
    f = base(16)
    for _ in range(4):
        r = int(rng.integers(2, 12))
        check = rng.choice([c for c in BREAK if c != "candle"])
        f = setrow(f, r, **BREAK[check])
    cfg = TrendFollow(signal_window=int(rng.integers(0, 4)))
    a, b = conds(f, cfg), conds(mirror(f), cfg)
    for c in tf.CHECKS + ("cross", "ok", "signal", "prior"):
        assert (a[f"L_{c}"].to_numpy() == b[f"S_{c}"].to_numpy()).all(), c
    assert [(x.stage, x.rule, x.age) for x in stages(f, cfg)] == [(x.stage, x.rule, x.age) for x in stages(mirror(f), cfg)]


# ------------------------------------------------------------------------------------------ warm-up
@pytest.mark.parametrize("col", tf.RAW)
def test_no_signal_unless_every_indicator_is_valid(col):
    f = setrow(base(), 3, **{col: np.nan})
    g = conds(f, TrendFollow(signal_window=0))
    assert not g.warm.iloc[3] and not g.L_signal.iloc[3] and g.L_blocked_by.iloc[3] == "warmup"
    assert tf.decide(g, 3, TrendFollow(signal_window=0)).stage == "none"


def test_warm_requires_all_indicators_even_when_their_check_is_switched_off():
    f = setrow(base(), 3, adx=np.nan)
    g = conds(f, TrendFollow(signal_window=0, use_adx=False))
    assert not g.L_signal.iloc[3], "ablation runs must compare the same bars"


# ------------------------------------------------------------------------------------------ stop, targets, Position
def test_initial_stop_is_the_tighter_of_supertrend_and_atr_with_a_minimum_distance():
    cfg = TrendFollow()
    assert tf.initial_stop("LONG", 100, 96.0, 1.0, cfg) == pytest.approx(98.5)       # 1.5 ATR away is tighter than the Supertrend line (4 away)
    assert tf.initial_stop("LONG", 100, 99.0, 1.0, cfg) == pytest.approx(99.0)       # Supertrend (1.0 away) is tighter and beyond the 0.75 ATR guard
    assert tf.initial_stop("SHORT", 100, 104.0, 1.0, cfg) == pytest.approx(101.5)
    assert tf.initial_stop("SHORT", 100, 101.0, 1.0, cfg) == pytest.approx(101.0)
    assert tf.initial_stop("LONG", 100, 99.0, 2.0, cfg) == pytest.approx(98.5)       # Supertrend is only 0.5 ATR away: the guard widens it to 0.75 ATR


def test_minimum_distance_guard_widens_a_stop_that_is_inside_the_noise():
    cfg = TrendFollow()                                                               # min_stop_atr 0.75
    assert tf.initial_stop("LONG", 100, 99.9, 1.0, cfg) == pytest.approx(99.25)
    assert tf.initial_stop("SHORT", 100, 100.1, 1.0, cfg) == pytest.approx(100.75)
    assert tf.initial_stop("LONG", 100, 99.9, 1.0, TrendFollow(min_stop_atr=0.5)) == pytest.approx(99.5)


def test_position_fields_targets_and_reasons():
    cfg = TrendFollow(signal_window=0)
    g = conds(base(), cfg)
    d = tf.decide(g, 3, cfg)
    when = g.index[3]
    p = tf.make_position(g, 3, d, cfg, when)
    assert (p.side, p.strategy, p.time, p.entry, p.trail, p.qty) == ("LONG", "trend_follow", when, 100.0, 0.0, 0)
    assert p.sl == pytest.approx(98.5) and p.rr == 1.5 and p.score == tf.SCORE
    risk = p.entry - p.sl
    assert p.tp1 == pytest.approx(p.entry + 1.5 * risk) and p.tp2 == pytest.approx(p.entry + 6.0 * risk)
    text = " | ".join(p.reasons)
    for needle in ("crossed above", "4h close", "ADX 25.0", "Supertrend up", "MACD", "volume 2.00x", "ATR from EMA21", "RSI 60.0",
                   "Stop 98.5", "Trailing stop follows the Supertrend line", "No fixed target"):
        assert needle in text, needle
    s = tf.make_position(mirror(g[base().columns]).pipe(conds, cfg), 3, tf.decide(conds(mirror(base()), cfg), 3, cfg), cfg, when)
    assert s.side == "SHORT" and s.sl == pytest.approx(101.5) and s.tp1 < s.entry < s.sl and s.score == -tf.SCORE


def test_reasons_follow_the_switches():
    cfg = TrendFollow(signal_window=0, use_macd=False, use_candle=True, exit_on_st_flip=False, partial_tp=True)
    g = conds(base(), cfg)
    text = " | ".join(tf.make_position(g, 3, tf.decide(g, 3, cfg), cfg, g.index[3]).reasons)
    assert "MACD" not in text and "candle body" in text and "Supertrend flips" not in text and "50% taken there" in text


# ------------------------------------------------------------------------------------------ outcomes through the engine entry point
def settings(cfg: TrendFollow) -> DeltaSettings:
    return dataclasses.replace(load_settings(environment="production"), trend_follow=cfg)


def market(n_up: int, n_dn: int, seed: int) -> pd.DataFrame:
    """A long up-trend followed by a long down-trend with pullbacks and volume bursts, so 4h EMA200 flips side."""
    rng = np.random.default_rng(seed)
    n = n_up + n_dn
    drift = np.r_[np.full(n_up, 6.0), np.full(n_dn, -6.0)]
    wave = 90 * np.sin(np.arange(n) / 17.0)
    close = 30_000 + np.cumsum(drift + rng.normal(0, 55, n)) + wave
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) + rng.uniform(5, 60, n)
    lo = np.minimum(op, close) - rng.uniform(5, 60, n)
    vol = rng.lognormal(5, 0.5, n) * (1 + 2.0 * (rng.random(n) < 0.12))
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC", name="time")
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)


LOOSE = TrendFollow(signal_window=3, adx_min=15.0, vol_mult=1.0)


@pytest.fixture(scope="module")
def scenario():
    df = market(6500, 6500, 3)
    s = settings(LOOSE)
    ctx = ce.build_crypto_context(df, s)
    f = tf.frame_for(ctx, s)
    return df, s, ctx, f


def test_pipeline_finds_both_directions_and_every_signal_satisfies_every_check(scenario):
    df, s, ctx, f = scenario
    assert f.L_signal.sum() >= 3 and f.S_signal.sum() >= 3, (int(f.L_signal.sum()), int(f.S_signal.sum()))
    for key in "LS":
        sig = f[f[f"{key}_signal"]]
        assert sig.warm.all() and sig[[f"{key}_{c}" for c in tf.enabled_checks(LOOSE)]].all().all()
        assert (sig[f"{key}_age"] <= LOOSE.signal_window).all()
    # signals only exist where the 4h filter is valid: no earlier than 200 complete 4h candles (+ one 4h candle of availability)
    first = f.index[f.warm.to_numpy()][0]
    assert first >= df.index[0] + pd.Timedelta(hours=4 * 200), first


def test_detail_returns_the_right_outcome_for_each_stage(scenario):
    df, s, ctx, f = scenario
    seen = {}
    for i in range(len(f)):
        if f.warm.iloc[i] and (f.L_cross.iloc[i] or f.S_cross.iloc[i] or f.L_cross.iloc[i - 1] or f.S_cross.iloc[i - 1]):
            o = ce.crypto_signal_detail(ctx, None, None, i, "trend_follow", s)[0]
            seen.setdefault(o.stage, o)
        if len(seen) == 4:
            break
    assert set(seen) >= {"forming", "not_confirmed", "confirmed"}, set(seen)
    c, fo, nc = seen["confirmed"], seen["forming"], seen["not_confirmed"]
    assert c.position is not None and c.position.strategy == "trend_follow" and c.position.sl != c.position.entry
    assert c.trigger_time <= c.confirm_time and c.explain["kind"] == "trend_follow" and all(ok for _, ok, _ in c.explain["checks"])
    assert fo.position is None and fo.next_close is not None and "still waiting for" in fo.message and fo.explain["bars_left"] >= 1
    assert nc.position is None and nc.failed_rule and nc.failed_rule in tf.CHECKS + ("cross",) and nc.detail
    assert not any(" | LONG" in o.message or " | SHORT" in o.message for o in seen.values())


def test_replay_parity_every_bar_gives_the_same_answer_with_or_without_the_future(scenario):
    """The live worker sees candles only up to now. Cut the history at bar k, recompute from scratch, and the answer for bar k
    must equal the full-history answer - for every kind of bar, including the ones that signal."""
    df, s, ctx, f = scenario
    ks = set(np.flatnonzero((f.L_signal | f.S_signal).to_numpy())[:6]) | set(np.flatnonzero((f.L_cross | f.S_cross).to_numpy())[::40][:14])
    ks |= {int(x) for x in np.random.default_rng(0).integers(3300, len(df), 10)}
    assert len(ks) > 20
    for k in sorted(ks):
        part = df.iloc[: k + 1].copy()
        a = tf.detail(part, k, s)[0]
        b = tf.detail(df, k, s)[0]
        assert (a.stage, a.side, a.failed_rule, a.detail) == (b.stage, b.side, b.failed_rule, b.detail), k
        if a.position is not None:
            assert (a.position.entry, a.position.sl, a.position.tp1, a.position.tp2, a.position.reasons) == \
                   (b.position.entry, b.position.sl, b.position.tp1, b.position.tp2, b.position.reasons), k


def test_not_enough_history_means_no_signal_not_a_crash():
    df = market(500, 0, 4)
    s = settings(LOOSE)
    ctx = ce.build_crypto_context(df, s)
    assert all(ce.crypto_signal_detail(ctx, None, None, i, "trend_follow", s)[0].stage == "none" for i in range(0, 500, 25))
    assert tf.bars_needed(LOOSE, 900, 14400) == 201 * 16


def test_the_frame_is_cached_per_ctx_and_rebuilt_when_the_history_grows(scenario):
    df, s, ctx, f = scenario
    assert tf.frame_for(ctx, s) is f
    bigger = pd.concat([df, market(10, 0, 9).set_index(df.index[-1] + pd.Timedelta(minutes=15) * np.arange(1, 11))])
    c2 = ce.build_crypto_context(bigger, s)
    assert len(tf.frame_for(c2, s)) == len(df) + 10


# ------------------------------------------------------------------------------------------ settings
def test_defaults_are_the_spec():
    c = TrendFollow()
    assert (c.ema_fast, c.ema_slow, c.htf_ema, c.st_period, c.st_mult) == (7, 21, 200, 10, 3.0)
    assert (c.macd_fast, c.macd_slow, c.macd_signal, c.adx_period, c.adx_min, c.vol_sma, c.vol_mult) == (12, 26, 9, 14, 20.0, 20, 1.2)
    assert (c.atr_period, c.rsi_period, c.max_ext_atr, c.rsi_long_max, c.rsi_short_min, c.signal_window) == (14, 14, 1.5, 75.0, 25.0, 3)
    assert (c.sl_atr_mult, c.tp_r_multiple, c.partial_tp, c.tp_partial_pct, c.max_bars_in_trade) == (1.5, 1.5, False, 0.5, 288)
    assert (c.risk_per_trade_pct, c.max_leverage, c.mode, c.use_candle) == (0.5, 3.0, "observe", False)
    assert c.exit_on_st_flip and c.exit_on_ema_cross and c.trail_supertrend


@pytest.mark.parametrize("bad", [dict(mode="live"), dict(signal_window=-1), dict(ema_fast=21), dict(htf_warmup_bars=100),
                                 dict(risk_per_trade_pct=0), dict(max_leverage=0), dict(tp_partial_pct=1.0), dict(max_target_r=1.0)])
def test_invalid_settings_are_refused(bad):
    with pytest.raises(ValueError):
        TrendFollow(**bad)


def test_the_yaml_section_parses_and_a_missing_section_means_defaults():
    raw = yaml.safe_load((ROOT / "config" / "delta.yaml").read_text(encoding="utf-8"))
    assert "trend_follow" in raw and parse(raw, "production").trend_follow.mode in ("observe", "paper")
    assert "trend_follow" not in raw["strategy"]["strategies"], "the existing strategies list must stay untouched"
    gone = dict(raw)
    del gone["trend_follow"]
    assert parse(gone, "production").trend_follow == TrendFollow()
    with pytest.raises(ValueError, match="unknown key"):
        parse_trend_follow({"adx_minn": 20})


def test_strategy_risk_can_only_tighten_the_global_caps():
    base_s = load_settings(environment="production")
    loose = dataclasses.replace(base_s, trend_follow=TrendFollow(risk_per_trade_pct=5.0, max_leverage=50.0))
    e = tf.effective_settings(loose)
    assert e.risk.risk_per_trade_pct == min(5.0, base_s.risk.risk_per_trade_pct) and e.risk.max_leverage == min(50.0, base_s.risk.max_leverage)
    tight = dataclasses.replace(base_s, trend_follow=TrendFollow(risk_per_trade_pct=0.25, max_leverage=2.0))
    e = tf.effective_settings(tight)
    assert (e.risk.risk_per_trade_pct, e.risk.max_leverage) == (0.25, 2.0)
    assert tf.effective_leverage(tight, 10.0) == 2.0 and tf.effective_leverage(tight, 1.0) == 1.0
    assert base_s.risk == load_settings(environment="production").risk, "the global settings object is never modified"


def test_trend_follow_is_registered_but_not_in_the_default_strategy_list():
    assert "trend_follow" in ce.CRYPTO_STRATEGIES
    assert "trend_follow" not in load_settings(environment="production").strategy.strategies


def test_a_ctx_whose_attrs_hold_dataframes_does_not_break_the_frame(scenario):
    """crypto_engine caches Series in ctx.attrs for vwap_pullback. pandas compares attrs inside concat, so any attrs carried into
    our frame would raise 'truth value of a DataFrame is ambiguous' (this broke the Streamlit page once)."""
    df, s, ctx, f = scenario
    clean = df.iloc[:5000].copy()
    c2 = ce.build_crypto_context(clean, s)
    c2.attrs["_crypto_vwap_pullback"] = {"t": (c2.close > 0, c2.close < 0)}          # what vwap_pullback leaves behind
    c2.attrs["_extra"] = {"x": clean.copy()}
    out = tf.detail(c2, 4999, s)[0]
    assert out.stage in ("none", "forming", "not_confirmed", "confirmed")
    assert tf.frame_for(c2, s).attrs == {}
