"""UTC VWAP reset, rolling VWAP, ADX/chop filter, funding + OI score inputs, ATR clamp, flows CSV."""
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from analysis import crypto_flows as cf
from analysis import indicators as ind
from data import delta_settings as ds
from strategy import crypto_engine as ce
from strategy import engine

import dataclasses
_S0 = ds.load_settings()
# these tests exercise the raw trigger + chop/score filters, so confirmation is switched off here (tested in test_confirmation.py)
S = dataclasses.replace(_S0, strategy=dataclasses.replace(_S0.strategy, require_confirmation=False))
F = S.strategy.flows


def frame(n=96 * 2, start="2026-03-09 00:00", freq="15min", base=50_000.0, noise=20.0, seed=3, trend=0.0):
    rng = np.random.default_rng(seed)
    c = base + np.cumsum(rng.normal(trend, noise, n))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 8, "low": np.minimum(o, c) - 8, "close": c,
                         "volume": rng.integers(100, 1000, n).astype(float)},
                        index=pd.date_range(start, periods=n, freq=freq, tz="UTC"))


# ------------------------------------------------------------------ VWAP: UTC reset, rolling, causality
def test_vwap_resets_at_00_00_utc():
    df = frame(48, start="2026-03-09 18:00", freq="1h")                     # spans midnight at bar 6
    v = ind.vwap_crypto(df, "session", 0).vwap
    tp = (df.high + df.low + df.close) / 3
    first_new = df.index.get_loc(pd.Timestamp("2026-03-10 00:00", tz="UTC"))
    assert v.iloc[first_new] == pytest.approx(tp.iloc[first_new])           # first bar of the new session IS its typical price
    assert v.iloc[first_new - 1] != pytest.approx(tp.iloc[first_new - 1])      # the bar before midnight still carries the old session
    day = df.loc["2026-03-10"]
    manual = ((day.high + day.low + day.close) / 3 * day.volume).cumsum() / day.volume.cumsum()
    assert np.allclose(v.loc["2026-03-10"], manual)                         # whole UTC day = plain cumulative VWAP
    pre = df.loc["2026-03-09"]
    assert v.loc["2026-03-09"].iloc[-1] == pytest.approx((((pre.high + pre.low + pre.close) / 3) * pre.volume).sum() / pre.volume.sum())


def test_vwap_reset_hour_is_configurable():
    df = frame(48, start="2026-03-09 00:00", freq="1h")
    v8 = ind.vwap_crypto(df, "session", reset_hour_utc=8).vwap
    tp = (df.high + df.low + df.close) / 3
    assert v8.loc["2026-03-09 08:00"] == pytest.approx(tp.loc["2026-03-09 08:00"])        # resets at 08:00 ...
    assert v8.loc["2026-03-10 00:00"] != pytest.approx(tp.loc["2026-03-10 00:00"])        # ... and NOT at midnight
    keys = ind.utc_session_keys(df.index, 8)
    assert keys.loc["2026-03-09 07:00"] == pd.Timestamp("2026-03-08", tz="UTC") and keys.loc["2026-03-09 08:00"] == pd.Timestamp("2026-03-09", tz="UTC")


def test_default_session_config_is_midnight_utc_and_weekends_are_not_special():
    assert S.session.vwap_reset_hour_utc == 0 and S.session.vwap_mode == "session"
    sat_sun = frame(96 * 3, start="2026-03-07 00:00")                       # Saturday, Sunday, Monday - all bars present, all resets happen
    keys = ind.utc_session_keys(sat_sun.index, 0)
    assert keys.nunique() == 3 and not sat_sun.index.to_series().diff().dropna().ne(pd.Timedelta("15min")).any()


def test_rolling_vwap_uses_only_the_window():
    df = frame(200)
    r = ind.vwap_crypto(df, "rolling", window=10).vwap
    tp = (df.high + df.low + df.close) / 3
    i = 150
    w = slice(i - 9, i + 1)
    assert r.iloc[i] == pytest.approx((tp.iloc[w] * df.volume.iloc[w]).sum() / df.volume.iloc[w].sum())
    with pytest.raises(ValueError):
        ind.vwap_crypto(df, "bogus")


def test_vwap_is_causal():
    df = frame(200)
    a = ind.vwap_crypto(df, "session").vwap
    df2 = df.copy()
    df2.iloc[150:, df2.columns.get_loc("close")] *= 2                       # change the future
    b = ind.vwap_crypto(df2, "session").vwap
    assert np.allclose(a.iloc[:150], b.iloc[:150])


def test_vwap_bands_bracket_vwap():
    vb = ind.vwap_crypto(frame(100))
    ok = vb.dropna()
    assert (ok.upper2 >= ok.upper1).all() and (ok.upper1 >= ok.vwap).all() and (ok.lower1 <= ok.vwap).all()


# ------------------------------------------------------------------ chop filter
def test_adx_low_in_range_high_in_trend():
    rng = np.random.default_rng(0)
    rangey = frame(300, noise=0.0)
    wiggle = 50_000 + np.sin(np.arange(300) * 0.9) * 40 + rng.normal(0, 3, 300)
    rangey["close"] = wiggle
    rangey["open"] = np.r_[wiggle[0], wiggle[:-1]]
    rangey["high"] = np.maximum(rangey.open, rangey.close) + 5
    rangey["low"] = np.minimum(rangey.open, rangey.close) - 5
    trending = frame(300, noise=5.0, trend=25.0)
    assert ind.adx(rangey).iloc[-1] < S.strategy.chop.adx_min < ind.adx(trending).iloc[-1]


def test_vwap_cross_count_increments_per_side_change_and_resets_daily():
    idx = pd.date_range("2026-03-09 22:00", periods=6, freq="1h", tz="UTC")
    close = pd.Series([1, 3, 1, 3, 3, 1.0], index=idx)
    vw = pd.Series(2.0, index=idx)
    keys = ind.utc_session_keys(idx, 0)
    assert ind.vwap_cross_count(close, vw, keys).tolist() == [0, 1, 0, 1, 1, 2]      # the 00:00 UTC bar (index 2) starts a fresh session


def _ctx(adx=30.0, crosses=0, funding=0.0, oi_chg=0.0, price_chg=0.0, n=80):
    df = frame(n)
    ctx = ce.build_crypto_context(df, S)
    ctx["adx"], ctx["vwap_crosses"] = adx, crosses
    ctx["funding_pct"] = funding
    ctx["oi"] = 1000.0
    lb = F.oi_lookback_bars
    ctx.iloc[-1, ctx.columns.get_loc("oi")] = 1000.0 * (1 + oi_chg / 100)
    ctx.iloc[-1 - lb, ctx.columns.get_loc("close")] = float(ctx.close.iloc[-1]) / (1 + price_chg / 100)
    return ctx


def fake_pos(side="LONG", score=4.0, strategy="breakout"):
    return SimpleNamespace(side=side, time=pd.Timestamp("2026-03-10", tz="UTC"), entry=50_000.0, sl=49_000.0, tp1=51_500.0,
                           tp2=53_000.0, rr=1.5, score=score if side == "LONG" else -score, strategy=strategy, reasons=["base"])


@pytest.fixture
def emit(monkeypatch):
    def go(side="LONG", score=4.0, **kw):
        monkeypatch.setattr(engine, "generate_signal", lambda *a, **k: fake_pos(side, score))
        ctx = _ctx(**kw)
        return ce.crypto_signal_ex(ctx, None, pd.DataFrame(), len(ctx) - 1, "breakout", S)
    return go


def test_chop_filter_skips_low_adx(emit):
    pos, why = emit(adx=S.strategy.chop.adx_min - 1)
    assert pos is None and "ADX" in why
    assert emit(adx=S.strategy.chop.adx_min + 1)[0] is not None


def test_chop_filter_skips_many_vwap_crosses(emit):
    pos, why = emit(crosses=S.strategy.chop.max_vwap_crosses + 1)
    assert pos is None and "VWAP crosses" in why
    assert emit(crosses=S.strategy.chop.max_vwap_crosses)[0] is not None


# ------------------------------------------------------------------ funding / OI as score inputs
def test_extreme_positive_funding_penalises_longs_not_shorts():
    assert cf.funding_adjustment("LONG", F.funding_extreme_pct, F)[0] == -F.funding_extreme_penalty
    assert cf.funding_adjustment("SHORT", F.funding_extreme_pct, F)[0] == 0
    assert cf.funding_adjustment("LONG", F.funding_elevated_pct, F)[0] == -F.funding_elevated_penalty
    assert cf.funding_adjustment("LONG", 0.01, F)[0] == 0                       # the normal 0.01% baseline is neutral


def test_extreme_negative_funding_penalises_shorts_not_longs():
    assert cf.funding_adjustment("SHORT", -F.funding_extreme_pct, F)[0] == -F.funding_extreme_penalty
    assert cf.funding_adjustment("LONG", -F.funding_extreme_pct, F)[0] == 0
    assert cf.funding_adjustment("LONG", None, F) == (0.0, None)


def test_price_up_oi_up_confirms_and_price_up_oi_down_flags_weak_move():
    up_up, note1 = cf.oi_adjustment("LONG", 1.0, 2.0, F)
    up_dn, note2 = cf.oi_adjustment("LONG", 1.0, -2.0, F)
    assert up_up == F.oi_confirm_bonus and "confirm" in note1
    assert up_dn == -F.oi_weak_penalty and "weak" in note2
    assert cf.oi_adjustment("SHORT", -1.0, 2.0, F)[0] == F.oi_confirm_bonus       # mirror for shorts
    assert cf.oi_adjustment("SHORT", -1.0, -2.0, F)[0] == -F.oi_weak_penalty
    assert cf.oi_adjustment("LONG", -1.0, 2.0, F)[0] == 0                          # move against the signal side: neutral
    assert cf.oi_adjustment("LONG", 1.0, 0.01, F)[0] == 0                          # OI change below threshold
    assert cf.oi_adjustment("LONG", None, 2.0, F) == (0.0, None)


def test_snapshot_reads_price_and_oi_change_over_lookback():
    ctx = _ctx(oi_chg=5.0, price_chg=2.0)
    snap = cf.snapshot_at(ctx, len(ctx) - 1, F.oi_lookback_bars)
    assert snap.oi_change_pct == pytest.approx(5.0) and snap.price_change_pct == pytest.approx(2.0)


def test_funding_and_oi_change_the_final_score_and_can_veto_a_signal(emit):
    base, _ = emit()
    assert base.score == 4.0
    boosted, _ = emit(price_chg=1.0, oi_chg=2.0)
    assert boosted.score == 4.0 + F.oi_confirm_bonus and any("confirm" in r for r in boosted.reasons)
    pos, why = emit(funding=F.funding_extreme_pct)                                 # 4 - 2.0 = 2 < min_score 3
    assert pos is None and "score" in why
    shorts, _ = emit("SHORT", funding=F.funding_extreme_pct)                       # same funding does not hurt a short
    assert shorts.score == -4.0
    mild, _ = emit(funding=F.funding_elevated_pct)                                 # 4 - 0.75 = 3.25 >= 3 -> kept, lower score
    assert mild.score == pytest.approx(3.25)


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        ce.crypto_signal_ex(_ctx(), None, pd.DataFrame(), -1, "orb_vwap", S)


def test_all_four_default_strategies_run_without_error():
    df = frame(400, trend=4.0)
    ctx = ce.build_crypto_context(df, S)
    from analysis.patterns import detect_patterns
    pats = detect_patterns(df)
    for name in S.strategy.strategies:
        for i in range(60, 400, 7):
            ce.crypto_signal_ex(ctx, pats, pd.DataFrame(columns=["level", "kind", "touches", "strength"]), i, name, S)


# ------------------------------------------------------------------ ATR stop clamp per market
def tight_df(n=80):
    idx = pd.date_range("2026-03-09", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 50_000.0)
    return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c, "volume": 500.0}, index=idx)


def test_crypto_atr_clamp_is_1_to_3_and_nse_default_unchanged():
    assert S.strategy.atr_stop_clamp == (1.0, 3.0)
    df = tight_df()
    empty = pd.DataFrame(columns=["level", "kind", "touches", "strength"])
    cry = ce.build_crypto_context(df, S)
    nse = engine.build_context(df)
    a = float(cry.atr.iloc[-1])
    p_c = engine._plan("LONG", cry, len(cry) - 1, empty, 4, "x", [], 0, 1, target1=50_100.0, min_rr=0.0)
    p_n = engine._plan("LONG", nse, len(nse) - 1, empty, 4, "x", [], 0, 1, target1=50_100.0, min_rr=0.0)
    assert 50_000 - p_c.sl == pytest.approx(1.0 * a)                                # swing stop would be tighter -> lifted to 1.0 ATR
    assert 50_000 - p_n.sl == pytest.approx(0.7 * a, rel=0.2) and (50_000 - p_n.sl) < (50_000 - p_c.sl)
    wide = tight_df()
    wide.loc[wide.index[-3:], "low"] = 49_000.0
    c2 = ce.build_crypto_context(wide, S)
    p_w = engine._plan("LONG", c2, len(c2) - 1, empty, 4, "x", [], 0, 1, target1=50_100.0, min_rr=0.0)
    assert 50_000 - p_w.sl == pytest.approx(3.0 * float(c2.atr.iloc[-1]))           # very wide swing stop is capped at 3 ATR


def test_clamp_is_configurable():
    raw = yaml.safe_load(ds.DEFAULT_YAML.read_text(encoding="utf-8"))
    raw["strategy"]["atr_stop_clamp"] = [2.0, 4.0]
    s2 = ds.parse(raw)
    ctx = ce.build_crypto_context(tight_df(), s2)
    empty = pd.DataFrame(columns=["level", "kind", "touches", "strength"])
    p = engine._plan("LONG", ctx, len(ctx) - 1, empty, 4, "x", [], 0, 1, target1=50_100.0, min_rr=0.0)
    assert 50_000 - p.sl == pytest.approx(2.0 * float(ctx.atr.iloc[-1]))


# ------------------------------------------------------------------ flows history CSV
def ticker(ts="2026-03-10T05:35:05+00:00", funding=0.0051, oi=927.7):
    return SimpleNamespace(exchange_time=datetime.fromisoformat(ts), funding_rate_pct=funding, oi_btc=oi, oi_contracts=oi * 1000,
                           mark_price=50_000.0, ltp=50_001.0)


def test_history_csv_appends_each_refresh_and_dedupes_same_exchange_timestamp(tmp_path):
    p = tmp_path / "sub" / "flows.csv"
    assert cf.append_history(p, ticker()) is True
    assert cf.append_history(p, ticker()) is False                                  # Streamlit rerun, same exchange tick
    assert cf.append_history(p, ticker("2026-03-10T05:36:05+00:00", funding=0.006)) is True
    h = cf.load_history(p)
    assert list(h.columns) == cf.HISTORY_COLUMNS[1:] and len(h) == 2 and h.funding_pct.iloc[-1] == 0.006
    assert str(h.index.tz) == "UTC"
    assert cf.load_history(tmp_path / "missing.csv").empty
