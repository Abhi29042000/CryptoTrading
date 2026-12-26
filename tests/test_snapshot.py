"""Chart snapshots: the figure is built correctly, and every failure mode degrades to text without raising."""
import logging
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from charts import snapshot
from charts.snapshot import ChartRenderer, build_figure
from data import delta_settings as ds
from data import synthetic
from strategy import risk_crypto as rc
from strategy.crypto_engine import build_crypto_context
from strategy.engine import Position

S = ds.load_settings()
DF = synthetic.make_btc(300, seed=11)
CTX, PATS, LV = build_crypto_context(DF, S), detect_patterns(DF), support_resistance(DF)


def plan():
    e, a = float(DF.close.iloc[-1]), float(CTX.atr.iloc[-1])
    pos = Position("LONG", DF.index[-1], e, e - 1.5 * a, e + 3 * a, e + 4.5 * a, 2.0, 4.0, "momentum", reasons=["x"], trail=a)
    p = rc.plan_trade(pos, 5_000, 2, S)
    assert p
    return p, pos


def test_confirmed_chart_has_the_position_box_and_only_the_requested_candles():
    p, _ = plan()
    fig = build_figure(DF, CTX, PATS, LV, candles=80, title="t", plan=p, trigger_time=DF.index[-2])
    candles = next(t for t in fig.data if t.type == "candlestick")
    assert len(candles.x) == 80
    texts = [a.text for a in fig.layout.annotations]
    assert any(t.startswith("SL ") for t in texts) and any(t.startswith("TP1 ") for t in texts) and any("BUY" in t for t in texts)
    assert fig.layout.showlegend is False and fig.layout.width == 900


def test_forming_chart_labels_its_levels_as_conditional_and_draws_no_position():
    _, prospect = plan()
    fig = build_figure(DF, CTX, PATS, LV, candles=80, trigger_time=DF.index[-1], prospect=prospect)
    texts = [a.text for a in fig.layout.annotations]
    assert any("stop" in t and "if confirmed" in t for t in texts) and any("target" in t and "if confirmed" in t for t in texts)
    assert not any("BUY" in t or "SELL" in t for t in texts)                 # no entry exists yet, so none is drawn


def test_trend_line_captions_are_removed_for_the_small_picture():
    fig = build_figure(DF, CTX, PATS, LV, candles=80)
    for tr in fig.data:
        if str(tr.name).startswith("Trend"):
            assert tr.mode == "lines" and tr.text is None


# ---------------------------------------------------------------- never raises, never spams
def test_a_disabled_renderer_does_nothing():
    r = ChartRenderer(enabled=False)
    assert r.warm_up() is False and r.snapshot(DF, CTX, PATS, LV) is None and r.ready is False


def test_missing_kaleido_is_one_startup_line_then_silence(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "kaleido", None)                         # makes `import kaleido` raise ImportError
    r = ChartRenderer()
    with caplog.at_level(logging.INFO):
        assert r.warm_up() is False
    assert [x for x in caplog.records if "unavailable" in x.getMessage() and "not installed" in x.getMessage()]
    caplog.clear()
    for _ in range(5):
        assert r.snapshot(DF, CTX, PATS, LV, candles=80) is None
    assert caplog.records == []                                              # later alerts do not log again


def test_a_render_failure_returns_none_and_warns_exactly_once(monkeypatch, caplog):
    r = ChartRenderer()
    r.ready = True
    monkeypatch.setattr(snapshot.go.Figure, "to_image", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("browser died")))
    with caplog.at_level(logging.WARNING):
        assert [r.snapshot(DF, CTX, PATS, LV, candles=80) for _ in range(3)] == [None, None, None]
    assert sum("render failed" in x.getMessage() for x in caplog.records) == 1


def test_a_build_failure_also_degrades_to_text(monkeypatch):
    r = ChartRenderer()
    r.ready = True
    monkeypatch.setattr(snapshot, "build_figure", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad frame")))
    assert r.snapshot(DF, CTX, PATS, LV) is None


def test_stop_is_safe_when_nothing_was_started():
    ChartRenderer().stop()
    r = ChartRenderer()
    r.stop(); r.stop()
