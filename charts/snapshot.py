"""PNG chart snapshots for Telegram alerts (reuses charts/plot.py so the picture matches the app).

Rendering needs the optional `kaleido` package and a Chrome/Edge browser. Starting a browser per image takes ~10 s on
Windows, so one persistent Kaleido server is started at worker start-up: about 5 s once, then ~0.2 s per image.

Failure policy (asked for explicitly): charts are a bonus, never a dependency. If the probe at start-up fails the
reason is logged ONCE and every alert goes out as plain text from then on, silently. If a later render fails, that one
alert goes out as text and a single warning is logged; it never raises into the worker.
"""
from __future__ import annotations

import logging
import warnings
from types import SimpleNamespace
from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from charts import plot

log = logging.getLogger(__name__)
for _noisy in ("kaleido", "choreographer"):          # they log every tab checkout at INFO; the worker runs at INFO, so that would be per-render spam
    logging.getLogger(_noisy).setLevel(logging.WARNING)
TRIGGER_FILL = "rgba(255,214,0,0.22)"


def build_figure(df: pd.DataFrame, ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame, *, candles: int = 80,
                 title: str = "", plan=None, trigger_time=None, prospect=None, width: int = 900, height: int = 560) -> go.Figure:
    """The alert chart. `plan` (a TradePlan) draws entry / stop / TP boxes exactly as the app does. `prospect` (a trigger's
    would-be Position) draws dashed lines labelled 'if confirmed', because no entry exists yet. `trigger_time` shades the trigger candle."""
    positions = [SimpleNamespace(time=plan.time, side=plan.side, entry=plan.entry, sl=plan.sl, tp1=plan.tp1, tp2=plan.tp2, rr=plan.rr)] if plan else []
    fig = plot.candle_figure(df, ctx, pats, levels, positions, True, True, True, candles, title, True, False)
    d = df.tail(candles)
    if trigger_time is not None and pd.Timestamp(trigger_time) in d.index:
        t = pd.Timestamp(trigger_time)
        half = (d.index[1] - d.index[0]) / 2 if len(d) > 1 else pd.Timedelta(minutes=7)
        fig.add_vrect(x0=t - half, x1=t + half, fillcolor=TRIGGER_FILL, line_width=0, row=1, col=1,
                      annotation_text="trigger", annotation_position="top left", annotation_font_size=11)
    if prospect is not None:
        x_end = d.index[-1] + (d.index[-1] - d.index[-2]) * 12
        for y, label, col in [(prospect.sl, f"stop {prospect.sl:,.1f}", "#ef5350"), (prospect.tp1, f"target {prospect.tp1:,.1f}", "#26a69a")]:
            fig.add_shape(type="line", x0=d.index[-1], x1=x_end, y0=y, y1=y, line=dict(color=col, width=1.4, dash="dot"), row=1, col=1)
            fig.add_annotation(x=x_end, y=y, text=f"{label} (if confirmed)", showarrow=False, xanchor="left",
                               font=dict(size=10, color=col), row=1, col=1)
        lo = min(d.low.min(), prospect.sl) if prospect.sl else d.low.min()
        hi = max(d.high.max(), prospect.tp1) if prospect.tp1 else d.high.max()
        pad = (hi - lo) * 0.06
        fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)       # keep the would-be stop and target inside the picture
    for tr in fig.data:                                          # the trend-line captions sit on top of candles at this size
        if str(tr.name or "").startswith("Trend"):
            tr.update(mode="lines", text=None)
    fig.update_layout(width=width, height=height, margin=dict(l=10, r=170, t=62, b=10), font=dict(size=13), showlegend=False,
                      title=dict(text=f"{title}<br><sup>EMA20 blue \u00b7 EMA50 orange \u00b7 VWAP purple \u00b7 solid thick lines = trend lines</sup>",
                                 x=0.01, xanchor="left", font=dict(size=17)))
    return fig


class ChartRenderer:
    """Persistent-server PNG renderer. `enabled=False` makes every call return None without touching kaleido."""

    def __init__(self, enabled: bool = True, width: int = 900, height: int = 560):
        self.enabled, self.width, self.height = enabled, width, height
        self.ready = False
        self.reason = "disabled in config" if not enabled else ""
        self._warned = False
        self._server = False

    # ------------------------------------------------------------------ lifecycle
    def warm_up(self) -> bool:
        """Probe once (starts the browser). Logs the outcome ONCE; afterwards render() is silent about unavailability."""
        if not self.enabled:
            return False
        try:
            import kaleido                                          # noqa: F401  (optional dependency)
        except ImportError:
            self.reason = "the kaleido package is not installed (pip install kaleido)"
            return self._unavailable()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kaleido.start_sync_server(silence_warnings=True, timeout=45)
                self._server = True
                png = go.Figure(go.Scatter(x=[0, 1], y=[0, 1])).to_image(format="png", width=200, height=120)
            self.ready = bool(png)
            if self.ready:
                log.info("chart snapshots ready (persistent renderer started)")
                return True
            self.reason = "the renderer returned no image"
        except Exception as exc:                                     # noqa: BLE001 - missing browser, sandbox, timeout...
            self.reason = f"{type(exc).__name__}: {str(exc)[:120]}" + " (a Chrome/Edge install is needed; try: python -c \"import kaleido; kaleido.get_chrome_sync()\")"
        return self._unavailable()

    def _unavailable(self) -> bool:
        self.ready = False
        log.warning("chart snapshots unavailable, alerts will be plain text: %s", self.reason)     # the one startup line
        self.stop()
        return False

    def stop(self) -> None:
        """Shut the browser down (idempotent). Always called when the worker ends, or Chrome would be left running."""
        if not self._server:
            return
        self._server = False
        try:
            import kaleido
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kaleido.stop_sync_server(silence_warnings=True)
        except Exception:                                            # noqa: BLE001 - teardown noise on Windows is harmless
            pass

    # ------------------------------------------------------------------ rendering
    def render(self, fig: go.Figure) -> Optional[bytes]:
        if not (self.enabled and self.ready):
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fig.to_image(format="png", width=self.width, height=self.height, scale=2)
        except Exception as exc:                                     # noqa: BLE001
            if not self._warned:                                     # once, not per alert
                self._warned = True
                log.warning("chart render failed (%s); sending text for this and any later failures", type(exc).__name__)
            return None

    def snapshot(self, df, ctx, pats, levels, **kw) -> Optional[bytes]:
        """Build + render in one step. Never raises."""
        if not (self.enabled and self.ready):
            return None
        try:
            return self.render(build_figure(df, ctx, pats, levels, width=self.width, height=self.height, **kw))
        except Exception as exc:                                     # noqa: BLE001
            if not self._warned:
                self._warned = True
                log.warning("chart build failed (%s); sending text", type(exc).__name__)
            return None
