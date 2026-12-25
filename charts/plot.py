"""Chart layer.

Plotly is used for the *interactive analysis chart* because it can programmatically draw
long/short position boxes, S/R lines and pattern markers. TradingView's free embeddable widget
and Zerodha's Kite chart do NOT accept programmatic drawings from outside, so for those we
provide (a) an embed for reference viewing and (b) a generated Pine Script you paste into
TradingView to reproduce the same levels + position there.
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis.trendlines import trend_lines

BULL_PATTERN_COLOR, BEAR_PATTERN_COLOR, NEUTRAL = "#26a69a", "#ef5350", "#9e9e9e"

# Pass as st.plotly_chart(fig, config=PLOT_CONFIG): mouse-wheel zoom, drag to pan, double-click to reset, drawing tools in the toolbar.
PLOT_CONFIG = {"scrollZoom": True, "displaylogo": False, "doubleClick": "reset", "displayModeBar": True,
               "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawrect", "eraseshape"],
               "modeBarButtonsToRemove": ["lasso2d", "select2d"], "toImageButtonOptions": {"format": "png", "scale": 2}}


def candle_figure(df: pd.DataFrame, ctx: pd.DataFrame, pats: pd.DataFrame, levels: pd.DataFrame,
                  positions=(), show_ema=True, show_vwap=True, show_patterns=True, last_n=200, title="", show_trendlines=True, skip_weekends=True) -> go.Figure:
    d, c, p = df.tail(last_n), ctx.tail(last_n), pats.tail(last_n)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(x=d.index, open=d.open, high=d.high, low=d.low, close=d.close, name="Price",
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
    if show_ema:
        fig.add_trace(go.Scatter(x=c.index, y=c.ema20, name="EMA20", line=dict(width=1.2, color="#2962ff")), row=1, col=1)
        fig.add_trace(go.Scatter(x=c.index, y=c.ema50, name="EMA50", line=dict(width=1.2, color="#ff6d00")), row=1, col=1)
    if show_vwap:
        fig.add_trace(go.Scatter(x=c.index, y=c.vwap, name="VWAP", line=dict(width=1, dash="dot", color="#aa00ff")), row=1, col=1)

    # support / resistance
    lo, hi = float(d.low.min()), float(d.high.max())
    pad = (hi - lo) * 0.06
    for _, lv in levels.iterrows():
        if not (lo - pad <= lv.level <= hi + pad):                     # skip levels far outside the view: they only add clutter
            continue
        col = "#26a69a" if lv.kind == "support" else "#ef5350"
        w = {"weak": 1, "medium": 1.4, "strong": 2.0}.get(str(lv.strength), 1)
        fig.add_hline(y=lv.level, line=dict(color=col, width=w, dash="dash"), opacity=0.55, row=1, col=1,
                      annotation_text=f"{'Support' if lv.kind == 'support' else 'Resistance'} {lv.level:,.0f} ({lv.touches}x)",
                      annotation_position="right", annotation_font_size=11, annotation_font_color=col)

    # auto trend lines (swing-pivot based)
    if show_trendlines:
        for tl in trend_lines(d):
            col = "#26a69a" if tl["kind"] == "support" else "#ef5350"
            fig.add_trace(go.Scatter(x=[tl["t0"], tl["t1"]], y=[tl["y0"], tl["y1"]], mode="lines+text", name=f"Trend {tl['kind']}",
                                     line=dict(color=col, width=2.2), text=["", f"{tl['direction']} {tl['kind']} ({tl['touches']} touches)"],
                                     textposition="top left", textfont=dict(size=10, color=col),
                                     hovertemplate="%{y:,.1f}<extra>" + tl["kind"] + " trend line</extra>"), row=1, col=1)

    # candlestick pattern markers
    if show_patterns:
        m = p[(p.names != "") & (p.strength >= 2)]
        for bias, color, sym, ypos in [(1, BULL_PATTERN_COLOR, "triangle-up", "low"), (-1, BEAR_PATTERN_COLOR, "triangle-down", "high")]:
            mm = m[m.bias == bias]
            if len(mm):
                y = d.loc[mm.index, ypos] * (0.9995 if bias == 1 else 1.0005)
                fig.add_trace(go.Scatter(x=mm.index, y=y, mode="markers", name="Bullish pattern" if bias == 1 else "Bearish pattern",
                                         marker=dict(symbol=sym, size=10, color=color), text=mm.names, hovertemplate="%{text}<extra></extra>"),
                              row=1, col=1)

    # position boxes
    x_end = d.index[-1] + (d.index[-1] - d.index[-2]) * 12
    for pos in positions:
        if pos.time < d.index[0]:
            continue
        up = pos.side == "LONG"
        fig.add_shape(type="rect", x0=pos.time, x1=x_end, y0=pos.entry, y1=pos.tp1, fillcolor="rgba(38,166,154,0.18)", line_width=0, row=1, col=1)
        fig.add_shape(type="rect", x0=pos.time, x1=x_end, y0=pos.entry, y1=pos.sl, fillcolor="rgba(239,83,80,0.18)", line_width=0, row=1, col=1)
        for y, label, col, dash in [(pos.entry, f"{pos.side} {pos.entry:.1f}", "#2962ff", "solid"),
                                    (pos.sl, f"SL {pos.sl:.1f}", "#ef5350", "dash"),
                                    (pos.tp1, f"TP1 {pos.tp1:.1f} (RR {pos.rr})", "#26a69a", "dash"),
                                    (pos.tp2, f"TP2 {pos.tp2:.1f}", "#00897b", "dot")]:
            fig.add_shape(type="line", x0=pos.time, x1=x_end, y0=y, y1=y, line=dict(color=col, width=1.4, dash=dash), row=1, col=1)
            fig.add_annotation(x=x_end, y=y, text=label, showarrow=False, xanchor="left", font=dict(size=10, color=col), row=1, col=1)
        fig.add_annotation(x=pos.time, y=pos.entry, text="▲ BUY" if up else "▼ SELL", showarrow=True, arrowhead=2,
                           ay=40 if up else -40, font=dict(color="#fff", size=11), bgcolor="#2962ff" if up else "#d50000", row=1, col=1)

    colors = ["#26a69a" if cl >= op else "#ef5350" for cl, op in zip(d.close, d.open)]
    fig.add_trace(go.Bar(x=d.index, y=d.volume, marker_color=colors, name="Volume", showlegend=False), row=2, col=1)
    fig.update_layout(title=title, height=780, xaxis_rangeslider_visible=False, template="plotly_dark",
                      margin=dict(l=10, r=150, t=50, b=10), legend=dict(orientation="h", y=1.05),
                      dragmode="pan", hovermode="x", uirevision=f"{title}|{last_n}",       # uirevision keeps the user's zoom across 30 s refreshes
                      newshape=dict(line=dict(color="#ffd600", width=2)))
    grid = "rgba(255,255,255,0.07)"
    fig.update_xaxes(showgrid=True, gridcolor=grid, showspikes=True, spikemode="across", spikethickness=1, spikecolor="#888", spikedash="dot")
    fig.update_yaxes(showgrid=True, gridcolor=grid, showspikes=True, spikethickness=1, spikecolor="#888", spikedash="dot",
                     tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)                              # start framed on price, not stretched by far-away levels
    fig.update_xaxes(range=[d.index[0], x_end])
    if skip_weekends:                                                                       # equity-style markets only; crypto trades 24/7
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def option_chain_figure(chain: pd.DataFrame, spot: float, analysis: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=chain.strike, y=chain.ce_oi, name="Call OI", marker_color="#ef5350")
    fig.add_bar(x=chain.strike, y=chain.pe_oi, name="Put OI", marker_color="#26a69a")
    fig.add_vline(x=spot, line=dict(color="#fff", dash="dash"), annotation_text=f"Spot {spot:.0f}")
    fig.add_vline(x=analysis["max_pain"], line=dict(color="#ffd600", dash="dot"), annotation_text="Max pain", annotation_position="top left")
    fig.update_layout(barmode="group", template="plotly_dark", height=380, title="Open Interest by strike", margin=dict(l=10, r=10, t=40, b=10))
    return fig


def fii_dii_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=df.date, y=df.fii_net, name="FII/FPI net", marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in df.fii_net])
    fig.add_bar(x=df.date, y=df.dii_net, name="DII net", marker_color=["#2962ff" if v >= 0 else "#ff6d00" for v in df.dii_net])
    fig.update_layout(barmode="group", template="plotly_dark", height=300, title="FII / DII net flows (₹ cr)", margin=dict(l=10, r=10, t=40, b=10))
    return fig


# ---------------------------------------------------------------- TradingView / Zerodha

TV_SYMBOLS = {"NIFTY": "NSE:NIFTY", "BANKNIFTY": "NSE:BANKNIFTY", "FINNIFTY": "NSE:CNXFINANCE"}


def tradingview_embed_html(symbol="NSE:NIFTY", interval="15", height=620) -> str:
    """Live TradingView Advanced Chart widget (view-only; external scripts cannot draw on it)."""
    return f"""
<div class="tradingview-widget-container" style="height:{height}px;width:100%">
  <div id="tv_chart" style="height:{height}px;width:100%"></div>
  <script src="https://s3.tradingview.com/tv.js"></script>
  <script>
    new TradingView.widget({{autosize:true, symbol:"{symbol}", interval:"{interval}", timezone:"Asia/Kolkata",
      theme:"dark", style:"1", locale:"en", enable_publishing:false, allow_symbol_change:true,
      studies:["MASimple@tv-basicstudies"], container_id:"tv_chart"}});
  </script>
</div>"""


def pine_script(levels: pd.DataFrame, positions=(), title="TradeDesk export") -> str:
    """Pine v5 script that draws the same S/R levels and long/short boxes on a real TradingView chart.
    Paste into Pine Editor -> Add to chart. Re-generate it whenever levels/positions change."""
    L = ['//@version=5', f'indicator("{title}", overlay=true, max_lines_count=100, max_boxes_count=50, max_labels_count=50)', '']
    for _, lv in levels.iterrows():
        col = "color.new(color.teal, 20)" if lv.kind == "support" else "color.new(color.red, 20)"
        L.append(f'hline({lv.level:.2f}, "{lv.kind[0].upper()} {lv.level:.0f}", color={col}, linestyle=hline.style_dashed, linewidth={2 if str(lv.strength) != "weak" else 1})')
    L.append('')
    for k, pos in enumerate(positions):
        t = int(pd.Timestamp(pos.time).tz_localize("Asia/Kolkata").timestamp() * 1000) if pd.Timestamp(pos.time).tzinfo is None else int(pd.Timestamp(pos.time).timestamp() * 1000)
        L += [f'var box rw{k} = na', f'var box rk{k} = na', f'if barstate.islast and na(rw{k})',
              f'    rw{k} := box.new({t}, {pos.tp1:.2f}, time + 20 * (time - time[1]), {pos.entry:.2f}, xloc=xloc.bar_time, bgcolor=color.new(color.teal, 80), border_color=color.teal)',
              f'    rk{k} := box.new({t}, {pos.entry:.2f}, time + 20 * (time - time[1]), {pos.sl:.2f}, xloc=xloc.bar_time, bgcolor=color.new(color.red, 80), border_color=color.red)',
              f'    label.new({t}, {pos.entry:.2f}, "{pos.side} @ {pos.entry:.1f}\\nSL {pos.sl:.1f} | TP1 {pos.tp1:.1f} | TP2 {pos.tp2:.1f}", xloc=xloc.bar_time, style={"label.style_label_up" if pos.side == "LONG" else "label.style_label_down"}, color={"color.teal" if pos.side == "LONG" else "color.red"}, textcolor=color.white)', '']
    return "\n".join(L)
