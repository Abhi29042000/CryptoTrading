"""TradeDesk - run with:  streamlit run app.py"""
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from data import live
from data.trading_calendar import now_ist, seconds_until_open_today
from analysis.flows import flow_bias
from analysis.levels import floor_pivots, support_resistance
from analysis.options import analyze_chain
from analysis.patterns import META, detect_patterns
from charts import plot
from data import synthetic
from strategy.advisor import suggest_option_strategy
from strategy.backtest import run_backtest
from strategy.engine import STRATEGIES, build_context, generate_signal

st.set_page_config(page_title="TradeDesk", layout="wide")
st.title("📈 TradeDesk — options, flows, candlesticks & S/R")

# ------------------------------------------------------------------ market switch (crypto path is paper-trading only)
with st.sidebar:
    market = st.radio("Market", ["NSE index options (Kite)", "Crypto (Delta India) - BTC perpetual"])
if market.startswith("Crypto"):
    import crypto_app
    crypto_app.render()
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    mode = st.radio("Data source", ["Demo (synthetic)", "Live (Zerodha + NSE)"])
    symbol = st.selectbox("Index", ["NIFTY", "BANKNIFTY", "FINNIFTY"])
    interval = st.selectbox("Timeframe", ["5minute", "15minute", "30minute", "60minute", "day"], index=1)
    strategy = st.selectbox("Strategy", list(STRATEGIES))
    st.caption(STRATEGIES[strategy])
    capital = st.number_input("Capital (₹)", value=config.DEFAULT_CAPITAL, step=50_000)
    lot = st.number_input("Lot size", value=75 if symbol == "NIFTY" else 30, step=1)
    st.markdown("**Chart layers**")
    show_ema = st.checkbox("EMA 20/50", True); show_vwap = st.checkbox("VWAP", True)
    show_pat = st.checkbox("Candlestick patterns", True)
    last_n = st.slider("Candles shown", 80, 400, 200)
    if st.button("🔄 Refresh"):
        st.cache_data.clear()


# ------------------------------------------------------------------ data
@st.cache_data(ttl=60, show_spinner="Loading data…")
def load_demo(symbol, interval):
    df = synthetic.make_ohlc(600, freq={"day": "1D"}.get(interval, interval.replace("minute", "min")))
    chain = synthetic.make_option_chain(df.close.iloc[-1], step=100 if symbol == "BANKNIFTY" else 50)
    return df, chain, float(df.close.iloc[-1]), synthetic.make_fii_dii()


@st.cache_data(ttl=config.LIVE_REFRESH_SECONDS, show_spinner="Refreshing live data…")
def load_live_polled(symbol, interval):
    """Market hours: expires every 60 s; combined with st_autorefresh below this refreshes candles + chain."""
    return live.load_live(symbol, interval)


@st.cache_data(ttl=900, show_spinner="Loading data…")
def load_live_idle(symbol, interval, phase):
    """Outside market hours: cache-first, no polling (`phase` is part of the cache key)."""
    return live.load_live(symbol, interval)


is_live = not mode.startswith("Demo")
phase = live.session_phase(now_ist()) if is_live else "demo"

# ---- live refresh: poll only during market hours (09:15-15:30 IST); outside, do not poll at all
if is_live:
    try:
        from streamlit_autorefresh import st_autorefresh
    except ImportError:          # pip install streamlit-autorefresh
        st_autorefresh = None
    if phase == "open":
        if st_autorefresh:
            st_autorefresh(interval=config.LIVE_REFRESH_SECONDS * 1000, key="live_poll")
        with st.sidebar:
            st.success(f"🟢 Market open — refreshing every {config.LIVE_REFRESH_SECONDS}s · {now_ist():%H:%M:%S} IST"
                       + ("" if st_autorefresh else "\n\n(install `streamlit-autorefresh` for automatic polling)"))
    else:
        wait = seconds_until_open_today()
        if wait and st_autorefresh:      # one wake-up at 09:15 so a tab left open starts polling by itself
            st_autorefresh(interval=int(wait * 1000) + 2000, limit=1, key=f"wake_{now_ist().date()}")
        with st.sidebar:
            st.info("⚪ Market closed — polling stopped" + (" (resumes 09:15 IST)" if wait else ""))

    banner = live.stale_banner_text()
    if banner:
        st.error("🔴 " + banner)

try:
    if is_live:
        ld = load_live_polled(symbol, interval) if phase == "open" else load_live_idle(symbol, interval, phase)
        df, chain, spot, fii = ld.df, ld.chain, ld.spot, ld.fii
        if ld.lot_size:
            lot = ld.lot_size
        for w in ld.warnings:
            st.warning(w)
        st.caption(f"Candles: {ld.candle_source} · option chain: {ld.chain_source} · lot size {lot}")
    else:
        df, chain, spot, fii = load_demo(symbol, interval)
except Exception as e:
    st.error(f"Data load failed: {e}")
    st.stop()

# ------------------------------------------------------------------ analysis
ctx, pats = build_context(df), detect_patterns(df)
levels = support_resistance(df)
oa = analyze_chain(chain, spot)
fb = flow_bias(fii) if len(fii) else dict(bias_score=0.0, notes=["No FII/DII data yet"], fii_sum=0, dii_sum=0)
pos = generate_signal(ctx, pats, levels, strategy=strategy, opt_bias=oa["bias_score"], flow_bias=fb["bias_score"],
                      opt_notes=oa["notes"], flow_notes=fb["notes"], capital=capital, lot=int(lot))

# scan recent history so past signals also appear on chart
hist = []
for k in range(len(ctx) - last_n, len(ctx) - 1):
    if k < 55:
        continue
    s = generate_signal(ctx, pats, levels, i=k, strategy=strategy, capital=capital, lot=int(lot))
    if s:
        hist.append(s)
shown = hist[-6:] + ([pos] if pos else [])

# ------------------------------------------------------------------ KPI row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Spot", f"{spot:,.1f}")
c2.metric("PCR", f"{oa['pcr']:.2f}")
c3.metric("Max pain", f"{oa['max_pain']:,.0f}")
c4.metric("OI support / resistance", f"{oa['support_wall']:,.0f} / {oa['resistance_wall']:,.0f}")
c5.metric("FII / DII (window)", f"{fb['fii_sum']:,.0f} / {fb['dii_sum']:,.0f} cr")

tab_chart, tab_opt, tab_flow, tab_strat, tab_bt, tab_tv = st.tabs(
    ["📊 Chart & signal", "🧮 Option chain", "🏦 FII / DII", "🧠 Strategy", "🧪 Backtest", "📺 TradingView / Pine"])

with tab_chart:
    left, right = st.columns([3, 1])
    with left:
        st.plotly_chart(plot.candle_figure(df, ctx, pats, levels, shown, show_ema, show_vwap, show_pat, last_n,
                                           title=f"{symbol} · {interval}"), use_container_width=True, config=plot.PLOT_CONFIG)
    with right:
        st.subheader("Live signal")
        if pos:
            st.success(f"**{pos.side}** @ {pos.entry:,.1f}") if pos.side == "LONG" else st.error(f"**{pos.side}** @ {pos.entry:,.1f}")
            st.write(f"SL **{pos.sl:,.1f}** · TP1 **{pos.tp1:,.1f}** · TP2 **{pos.tp2:,.1f}**")
            st.write(f"RR **{pos.rr}** · score **{pos.score}** · qty **{pos.qty}**")
            with st.expander("Why?", True):
                for r in pos.reasons:
                    st.write("• " + r)
        else:
            st.info("No setup on the latest candle. Waiting is a position.")
        st.subheader("Latest candle")
        last = pats.iloc[-1]
        st.write(last["names"] or "No named pattern")
        st.subheader("Key levels")
        st.dataframe(levels[["level", "kind", "touches", "strength"]].round(1), hide_index=True, use_container_width=True)
        d = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna() if interval != "day" else df
        if len(d) >= 2:
            fp = floor_pivots(d.high.iloc[-2], d.low.iloc[-2], d.close.iloc[-2])
            st.caption("Floor pivots (prev day): " + " · ".join(f"{k} {v:,.0f}" for k, v in fp.items()))

with tab_opt:
    st.plotly_chart(plot.option_chain_figure(chain, spot, oa), use_container_width=True)
    st.write(f"**Option bias score:** {oa['bias_score']:+.1f} (−3 bearish … +3 bullish)")
    for n in oa["notes"]:
        st.write("• " + n)
    st.write(f"Top call walls (resistance): {oa['top_resistances']} · Top put walls (support): {oa['top_supports']}")
    st.write(f"Largest fresh CE addition at **{oa['max_ce_addition']:.0f}**, PE addition at **{oa['max_pe_addition']:.0f}**")
    st.subheader("Suggested option structure")
    for s in suggest_option_strategy(oa["bias_score"], oa["pcr"], oa["support_wall"] or spot - 200, oa["resistance_wall"] or spot + 200,
                                     spot, step=100 if symbol == "BANKNIFTY" else 50):
        st.info(f"**{s['name']}** — {s['legs']}\n\n{s['why']}")
    st.dataframe(chain, hide_index=True, use_container_width=True)

with tab_flow:
    if len(fii):
        st.plotly_chart(plot.fii_dii_figure(fii.tail(20)), use_container_width=True)
    st.write(f"**Flow bias:** {fb['bias_score']:+.1f} (−2 … +2)")
    for n in fb["notes"]:
        st.write("• " + n)
    st.caption("The morning job appends each day to fii_dii_history.csv (NSE only exposes the latest day); the app reads that file.")

with tab_strat:
    st.markdown("### Strategies built into the engine")
    for k, v in STRATEGIES.items():
        st.write(f"**{k}** — {v}")
    st.markdown("### Candlestick patterns recognised")
    st.dataframe(pd.DataFrame([dict(pattern=k, bias={1: "bullish", -1: "bearish", 0: "neutral"}[b], strength=s) for k, (b, s) in META.items()]),
                 hide_index=True, use_container_width=True)
    st.markdown(f"**Risk rules:** {config.RISK_PER_TRADE_PCT}% capital per trade · min RR {config.MIN_RR} · SL = swing ± 0.25 ATR "
                f"(clamped 0.7–2.5 ATR) · TP1 = next S/R (≥1R) else 1.5R · TP2 = 3R.")

with tab_bt:
    if st.button("Run backtest on loaded candles"):
        t, s = run_backtest(df, strategy, capital=capital)
        if t.empty:
            st.warning("No trades generated.")
        else:
            st.json({k: float(v) if hasattr(v, "item") else v for k, v in s.items()})
            st.line_chart(t.set_index("exit_time").R.cumsum(), height=220)
            st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption("Technical signals only (no historical option/FII data). Demo-mode results are meaningless — synthetic data.")

with tab_tv:
    tvsym = st.text_input("TradingView symbol", plot.TV_SYMBOLS.get(symbol, "NSE:NIFTY"))
    tvint = {"5minute": "5", "15minute": "15", "30minute": "30", "60minute": "60", "day": "D"}[interval]
    components.html(plot.tradingview_embed_html(tvsym, tvint), height=640)
    st.info("TradingView's embeddable chart is view-only; outside code can't draw on it. Copy the script below into "
            "TradingView's Pine Editor (Add to chart) to see the same S/R levels and the long/short box on your real TradingView chart.")
    st.code(plot.pine_script(levels, shown[-1:] if shown else [], f"TradeDesk {symbol}"), language="javascript")
