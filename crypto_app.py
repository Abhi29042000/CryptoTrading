"""Streamlit UI for the Delta India BTC perpetual market (paper journal; manual-confirm orders ONLY on the Delta testnet).
Called from app.py when the sidebar market is 'Crypto (Delta India)'."""
from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import crypto_flows
from analysis.levels import support_resistance
from analysis.patterns import detect_patterns
from charts import plot
from data import delta_client as dclient
from data import synthetic
from data.delta_trader import DeltaTrader, TradeRefused
from data.delta_settings import load_settings
from paper import runner, stats as pstats
from alerts.store import AlertStore
from paper.journal import Journal, db_path_for
from paper.sample import bars_needed, generate_sample_trades
from strategy import backtest_crypto as bt
from strategy import risk_crypto as rc
from strategy.crypto_engine import CRYPTO_STRATEGIES, build_crypto_context, crypto_signal_ex

log = logging.getLogger(__name__)
MARKET_LABEL = "Crypto (Delta India) - BTC perpetual"


@st.cache_data(ttl=load_settings().live.poll_seconds, show_spinner="Loading Delta candles…")
def _load_live(resolution: str, bars: int, environment: str):
    s = load_settings(environment=environment)
    client = dclient.DeltaClient(s)
    load = dclient.load_market(client, resolution, bars)
    try:
        tick = client.ticker()
    except Exception as exc:  # noqa: BLE001 - ticker is optional; candles still work
        log.warning("ticker unavailable: %s", type(exc).__name__)
        tick = None
    try:
        forming = client.forming_candle(resolution)           # drawn only; never used for signals
    except Exception as exc:  # noqa: BLE001
        log.warning("forming candle unavailable: %s", type(exc).__name__)
        forming = None
    return load, tick, forming


@st.cache_data(ttl=600, show_spinner="Building demo data…")
def _load_demo(resolution: str, bars: int):
    return synthetic.make_btc(bars, freq=resolution.replace("m", "min") if resolution.endswith("m") else resolution)


@st.cache_resource(max_entries=6, show_spinner=False)
def _analysis(key, _df, _s):
    """Indicators, patterns and S/R are recomputed once per closed candle (or setting change), not on every 30 s poll / widget click."""
    return build_crypto_context(_df, _s), detect_patterns(_df), support_resistance(_df)


def is_new_bar(state, key: str, value) -> bool:
    """True the first time `value` (which includes the last CLOSED candle's open time) is seen under `key`; False on later polls."""
    if state.get(key) == value:
        return False
    state[key] = value
    return True


def _journal(s, demo: bool) -> Journal:
    return Journal(db_path_for(s, demo), s)


def _card(plan: rc.TradePlan, s) -> None:
    (st.success if plan.side == "LONG" else st.error)(f"**{plan.strategy} · {plan.side}** @ {plan.entry:,.1f}  (score {plan.score:+.1f})")
    c1, c2, c3 = st.columns(3)
    c1.metric("Stop loss", f"{plan.sl:,.1f}", f"{plan.stop_distance / plan.entry * 100:.2f}% away", delta_color="off")
    c2.metric("TP1 / TP2", f"{plan.tp1:,.1f} / {plan.tp2:,.1f}")
    c3.metric("Reward : risk", f"{plan.rr}")
    c4, c5, c6 = st.columns(3)
    c4.metric("Leverage", f"{plan.leverage:g}x (cap {s.risk.max_leverage:g}x)")
    c5.metric("Notional", f"${plan.notional:,.0f}")
    c6.metric("Margin used", f"${plan.margin:,.0f}")
    c7, c8, c9 = st.columns(3)
    c7.metric("Liquidation (est.)", f"{plan.liquidation_price:,.1f}", f"{plan.liq_distance_pct:.1f}% away", delta_color="off")
    c8.metric("Contracts", f"{plan.contracts} × {plan.contract_value} BTC")
    c9.metric("Risk (1R)", f"${plan.risk_usd:,.2f}")
    if getattr(plan, "trail_distance", 0):
        st.info(f"Trailing stop: follows the best price by {plan.trail_distance:,.1f} (≈1 ATR); starts at the stop above and never loosens. "
                f"TP {plan.tp1:,.1f} is only a far safety target.")
    st.caption(f"Fees: entry ${plan.fees_entry:,.2f} + exit at stop ${plan.fees_exit_sl:,.2f} = ${plan.fees_roundtrip_at_sl:,.2f} (incl. GST) · "
               f"slippage est. ${plan.slippage_est:,.2f} · effective leverage {plan.effective_leverage:.2f}x · funding extra while held")
    with st.expander("Why?", True):
        for r in plan.reasons:
            st.write("• " + r)


def _execute_panel(plan: rc.TradePlan, s) -> None:
    """Manual-confirm order entry. Testnet = demo money. Production = REAL money: also needs TRADEDESK_LIVE_ORDERS=1 and a typed 'LIVE'."""
    key = f"{plan.strategy}-{plan.side}-{plan.time}"
    live = s.environment == "production"
    with st.expander("🔴 Send to Delta PRODUCTION (REAL MONEY)" if live else "🧪 Send to Delta TESTNET (demo money)", False):
        try:
            trader = DeltaTrader(s)
        except TradeRefused as exc:
            st.info(str(exc))
            return
        if not trader.has_keys:
            st.info(f"Set DELTA_API_KEY and DELTA_API_SECRET ({'production, trade permission' if live else 'testnet'} keys) and reload.")
            return
        st.caption(f"Market order for {plan.contracts} contract(s) at {plan.leverage:g}x with stop {plan.sl:,.1f} and take-profit (TP1) {plan.tp1:,.1f}. "
                   "One position at a time is checked against the exchange. TP2 / partial exits are not replicated.")
        ok = st.checkbox("I have reviewed the chart, levels and risk, and want to send this order", key=f"ok-{key}")
        typed = st.text_input("Type LIVE to confirm a REAL-MONEY order", key=f"live-{key}") == "LIVE" if live else True
        if live:
            st.warning(f"REAL MONEY. Cap: {trader._live_max_contracts} contract(s). Create data/crypto/KILL on the server to block new entries.")
        if st.button("Send LIVE order" if live else "Send order to testnet", key=f"send-{key}", disabled=not (ok and typed)):
            try:
                res = trader.place_bracket(plan, confirmed=True)
                st.success(f"Order accepted: id {res.get('id') if isinstance(res, dict) else res}")
            except TradeRefused as exc:
                st.warning(f"Refused, nothing sent: {exc}")
            except Exception as exc:  # noqa: BLE001
                log.exception("order failed")
                st.error(f"Order failed ({type(exc).__name__}): {exc}. Check the exchange account before retrying; it may have been accepted.")
        try:
            pos = trader.positions()
            if pos:
                st.write("Open position:", {k: pos[0].get(k) for k in ("size", "entry_price", "liquidation_price", "unrealized_pnl")})
                if st.button("Close position (market, reduce-only)", key=f"close-{key}"):
                    trader.close_position(confirmed=True)
                    st.success("Close order sent.")
        except Exception as exc:  # noqa: BLE001
            st.caption(f"Could not read position: {type(exc).__name__}")


def _alert_banner(store: AlertStore, minutes: int) -> None:
    """Newest worker alert (and any worker health problem) from the shared SQLite file, as a banner above everything."""
    msgs = store.messages(("alert", "confirmed", "setup_forming", "not_confirmed", "not_tradeable", "invalidated",
                           "api_failure", "stale", "paused"), limit=8)
    if msgs.empty:
        return
    msgs["age"] = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(msgs.created_at, utc=True)).dt.total_seconds() / 60
    msgs = msgs[msgs.age <= minutes]
    for r in msgs.head(3).itertuples():
        head = {"alert": "🔔 NEW SETUP", "confirmed": "🔔 CONFIRMED SETUP", "setup_forming": "⏳ SETUP FORMING",
                "not_confirmed": "🚫 NOT CONFIRMED", "not_tradeable": "🚫 NO TRADE", "invalidated": "⚠️ SETUP INVALIDATED",
                "api_failure": "🔴 DATA/API FAILURE", "stale": "🔴 STALE DATA", "paused": "⏸️ ALERTS PAUSED"}[r.kind]
        box = (st.error if r.kind in ("api_failure", "stale") else st.warning if r.kind in ("invalidated", "paused") else
               st.info if r.kind in ("setup_forming", "not_confirmed", "not_tradeable") else st.success)
        box(f"**{head}** · {r.age:.0f} min ago")
        st.code(r.text, language=None)


def render() -> None:
    s0 = load_settings()
    with st.sidebar:
        st.warning("No real-money orders. Paper journal everywhere; manual-confirm orders only on Delta TESTNET (demo money).")
        source = st.radio("Crypto data source", ["Live (Delta India public API)", "Demo (synthetic BTC)"])
        demo = source.startswith("Demo")
        env = st.selectbox("Environment", ["production", "testnet"], index=0 if s0.environment == "production" else 1, disabled=demo)
        tf = st.selectbox("Timeframe", list(s0.session.timeframes), index=list(s0.session.timeframes).index(s0.session.default_timeframe))
        strat_choice = st.selectbox("Strategy", ["all"] + list(CRYPTO_STRATEGIES))
        if strat_choice != "all":
            st.caption(CRYPTO_STRATEGIES[strat_choice])
        capital = st.number_input("Capital (USD)", value=float(s0.risk.default_capital_usd), min_value=100.0, step=500.0)
        st.caption(f"≈ ₹{capital * s0.usd_inr:,.0f} at the fixed ₹{s0.usd_inr:g}/USD in config/delta.yaml")
        # the slider's upper bound IS the hard cap; the engine re-checks it anyway
        leverage = st.slider("Leverage (x)", min_value=0.5, max_value=float(s0.risk.max_leverage),
                             value=float(s0.risk.default_leverage), step=0.5)
        vmode = st.radio("VWAP", ["session", "rolling"], index=0 if s0.session.vwap_mode == "session" else 1, horizontal=True)
        reset_h = st.number_input("VWAP reset hour (UTC)", 0, 23, int(s0.session.vwap_reset_hour_utc), disabled=vmode == "rolling")
        last_n = st.slider("Candles shown", 80, 600, 250)
        journal_on = st.checkbox("Also journal signals from this page", False,
                                 help="Leave OFF when `python worker.py` is running: the worker opens paper trades. Turn ON only if no worker runs.")
        if st.button("🔄 Refresh"):
            st.cache_data.clear()
    s = dataclasses.replace(load_settings(environment=env if not demo else None),
                            session=dataclasses.replace(s0.session, vwap_mode=vmode, vwap_reset_hour_utc=int(reset_h)))
    rc.validate_leverage(leverage, s)

    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=s.live.poll_seconds * 1000, key="crypto_poll")        # 24/7 market: always polling
    except ImportError:
        pass

    # ------------------------------------------------------------------ data
    tick, forming = None, None
    try:
        if demo:
            df = _load_demo(tf, s.session.default_history_bars)
            load = dclient.MarketLoad(df, pd.Timestamp.now(tz="UTC").to_pydatetime(), "live", tf)
            st.info("Demo mode: synthetic BTC candles. Nothing here is market data.")
        else:
            load, tick, forming = _load_live(tf, s.session.default_history_bars, s.environment)
            df = load.df.copy()
            banner = dclient.freshness_banner(load)
            if banner:
                st.error("🔴 " + banner)
            age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(load.fetched_at)).total_seconds()
            st.caption(f"Last updated {load.fetched_at:%H:%M:%S} UTC ({age:.0f}s ago) · polling every {s.live.poll_seconds}s · {load.source} · {s.environment} · "
                       f"signals use CLOSED candles only; the forming candle is drawn but never used")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Data load failed: {type(exc).__name__}: {exc}")
        st.stop()
    if tick is not None:
        df.loc[df.index[-1], "funding_pct"] = tick.funding_rate_pct               # live funding for the newest bar's score
        try:
            crypto_flows.append_history(s.path(s.strategy.flows.history_csv), tick)
        except OSError as exc:
            st.warning(f"Could not write flows history: {exc}")

    fund = df.funding_pct.iloc[-1]
    ctx, pats, levels = _analysis((demo, tf, s.environment, vmode, int(reset_h), str(df.index[-1]), None if pd.isna(fund) else round(float(fund), 6)), df, s)
    journal = _journal(s, demo)
    bar = ctx.index[1] - ctx.index[0]
    now = pd.Timestamp.now(tz="UTC") if not demo else ctx.index[-1] + bar
    _alert_banner(AlertStore(":memory:" if str(journal.path) == ":memory:" else journal.path), s.alerts.banner_minutes)
    if journal_on and is_new_bar(st.session_state, "scan_key", (demo, tf, capital, leverage, ctx.index[-1])):   # first poll after a close
        try:
            r = runner.scan_and_log(journal, df, s, capital, leverage, ctx=ctx, pats=pats)
            if r.new_signals:
                st.toast(f"Journaled {r.new_signals} new signal(s) ({r.taken} taken, {r.rejected} rejected by risk rules)")
        except Exception as exc:  # noqa: BLE001
            log.exception("paper scan failed")
            st.warning(f"Paper journal update failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ KPI row + daily gate
    entries, closed, open_n = journal.gate_state(now, bar)
    day_start = capital + sum(c.pnl_usd for c in closed if c.exit_time < now.normalize())
    gate = rc.gate_check(now, day_start, entries, closed, open_n, s)
    k = st.columns(5)
    k[0].metric("BTCUSD last close", f"{df.close.iloc[-1]:,.1f}")
    k[1].metric("Funding (8h)", f"{df.funding_pct.iloc[-1]:+.4f}%" if pd.notna(df.funding_pct.iloc[-1]) else "n/a")
    oi_chg = crypto_flows.snapshot_at(ctx, len(ctx) - 1, s.strategy.flows.oi_lookback_bars).oi_change_pct
    k[2].metric("Open interest (BTC)", f"{df.oi.iloc[-1]:,.1f}" if pd.notna(df.oi.iloc[-1]) else "n/a", f"{oi_chg:+.2f}%" if oi_chg is not None else None)
    k[3].metric("ADX", f"{ctx.adx.iloc[-1]:.1f}", "chop" if ctx.adx.iloc[-1] < s.strategy.chop.adx_min else "trending", delta_color="off")
    k[4].metric("Trades today (UTC)", f"{sum(1 for e in entries if pd.Timestamp(e).normalize() == now.normalize())} / {s.risk.max_trades_per_day}")
    if not gate:
        st.warning(f"⛔ New signals are blocked: {gate.reason}")

    tab_chart, tab_flow, tab_risk, tab_bt, tab_j, tab_notes = st.tabs(
        ["📊 Chart & signal", "🌊 Funding / OI", "🛡️ Risk rules", "🧪 Backtest", "📒 Paper trades", "ℹ️ Unverified"])

    with tab_chart:
        left, right = st.columns([3, 1])
        trades = journal.trades()
        taken = trades[trades.status.isin(["open", "closed", "pending"])].tail(6)
        taken = taken[taken.timeframe == tf]
        marks = [SimpleNamespace(time=r.signal_time, side=r.side, entry=r.entry, sl=r.sl, tp1=r.tp1, tp2=r.tp2, rr=0) for r in taken.itertuples()]
        with left:
            fig = plot.candle_figure(df, ctx, pats, levels, marks, True, True, True, last_n,
                                     title=f"BTCUSD · {tf} · VWAP {vmode}" + (f" (reset {int(reset_h):02d}:00 UTC)" if vmode == "session" else ""),
                                     skip_weekends=False)
            fills = trades[(trades.timeframe == tf) & trades.status.isin(["open", "closed"]) & trades.entry_time.notna()]
            if len(fills):                                    # paper-trade entries / exits on the main chart
                fig.add_trace(go.Scatter(x=fills.entry_time, y=fills.entry_price, mode="markers", name="Paper entry",
                                         marker=dict(symbol=["triangle-up" if x == "LONG" else "triangle-down" for x in fills.side], size=13,
                                                     color="#2962ff", line=dict(width=1, color="white")),
                                         text=fills.strategy, hovertemplate="%{text} entry %{y:,.1f}<extra></extra>"), row=1, col=1)
                ex = fills[fills.status == "closed"]
                if len(ex):
                    fig.add_trace(go.Scatter(x=ex.exit_time, y=ex.exit_price, mode="markers", name="Paper exit",
                                             marker=dict(symbol="x", size=11, color=["#26a69a" if v > 0 else "#ef5350" for v in ex.net_pnl]),
                                             text=ex.exit_reason + " " + ex.r_multiple.round(2).astype(str) + "R",
                                             hovertemplate="exit %{y:,.1f} %{text}<extra></extra>"), row=1, col=1)
            if forming is not None:                            # in-progress candle: grey, labelled, not part of any calculation
                fig.add_trace(go.Candlestick(x=[forming.name], open=[forming.open], high=[forming.high], low=[forming.low], close=[forming.close],
                                             name="Forming (not used)", increasing_line_color="#9e9e9e", decreasing_line_color="#9e9e9e",
                                             increasing_fillcolor="rgba(0,0,0,0)", decreasing_fillcolor="rgba(0,0,0,0)"), row=1, col=1)
                st.caption(f"Forming {tf} candle opened {forming.name:%H:%M} UTC: last {forming.close:,.1f} (grey; signals wait for its close)")
            st.caption("Zoom: mouse wheel · Pan: drag · Reset: double-click · Draw your own lines with the toolbar (top right) · Slider in the sidebar sets how many candles load.")
            st.plotly_chart(fig, use_container_width=True, config=plot.PLOT_CONFIG)
        with right:
            st.subheader("Latest signal")
            names = list(CRYPTO_STRATEGIES) if strat_choice == "all" else [strat_choice]
            sig_key = (demo, tf, strat_choice, capital, leverage, vmode, int(reset_h), ctx.index[-1])
            if is_new_bar(st.session_state, "sig_key", sig_key):       # evaluate once per closed candle, not on every poll
                out = []
                for name in names:
                    pos, why = crypto_signal_ex(ctx, pats, levels, len(ctx) - 1, name, s)
                    if pos is None:
                        out.append(("skip", why))
                        continue
                    plan = rc.evaluate(pos, capital, leverage, now, entries, closed, open_n, s)
                    out.append(("card", plan) if plan else ("rej", f"**{name} {pos.side}** signal rejected by the risk engine: {plan.reason}"))
                st.session_state["sig_results"] = out
            any_sig = False
            for kind, item in st.session_state.get("sig_results", []):
                if kind == "skip":
                    if item:
                        st.caption("· " + item)
                elif kind == "card":
                    any_sig = True
                    _card(item, s)
                    if not demo and s.environment in ("testnet", "production"):
                        _execute_panel(item, s)
                else:
                    any_sig = True
                    st.warning(item)
            st.caption(f"Evaluated on the candle that opened {ctx.index[-1]:%Y-%m-%d %H:%M} UTC (closed); re-evaluated after the next close.")
            if not any_sig:
                st.info("No setup on the latest closed candle. Waiting is a position.")
            st.caption("Liquidation price is an ESTIMATE from a conservative model; Delta's exact formula is not in its public docs.")

    with tab_flow:
        h = crypto_flows.load_history(s.path(s.strategy.flows.history_csv))
        c1, c2 = st.columns(2)
        c1.line_chart(df["funding_pct"].dropna().tail(last_n), height=220)
        c1.caption("Funding, % per 8h (candle series)")
        c2.line_chart(df["oi"].dropna().tail(last_n), height=220)
        c2.caption("Open interest, BTC (candle series)")
        f = s.strategy.flows
        st.write(f"Funding ≥ {f.funding_elevated_pct}% / {f.funding_extreme_pct}% per 8h penalises longs by {f.funding_elevated_penalty} / {f.funding_extreme_penalty}; "
                 f"the mirror applies to shorts. Price up + OI up: +{f.oi_confirm_bonus}; price up + OI down: −{f.oi_weak_penalty} (mirror for shorts). "
                 f"A signal is dropped if its adjusted score falls below {s.strategy.min_score}.")
        st.caption(f"Ticker snapshots stored in {s.strategy.flows.history_csv}: {len(h)} rows")
        if len(h):
            st.dataframe(h.tail(50), use_container_width=True)

    with tab_risk:
        r = s.risk
        st.markdown(f"""
* **Hard leverage cap {r.max_leverage:g}x** — the slider stops there and `plan_trade` raises `LeverageError` above it.
* **Size from risk:** {r.risk_per_trade_pct}% of capital is lost if the stop hits (price risk + round-trip fees + slippage), converted to whole contracts of {s.exchange.contract_value} BTC; notional ≤ capital × leverage.
* **Liquidation** must be ≥ {r.liq_buffer_multiple}× the stop distance away (and beyond the stop) or the signal is rejected.
* **Daily limits (UTC day):** stop after −{r.daily_loss_limit_pct}% realised, max {r.max_trades_per_day} trades, {r.cooldown_minutes} min cooldown after {r.cooldown_after_consecutive_losses} losses in a row, one position at a time.
* **Stops:** {s.strategy.atr_stop_clamp[0]:g}–{s.strategy.atr_stop_clamp[1]:g} ATR · min RR {s.strategy.min_rr} · chop filter: ADX < {s.strategy.chop.adx_min} or > {s.strategy.chop.max_vwap_crosses} VWAP crosses/session.
* **Fees:** taker {s.fees.taker_rate * 100:.2f}% / maker {s.fees.maker_rate * 100:.2f}% + {s.fees.gst_on_fees * 100:.0f}% GST (GST unverified, kept on the safe side).""")
        st.write("Today:", gate.reason or "trading allowed")

    with tab_bt:
        st.warning(s.backtest.warning)
        if st.button("Run walk-forward backtest on loaded candles (all strategies)"):
            with st.spinner("Backtesting (rule-based, ~10 s per 1,000 bars per strategy)…"):
                st.session_state["crypto_wf"] = bt.walk_forward(df, s, capital=capital, leverage=leverage)
        wf = st.session_state.get("crypto_wf")
        if wf:
            st.caption(f"Train/test split at {wf['split']:%Y-%m-%d %H:%M} UTC · funding from the candle series · slippage {s.backtest.slippage_bps} bps")
            for block, title in (("test", "Out-of-sample (test)"), ("train", "In-sample (train)")):
                st.subheader(title)
                rows = [dict(strategy=k, **r_.stats) for k, r_ in wf[block].items() if r_.stats.get("trades")]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True) if rows else st.info("No trades in this block.")
            ccy = st.radio("Equity curve currency", ["USD", "INR"], horizontal=True)
            col = "equity_usd" if ccy == "USD" else "equity_inr"
            curves = {k: r_.equity[col] for k, r_ in wf["test"].items() if len(r_.equity)}
            if curves:
                st.line_chart(pd.DataFrame(curves).ffill(), height=260)
            pick = st.selectbox("Trade list (out-of-sample)", list(wf["test"]))
            st.dataframe(wf["test"][pick].trades, hide_index=True, use_container_width=True)
            st.caption(f"Bars blocked / signals rejected by risk rules: " + ", ".join(f"{k}: {r_.rejections}" for k, r_ in wf["test"].items()))

    with tab_j:
        trades = journal.trades()
        live_px = float(tick.ltp) if tick is not None else float(df.close.iloc[-1])
        closed_df = trades[trades.status == "closed"]
        overall = pstats.summarize(closed_df)
        n_closed, need = len(closed_df), s.paper.min_closed_trades_for_stats_message
        rd = pstats.readiness(n_closed, need, overall)
        st.caption("Paper trades are opened automatically by the alert worker (`python worker.py ...`); this page only reads them. "
                   "No real order is ever placed.")
        with st.expander("Ready for live?  (statistics only)", expanded=rd["reached"]):
            st.progress(min(n_closed / need, 1.0), text=f"{n_closed} / {need} closed paper trades")
            (st.info if rd["reached"] else st.warning)(rd["message"])
        a, b, c_, d_ = st.columns(4)
        a.metric("Closed trades", n_closed)
        b.metric("Open / pending", int(trades.status.isin(["open", "pending"]).sum()))
        c_.metric("Cancelled / invalidated", int((trades.status == "cancelled").sum()))
        d_.metric("Realised P&L", f"${journal.realised_pnl():,.2f}")

        st.subheader("Open trades (live unrealised P&L)")
        op = trades[trades.status.isin(["open", "pending"])].copy()
        if op.empty:
            st.info("No open paper trades.")
        else:
            sign = op.side.map({"LONG": 1, "SHORT": -1})
            rem = op.remaining_contracts.fillna(op.contracts)
            op["live_price"] = live_px
            op["unrealised_usd"] = (op.net_pnl + (live_px - float(df.close.iloc[-1])) * sign * rem * s.exchange.contract_value).where(op.status == "open")
            op["unrealised_R"] = op.unrealised_usd / op.risk_usd
            st.dataframe(op[["id", "timeframe", "strategy", "side", "status", "signal_time", "entry", "entry_price", "sl", "tp1", "tp2", "contracts",
                             "live_price", "unrealised_usd", "unrealised_R"]].round(2), hide_index=True, use_container_width=True)
            st.caption("'pending' = limit order not yet touched (valid until the next candle close). Unrealised = last closed-candle mark "
                       "adjusted to the live price, net of fees and funding so far.")

        if overall.get("trades"):
            m = st.columns(5)
            m[0].metric("Win rate", f"{overall['win_rate_pct']}%", f"95% CI {overall['win_rate_ci95'][0]}–{overall['win_rate_ci95'][1]}", delta_color="off")
            m[1].metric("Average R", overall["avg_R"], f"95% CI {overall['avg_R_ci95'][0]} – {overall['avg_R_ci95'][1]}", delta_color="off")
            m[2].metric("Expectancy / trade", f"${overall['expectancy_usd']}")
            m[3].metric("Profit factor", overall["profit_factor"])
            curve = pstats.equity_curve(closed_df, capital)
            m[4].metric("Max drawdown", f"${curve.drawdown.max():,.2f}")
            st.subheader("Equity curve (closed trades)")
            st.line_chart(curve.equity, height=220)
            st.subheader("Per strategy")
            st.dataframe(pstats.per_strategy(closed_df), hide_index=True, use_container_width=True)
        st.subheader("Closed trades")
        st.dataframe(closed_df.drop(columns=["reasons"]), hide_index=True, use_container_width=True)
        st.download_button("Download paper trades CSV", trades.to_csv(index=False).encode("utf-8"), "paper_trades.csv", "text/csv")
        st.caption(f"Database: {journal.path} · fills simulated on later CLOSED candles: limit entry (maker fee) when touched, SL first if both are hit in a candle, "
                   f"50% off at TP1 then stop to breakeven, TP2, time stop, slippage on market exits, funding while held.")

        st.divider()
        st.subheader("Sample trades — BACKTEST, not live paper trades")
        st.warning("These rows replay history through the same signal, risk and fill logic. They are labelled BACKTEST, kept in a separate table, "
                   "and never counted in the paper statistics above. Backtests overstate live results.")
        if st.button("Generate sample trades (replay the last 30 days)"):
            with st.spinner("Replaying 30 days of candles (can take about a minute)…"):
                need_bars = bars_needed(s, tf)
                if demo:
                    hist = synthetic.make_btc(need_bars, freq=tf.replace("m", "min") if tf.endswith("m") else tf)
                else:
                    hist = dclient.load_market(dclient.DeltaClient(s), tf, need_bars).df
                generate_sample_trades(journal, hist, s, capital, leverage, s.exchange.symbol, tf)
        sample = journal.backtest_trades()
        if sample.empty:
            st.info("No sample trades yet.")
        else:
            sample = sample[sample.timeframe == tf]
            st.caption(f"{len(sample)} BACKTEST rows · {tf} · generated {sample.created_at.max()}")
            if len(sample):
                st.dataframe(pd.DataFrame([dict(strategy=k, **bt.crypto_stats(g.rename(columns={"r_multiple": "R"}), capital, s.usd_inr, 30.0))
                                           for k, g in sample.groupby("strategy")]), hide_index=True, use_container_width=True)
                st.dataframe(sample, hide_index=True, use_container_width=True)

    with tab_notes:
        st.markdown("""
**Not verified against Delta's official documentation** (see README for the full list):
* Liquidation / bankruptcy price formula and the units of `maintenance_margin`, `isolated_liq_penalty_factor` — the docs list field names only.
* GST on fees, fee tiers/discounts, and whether funding is paid at 00:00/08:00/16:00 UTC with the candle-series value — inferred from live data.
* Funding sign convention (longs pay when positive) — standard for perpetuals, not stated in the docs.""")
