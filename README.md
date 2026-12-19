# TradeDesk

Analysis + signal system for Indian index trading (NIFTY / BANKNIFTY / FINNIFTY).

| Module | What it does |
|---|---|
| `analysis/patterns.py` | 21 candlestick patterns, trend-aware (hammer vs hanging man, etc.) |
| `analysis/levels.py` | Swing-pivot clustering → support/resistance with touch-count strength; floor pivots |
| `analysis/options.py` | PCR, max pain, OI walls, fresh OI additions, directional bias (-3..+3) |
| `analysis/flows.py` | FII/DII net-flow bias (-2..+2) |
| `strategy/engine.py` | 4 strategies → LONG/SHORT plan with entry, SL, TP1, TP2, RR, position size |
| `strategy/backtest.py` | Event-driven backtest in R-multiples with partial exit + breakeven |
| `charts/plot.py` | Plotly chart with S/R, pattern markers, long/short boxes; TradingView embed; Pine Script export |
| `data/kite_client.py` | Zerodha Kite Connect candles/LTP |
| `data/nse.py` | NSE option chain + FII/DII (unofficial endpoints) |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py          # starts in Demo mode with synthetic data
```

## Live mode
```bash
export KITE_API_KEY=...  KITE_API_SECRET=...
python -c "from data.kite_client import KiteData; print(KiteData().login_url())"
# log in, copy request_token from the redirect URL, then:
python -c "from data.kite_client import KiteData; print(KiteData().set_session('REQUEST_TOKEN'))"
export KITE_ACCESS_TOKEN=<printed token>      # valid until ~6 AM next day
streamlit run app.py   # choose "Live (Zerodha + NSE)"
```

## Not included on purpose
Automatic order placement. Wire `KiteConnect.place_order` to `Position` yourself only after paper-trading
the signals; SEBI/exchange rules on algo trading apply to automated order flow.
