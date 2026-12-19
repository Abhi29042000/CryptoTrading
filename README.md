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
| `data/kite_client.py` | Zerodha Kite Connect candles/LTP, token validation, cached instruments |
| `data/kite_option_chain.py` | **Primary option chain**: `kite.instruments("NFO")` + batched `kite.quote()` (≤500/call), change-in-OI vs saved baseline, lot size, spot |
| `data/oi_snapshots.py` | Per-day OI baseline `data/snapshots/oi_YYYY-MM-DD.parquet` + `compute_oi_change` |
| `data/nse.py` | FII/DII cash flows, participant-wise F&O OI (NSE archive), and a **fallback-only** NSE option chain (logs a warning when used) |
| `data/cache.py`, `data/instruments.py` | Parquet dataset cache; every dataset stores `fetched_at` in a `.meta.json` sidecar |
| `data/trading_calendar.py`, `holidays.csv` | IST trading calendar (weekends + NSE holidays), market-hours helpers |
| `data/live.py` | Live-mode loader for the app (market-hours polling logic, cache-first outside hours, Kite→NSE fallback) |
| `data/retry.py` | Retry with exponential backoff for every network call |
| `jobs/morning.py` | The 08:45 IST pre-market job (see below) |
| `scheduling/` | crontab, Windows Task Scheduler XML, systemd timer |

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

Optional: `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` make the morning job send its report to Telegram.

### What the app does in Live mode
| Time (IST) | Behaviour |
|---|---|
| 09:15-15:30, trading day | Candles + option chain re-fetched from Kite every **60 s** (`st.cache_data(ttl=60)` + `streamlit-autorefresh`). Sidebar shows a green "refreshing" badge. |
| After 15:30 | One live fetch (the morning cache doesn't contain today's session). **No polling.** |
| Before 09:15, weekends, holidays | Reads the morning job's cache; **no polling**. A tab left open wakes itself once at 09:15. |
| Any time | **Red banner** if any dataset's `fetched_at` is older than the start of the previous trading day, or was never fetched. If Kite fails, cached candles are shown with a warning; if the Kite chain fails, the NSE chain is used as a logged fallback. |

Demo mode is unchanged and needs no credentials, network or Kite package.

## Daily routine

| Time | Who | What |
|---|---|---|
| ~08:30 | **You** | Log in to Kite (login URL → `request_token` → `set_session`) and export the new `KITE_ACCESS_TOKEN`. Login is manual on purpose: nothing here automates login or TOTP. |
| 08:45 | Scheduler | `python -m jobs.morning` (trading days only) |
| 09:15-15:30 | App | Reads the cache, polls Kite every 60 s |

If the token is missing/expired the job prints the login URL and exits with code **2**; just log in and run `python -m jobs.morning` again (before 09:15, so the OI baseline is still the previous close).

### Morning job
```bash
python -m jobs.morning              # normal run
python -m jobs.morning --dry-run    # fetches (read-only) but writes NOTHING and sends nothing; prints the report
python -m jobs.morning --force      # run on a weekend/holiday or after 09:15 (baseline then saved from live OI - use with care)
python -m jobs.morning --symbols NIFTY BANKNIFTY
```
Steps (each logged, each failure-tolerant; the report lists any that failed):
1. validate the Kite token → 2. refresh instruments cache → 3. daily (60 d) + 15-min (last 12 sessions) candles → cache
4. FII/DII cash flows + participant-wise F&O OI → `fii_dii_history.csv`, `fii_dii_deriv_history.csv` (de-duplicated)
5. save the OI baseline snapshot → 6. S/R, floor pivots, option bias, flow bias → `reports/YYYY-MM-DD.md` (+ Telegram)

Exit codes: `0` ok (or non-trading day), `1` some step failed, `2` Kite token expired. Logs go to stdout and `logs/morning.log`.

**How change-in-OI works.** Kite quotes carry no "previous OI", so `ce_chg_oi`/`pe_chg_oi` = current OI − the day's baseline. The baseline is taken pre-market (Kite still reports the previous close's OI) and stored once per day, never overwritten. The morning report diffs against the *previous* snapshot, i.e. it shows yesterday's session change. Without a snapshot the change is shown as 0 (never the full OI) and the app warns.

**Holidays.** `holidays.csv` ships with fixed-date holidays + Good Friday only. **Add the year's lunar/festival holidays from NSE's trading-holiday circular** - the job warns when a year has no entries.

### Scheduling
Ready-to-use files in [`scheduling/`](scheduling/) (edit the paths first):
* **cron** - `scheduling/crontab.txt`: `CRON_TZ=Asia/Kolkata` + `45 8 * * 1-5`
* **Windows Task Scheduler** - `schtasks /Create /TN "TradeDesk\Morning" /XML scheduling\tradedesk-morning.xml` (set the PC time zone to IST)
* **systemd** - `scheduling/tradedesk-morning.{service,timer}`, `OnCalendar=Mon..Fri 08:45:00 Asia/Kolkata`

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
Covers pattern detection (hand-built candles), S/R clustering, floor pivots, max pain / option bias, OI-baseline logic, Kite chain batching, holiday skipping, retry/backoff, cache freshness, scheduling files, live-mode phases, the Streamlit demo app, and the morning job with mocked Kite/NSE.

## Not included on purpose
Automatic order placement. Wire `KiteConnect.place_order` to `Position` yourself only after paper-trading
the signals; SEBI/exchange rules on algo trading apply to automated order flow.
