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
| `config/delta.yaml`, `data/delta_settings.py` | **Crypto:** every Delta-specific number (contract size, tick, fees, margin, funding, risk limits) with a source/verification tag per line |
| `data/delta_client.py` | **Crypto:** read-only Delta India client (GET only): products, paginated candles, ticker (LTP/mark/funding/OI), L2 book; retry/backoff; cache + freshness banner |
| `strategy/risk_crypto.py` | **Crypto risk engine:** hard 3x leverage cap, 1%-risk sizing in whole contracts, liquidation-buffer rejection, daily loss / trades-per-day / cooldown gates |
| `strategy/crypto_engine.py`, `analysis/crypto_flows.py` | **Crypto signals:** trend_pullback, breakout, reversal, vwap_pullback (24/7, UTC VWAP), chop filter, funding + OI score inputs, flows CSV |
| `strategy/crypto_sim.py`, `strategy/backtest_crypto.py` | **Crypto backtest:** fees, slippage, funding, R + USD/INR equity, walk-forward; the fill simulator is shared with the paper journal |
| `alerts/` | **Tiered alerts:** `format.py` the texts, `outbox.py` the SQLite delivery queue (retry with backoff, quiet hours, pause), `store.py` de-duplication and the message log, `channels.py` terminal/sound/desktop/Telegram |
| `paper/` | **Paper trading:** SQLite journal, fill simulation on later candles, win rate / avg R / expectancy / per-strategy stats, N=50 gate |
| `crypto_app.py` | Streamlit page for the crypto market (opened from the sidebar "Market" switch in `app.py`) |
| `jobs/morning.py` | The 08:45 IST pre-market job (see below) |
| `scheduling/` | crontab, Windows Task Scheduler XML, systemd timer |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py          # starts in Demo mode with synthetic data
```

## Crypto (Delta India) - BTC perpetual, paper trading only

```bash
streamlit run app.py     # sidebar: Market -> "Crypto (Delta India) - BTC perpetual"; Demo (synthetic) or Live (public API, no keys needed)
```
* **No real-money orders, ever.** `DeltaClient` refuses every HTTP verb except GET; the "journal" is a local SQLite file (`data/crypto/paper_journal.sqlite`). The only code that sends orders is `data/delta_trader.py`, which refuses to construct unless the environment is `testnet` (demo money).
* **Delta testnet orders (manual confirm):** in the app choose Environment = testnet, set testnet `DELTA_API_KEY` / `DELTA_API_SECRET`, and open "Send to Delta TESTNET" under a signal. It needs a tick-box *and* a button click per order, refuses if the exchange already shows a position or open order (one at a time), re-checks the 3x leverage cap, stop/target sides and a 0.3% price-drift guard, and sends a market entry with an attached stop-loss and TP1. Every order is appended to `data/crypto/testnet_orders.jsonl`. **UNVERIFIED:** only tested against fakes; check the order fields on first real use. The worker never sends orders.
* Optional read-only keys: `DELTA_API_KEY` / `DELTA_API_SECRET` (never logged). `DELTA_ENV=testnet` or `environment:` in `config/delta.yaml` switches production/testnet.
* **Risk rules (all in `config/delta.yaml`, enforced by `strategy/risk_crypto.py`):** leverage hard-capped at 3x (slider max *and* engine rejection); 1% of capital risked per trade including fees and slippage; liquidation must be >= 1.5x the stop distance away; stop after -3% realised in a UTC day; max 3 trades/day; 4 h cooldown after 2 consecutive losses; one position at a time.
* **Candle confirmation (on by default, `strategy.require_confirmation`):** a strategy's trigger candle never produces an entry by itself. The NEXT closed candle must close in the trade direction beyond the trigger close, not touch the stop, stay on the right side of VWAP and EMA20, and leave the entry within the ATR stop clamp with >= `min_rr` left to the target. Entry = the confirmation candle's close; stop and target stay where the trigger put them. On recent BTC data this removes roughly 90% of triggers (the next candle usually goes against them), so expect a few confirmed setups per week on 15m.
* **`momentum` strategy + trailing stop:** closes through the last 6 bars' high/low with the EMA20/50 trend, a >=0.5 ATR body near its extreme, volume >= average. Exits by a 1-ATR trailing stop (starts at the initial stop, only tightens; the paper simulator ratchets it after each bar's stop check); TP is a far 3R safety target. Early live-data sample was slightly negative (about 15 trades) - treat as unproven. The testnet order adds `bracket_trail_amount` (UNVERIFIED field name).
* **Live updates:** the app polls every `live.poll_seconds` (30-60 s). The forming candle is fetched and drawn in grey but never used for signals; signals are evaluated and journaled only on the first poll after a candle closes. The page shows "last updated" and a red stale-data banner if the last candle opened more than 2x the timeframe ago. WebSocket streaming is not implemented (its channels were not readable in the docs, and polling is the fallback anyway).
* Candles: `time` is the candle open time, `start`/`end` are inclusive, newest-first, and the forming candle is returned - the client clamps `end` to now and drops the forming bar, so every bar used is closed. VWAP resets at 00:00 UTC (configurable) or is rolling; there are no weekend gaps. Default timeframes 15m / 1h / 4h.
* **Backtest:** `python -m strategy.backtest_crypto 15m 1500` or the app's Backtest tab; fees (maker/taker + GST), slippage, funding at 00/08/16 UTC, results in R and in USD/INR, max drawdown, trades/day, fees as % of gross profit, and a date-based train / out-of-sample split. **Backtests overstate live results** - treat out-of-sample numbers as an upper bound.
* **Paper journal:** every generated signal is logged (taken or rejected by the risk engine); taken ones are filled and closed by simulating later closed candles. The app shows statistics only; below 50 closed trades it shows progress, and at 50 it states the numbers (with confidence intervals) and nothing more. It never says "ready for live".

### Unverified against Delta's docs (read before trusting the numbers)
Verified from the live public API on 2026-12-21: BTCUSD id 27, linear USD-settled, contract 0.001 BTC, tick 0.5, taker 0.05% / maker 0.02%, 8 h funding interval, candle rules above, 2000 candles/request.
**Not in the official docs** (placeholders in `config/delta.yaml`, flagged `UNVERIFIED`/`INFERRED`):
* the liquidation / bankruptcy price formula (`risk_crypto.liquidation_price` is a conservative model; compare it with the figure Delta shows on a real or demo position);
* units of `maintenance_margin` (read as 0.25%), `initial_margin` (0.5%), `isolated_liq_penalty_factor` (0.0005 live; the docs example shows 0.01) and the margin scaling factors (ignored at these sizes);
* GST on fees (18% assumed, kept on the safe side) and VIP/fee-discount tiers (not modelled);
* funding: unit of the ticker `funding_rate` (read as percent per 8 h), settlement at 00/08/16 UTC (inferred from the FUNDING candle series), sign convention (longs pay when positive), and which rate is applied at settlement;
* the docs contradict themselves on BTCUSD's settlement currency (Definitions table says INR, the API and product JSON say USD) - the API was trusted;
* trading API keys must be whitelisted to Indian IPs per the docs; the optional signed read call is untested against real keys.

## Tiered alerts (what the worker tells you, and when)

A setup is two candles long, so one alert was never enough. The worker now reports three tiers; each is logged to the
alerts table (and the app's banner) even when it is not delivered.

| Tier | When | Delivered |
|---|---|---|
| `setup_forming` | a trigger candle closed - **no entry yet**, the next candle decides | can be switched off; silenced by quiet hours |
| `confirmed` | confirmed **and** sized by the risk engine: the only tradeable tier | always, whatever the hour |
| `not_confirmed` | the trigger failed a confirmation rule, **or** it confirmed and was then dropped (chop, score, price ran away, risk engine) | can be switched off; silenced by quiet hours |

Three different things are kept verbally distinct on purpose, because they call for different actions:
*failed confirmation* (the trigger died), *confirmed, but not tradeable* (confirmation passed, something after it said
no) and *invalidated* (a setup already in the journal died before entry - cancel any resting order).

* **Rich confirmed message:** entry, stop with % distance, TP1 with its R multiple, trailing-stop distance, size,
  leverage, risk in $ and rupees, score, the plain-English reasons, the validity window (the **same**
  `risk.max_price_drift_pct` that `delta_trader` enforces, plus the expiry time), trades used today and today's P&L.
* **Times** are shown in `notifications.timezone` (default Asia/Kolkata). Display only: everything stored, compared or
  de-duplicated stays UTC.
* **Outbox:** alerts are queued in SQLite and retried with exponential backoff, re-sending **only the channels that
  failed**. De-duplicated on `kind|strategy|side|trigger candle`, so a restart mid-delivery never doubles an alert.
* **Quiet hours / pause:** suppressed alerts are **dropped, not queued** - releasing a queue later would hand you a pile
  of setups that died hours ago. Neither can touch the confirmed tier or any health alert, so silence always means
  "nothing happened". While paused, a reminder goes out every `paused_reminder_hours` so a paused worker is never
  mistaken for a quiet market. Pause with `/pause` in Telegram (see below).
* **Chart snapshot** on `setup_forming` and `confirmed` Telegram messages: the last 80 candles with entry / stop / TP boxes,
  trend lines, S/R, EMA and VWAP, drawn by the same `charts/plot.py` as the app. A setup that is only *forming* shows its
  would-be stop and target as dotted lines labelled "if confirmed" - there is no entry yet, so none is drawn. Needs
  `pip install kaleido` plus Chrome or Edge. One persistent renderer starts with the worker (about 5-8 s once, then
  ~0.2-1 s per image). If it cannot start, **one** log line says why and every alert is plain text from then on; a later
  render failure sends that one alert as text. A photo Telegram rejects falls back to text too - a chart problem never
  costs you the alert. A message too long to be a photo caption (1024 chars) goes as text with its buttons, and the photo
  follows on its own channel so a retry can never repeat the text.
* **Buttons on `confirmed` (Telegram):** "Taking it" / "Skip" (and "Open app" if `notifications.bot.app_url` is an
  `https://` URL - Telegram refuses localhost). **They only record your answer** in the journal's `decisions` table; a tap
  changes no trade and sends nothing anywhere. The digest shows taken / skipped / no answer.
* **Commands** (answered within one poll, ~30 s; only from `TELEGRAM_CHAT_ID`, everyone else is ignored silently):
  `/status` worker, feed and gate state - `/last` the last three alerts - `/today` today's counts and P&L -
  `/pause` stop *delivering* informational alerts (evaluation and journaling continue; nothing is queued) -
  `/resume`. Start the worker once after creating the bot; the first poll discards any backlog so an old command
  cannot act. If another program polls the same bot (or a webhook is set), the worker logs it once and retries in 5 min.
* **Daily digest** at `notifications.digest.time` (local), once per day: triggers, confirmed, not-confirmed grouped by the
  rule that failed, confirmed-but-not-tradeable grouped by reason, paper trades and net P&L, taken vs skipped, and progress
  toward the closed-trade gate. Built from the same numbers as `/today`. It is sent even during quiet hours or a pause
  (and says so if paused). A tier you switched off is still counted in it.
* **Worker start / restart** and the feed status line in the heartbeat are health alerts: never suppressed.
* **Distinct sounds** (Windows): confirmed = two rising beeps, forming = one short beep, invalidated = two falling,
  stale / API failure = three low, paused / digest = one low; not-confirmed and heartbeat are silent.
* **Find out if your rules are too strict** - after a few days, group the rejections by the rule that failed:
  ```sql
  SELECT rule, COUNT(*) FROM alerts WHERE kind='not_confirmed' GROUP BY rule ORDER BY 2 DESC;
  ```
  (database: `data/crypto/paper_journal.sqlite`; rules: direction, follow_through, stop_touched, vwap, ema20, extended, reward.)
* **Nothing here can place an order.** The worker, the bot and every alert module have no order code path at all: they do
  not import `data/delta_trader.py`, directly or indirectly (a test starts a clean interpreter and checks), and a second
  test booby-traps every method of the order client and feeds the bot hostile button payloads and commands. Orders still
  come only from the app's tick-box and button.
* **Check the formatting without waiting days for a setup:**
  ```bash
  python worker.py --test-alert          # one sample of every alert kind, fake data, throwaway database
  ```
* All of it is configured under `notifications:` in `config/delta.yaml`.

## trend_follow (research strategy, OBSERVE ONLY by default)

A 15m trend-following module: EMA7/EMA21 cross, 4h close vs 4h EMA200, Supertrend(10,3), MACD, ADX, volume, RSI and extension
checks; the other checks may complete up to K=3 bars after the cross. Stop = the tighter of Supertrend and 1.5 x ATR, then it
trails the Supertrend line and only tightens; it also exits when Supertrend flips or the EMAs cross back. Entry is the NEXT
candle's open. All settings live in the new `trend_follow:` section of `config/delta.yaml` (the existing sections are untouched).

* `mode: observe` (default): one informational "OBSERVED ... OBSERVE ONLY" alert per confirmed setup. Nothing is journaled,
  no buttons. Forming/failed windows are logged (kind `tf_forming`/`tf_not_confirmed`, never sent). Quiet hours and /pause apply.
* `mode: paper`: journaled and alerted like the other strategies (CONFIRMED text, Take/Skip buttons), with its own exit simulation.
* `enabled: false` switches it off. It never places, changes or cancels an order; the worker still never imports order code.
* It needs about 33 days of candles for the 4h EMA200, so the worker gives it its own history (`history_bars`, default 9,600 =
  100 days, cached in `cache/history/`). The other strategies keep the 1,500-candle window. The first start downloads it (public GET).
* Research: `python -m data.history` (12 months), then `python -m strategy.trend_follow_backtest --out reports/trend_follow_backtest.md`.
  On the one year tested it was roughly break-even before luck (75 trades, 28% wins, -0.05R each, profit factor 0.92):
  fewer than 100 trades, so anecdotal. Do not size up on it. Catch-up (below) does not replay trend_follow.
* Safety tests: `tests/test_trend_follow_safety.py` (no order/network imports in the new modules, the worker never loads
  `data/delta_trader.py`, and the existing strategies' results are byte-for-byte unchanged).

## Alert worker + paper trading (run worker and app together)

The worker (`worker.py`) watches one market, tells you when a setup is valid, and tracks it as a **simulated** trade. It never places
real orders (it only uses read-only public endpoints). The Streamlit app is the dashboard on the same SQLite file.

```bash
# terminal 1 - the worker (live Delta data, public API)
python worker.py --market delta --symbol BTCUSD --tf 15m --strategy trend_pullback
#   --strategy all | a comma list; --poll 30..60 (seconds); --leverage (<= 3); --no-sound --no-desktop --no-telegram
# terminal 2 - the app
python -m streamlit run app.py          # choose the Crypto market, open the "Paper trades" tab
# no network / no waiting: synthetic candles fed one at a time, sped up
python worker.py --market demo --replay --strategy all --poll 0 --no-sound --no-desktop --no-telegram
```

Leave the app's "Also journal signals from this page" checkbox **off** while the worker runs, so only the worker opens trades.

How it behaves
- Polls every 30-60 s (`worker.poll_seconds`), drops the forming candle, and evaluates **only the latest closed candle**, once.
- De-duplicates per (symbol, timeframe, strategy, candle close time) in SQLite, so restarts never repeat an alert.
- Before alerting it re-checks the live price: skipped (with the reason logged) if price is more than `worker.max_chase_atr` x ATR beyond
  the entry, or already past the stop or TP1. Risk rules apply: min RR 1.5, leverage <= 3x, liquidation buffer, 3% daily loss,
  3 trades/day, cooldown after 2 losses, one position at a time.
- Every alert opens a paper trade as a **limit order at the entry** (valid `paper.limit_valid_bars` candle(s)); fees (maker on entry), slippage,
  SL-first rule, TP1 = 50% + stop to breakeven, TP2, time stop and funding are simulated on closed candles. If TP1 is reached first or the
  limit is not touched in time, you get an "INVALIDATED" message and the trade is cancelled.
- Also sends a "no setup" heartbeat every `worker.heartbeat_hours`, and warns about stale data or 3 consecutive API failures.
- Channels (all optional, `alerts:` in `config/delta.yaml`): terminal + sound, desktop notification, Telegram (`TELEGRAM_BOT_TOKEN`,
  `TELEGRAM_CHAT_ID` in the environment or `.env`), and a banner in the app.
- The "Paper trades" tab shows open trades with live unrealised P&L, closed trades, equity curve, win rate, avg R, expectancy, profit factor, max
  drawdown, per-strategy breakdown, CSV export, and entry/exit marks on the main chart. The "Ready for live?" panel unlocks at 50 closed paper
  trades and shows statistics only; paper results exclude real slippage and your psychology.
- "Generate sample trades" replays the last 30 days through the same signal and fill logic. Those rows are labelled BACKTEST and stored in a
  separate table; they never count toward the 50-trade gate.

Still unverified against Delta's docs: see the list above (liquidation formula, maintenance margin, funding sign/unit, GST on fees).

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
Crypto tests (mocked HTTP, no network): candle pagination and timestamp boundaries, UTC VWAP reset, leverage-cap enforcement, sizing math, liquidation-buffer rejection, daily loss limit / max trades / cooldown, funding in the backtest, journal fill simulation, the N=50 gate, and the Streamlit crypto page.
Covers pattern detection (hand-built candles), S/R clustering, floor pivots, max pain / option bias, OI-baseline logic, Kite chain batching, holiday skipping, retry/backoff, cache freshness, scheduling files, live-mode phases, the Streamlit demo app, and the morning job with mocked Kite/NSE.

## Not included on purpose
Automatic order placement. Wire `KiteConnect.place_order` to `Position` yourself only after paper-trading
the signals; SEBI/exchange rules on algo trading apply to automated order flow.

## When the worker was not running (catch-up)

A laptop that is off, asleep or offline cannot alert you or place anything. What the worker CAN do afterwards is record what the
system would have done. On its first good poll it replays the candles it missed (from the last candle it handled, at most 72 h
back) through the same signal, risk-gate and paper-fill code, and journals each confirmed setup as a paper trade with
`source = 'backfill'`: entry, stop, target and the simulated outcome. You get ONE records-only Telegram message
("CATCH-UP ... RECORDS ONLY"); nothing is alerted as tradeable and no order is placed (`paper/catchup.py` has no order code).

    python worker.py --market delta --tf 15m --strategy all --env testnet --once --backfill-since "2026-12-28 00:00"

`--backfill-since` is UTC and goes back further than 72 h if the data feed still has the candles. Re-running never duplicates a trade.
Real-time alerts still need the worker running, e.g. on an always-on machine or a small cloud server.
