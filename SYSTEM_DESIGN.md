# TradeDesk (BTCUSD) — how the system is designed today

Written 29 Dec 2026 as a hand-over note for improving the system. It describes what exists, not what is planned.
Nothing here is financial advice. All trading is **paper or Delta Exchange India TESTNET (demo money)**.

## 1. What it is

A Python system for a beginner trader practising BTCUSD perpetuals on 15m candles. It does three jobs:

1. **Finds setups** with rule-based strategies on closed candles.
2. **Tells the user** (Telegram + the Streamlit app) when a setup is forming, confirmed, refused or invalidated.
3. **Records every confirmed setup as a simulated trade** in a SQLite journal, with entry, stop, target and result.

It never decides to trade for the user. A real (testnet) order needs a human tick-box plus a button in the app.

## 2. Hard safety rules (do not break these)

- `worker.py` **never places, changes or cancels an order**. No notification feature may either.
- `DeltaClient` is GET-only. The only order code is `data/delta_trader.py` (`DeltaTestnetTrader`). It refuses unless the
  environment is `testnet` and the host ends `testnet.deltaex.org`, and it needs `confirmed=True`. It also enforces one open
  position, the leverage cap from `risk.max_leverage`, stop/target side checks and a price-drift guard.
- No API keys or tokens in code, config, logs or messages. Telegram uses `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` environment
  variables only. The bot answers only the configured chat. Its buttons only write a decision to the journal.
- Confirmation rules, the ADX chop filter and the risk limits are not to be loosened without a tested reason.

## 3. Folder map

| Path | Role |
|---|---|
| `config/delta.yaml` | Every setting: exchange, fees, risk, strategies, chop filter, backtest, paper, worker. Loaded by `data/delta_settings.py` into frozen dataclasses. |
| `data/` | `delta_client.py` (public REST, GET-only, `load_market` with a parquet cache), `feeds.py` (live/replay/static feeds), `delta_trader.py` (the only order code, testnet only), `delta_settings.py`. |
| `analysis/` | Indicators (`ema`, `atr`, `rsi`, `adx`, VWAP + bands), candlestick `patterns.py`, support/resistance `levels.py`, `trendlines.py`, `crypto_flows.py` (funding / open-interest score adjustment). |
| `strategy/` | `engine.py` (shared `Position`, `_plan`, stop/target planning), `crypto_engine.py` (the BTC strategies, confirmation, filters), `risk_crypto.py` (sizing + risk gates), `crypto_sim.py` (fills, fees, funding), `backtest_crypto.py`. |
| `paper/` | `journal.py` (SQLite: trades, decisions, alerts…), `runner.py`, `catchup.py` (back-fills what happened while the worker was off), `stats.py`. |
| `alerts/` | `format.py` (message text), `outbox.py` (queue, dedupe, tiers), `telegram_api.py`, `telegram_bot.py` (buttons + commands), `digest.py`, `store.py`. |
| `charts/` | Plotly chart + PNG snapshot (kaleido) for alerts. |
| `worker.py` | The 24/7 loop (section 5). |
| `crypto_app.py` | Streamlit app: chart, signals, backtest, paper journal, manual testnet order. (`app.py` is the older NSE/India-options app.) |
| `tests/` | About 480 pytest tests. 12 are currently stale (section 8). |

## 4. Strategies

Defined in `strategy/crypto_engine.py` (`CRYPTO_STRATEGIES`, `_trigger()`). Each looks only at the **latest closed candle** and may
return a `Position` (side, entry, stop, target 1/2, R:R, score, reasons, optional trailing distance).

| Strategy | Idea |
|---|---|
| `trend_pullback` | Trade with the EMA trend after a pullback to EMA20/support, with a candle pattern. |
| `breakout` | Strong-body close through support/resistance on above-average volume. |
| `reversal` | Reversal candle pattern (hammer, engulfing, star…) at a support/resistance level. |
| `vwap_pullback` | Price trending on one side of VWAP dips back to it; rejection candle closes away. Target is the 1.5-sigma VWAP band. |
| `momentum` | Close breaks the last 6 bars' high/low with the EMA20/50 trend and a strong body. Exits on a 1-ATR trailing stop. |

The active list is `strategy.strategies` in `delta.yaml` (currently all five).

## 5. From candle to alert (the worker loop)

Every 30–60 s `worker.py` does:

1. Poll Delta candles, drop the forming candle (`closed_only`), check for stale data.
2. **Once per newly closed candle** (deduplicated in SQLite across restarts), for each strategy:
   risk gates (one position at a time, daily loss limit, max trades per day, cooldown) -> `crypto_signal_detail()` ->
   a `SignalOutcome` with a **stage**:
   `none` / `forming` / `not_confirmed` / `not_tradeable` / `confirmed`.
3. `confirmed` is validated against the live price, sized by `risk_crypto`, logged as a paper trade, and alerted.
   Other stages are sent as lower-priority alerts (tiered, with dedupe and suppression).
4. Pending trades are re-checked each poll; an "invalidated" message is sent if they die before entry.
5. On the first poll after a gap, `paper/catchup.py` replays the missed candles and records trades **as if the worker had run**
   (idempotent, records only, one digest message).

## 6. Confirmation and filters (the part that decides almost everything)

A trigger candle is **not** an entry. The very next candle gets one chance to confirm. All 7 rules, checked in this order, first failure reported:

1. **direction** — the candle closes in the trade direction (bullish for long).
2. **follow_through** — its close is beyond the trigger candle's close.
3. **stop_touched** — it never touched the trigger's stop.
4. **vwap** — it closes on the right side of VWAP.
5. **ema20** — it closes on the right side of EMA20.
6. **extended** — entry (this close) is no more than 3 ATR from the stop (`atr_stop_clamp[1]`).
7. **reward** — the target still pays at least `min_rr` (1.5R).

Entry = the confirmation candle's close. Stop and target stay where the **trigger** put them.

After confirmation, two **tradeable filters** can still drop it (stage `not_tradeable`):
- **chop**: ADX < 18, or more than 6 VWAP crosses in the UTC day (the count never decreases within the day).
- **score**: below `min_score` (2.0) after the funding/open-interest adjustment.

## 7. Risk, sizing and simulation

- `risk_crypto.py`: risk 1% of capital per trade (stop distance plus round-trip fees), whole contracts only (1 contract = 0.001 BTC),
  leverage default 2x / hard cap `max_leverage`, liquidation must be at least 1.5x the stop distance away, one position at a time.
- `crypto_sim.py` (shared by backtest and paper journal): taker 0.05% + GST, slippage 2 bps, funding at settlement times,
  TP1 partial close then breakeven, or a constant-distance trailing stop (momentum), max 96 bars in a trade.
- Backtest: strategies run independently, support/resistance refreshed causally every 24 bars, with a walk-forward split.
  The config's own warning applies: backtests overstate live results.
- Time convention: a candle's index is its **open** time. A candle "at 07:15" closes at 07:30.

## 8. State, known gaps and open items

- **State** lives in `data/crypto/paper_journal.sqlite` (trades UNIQUE on symbol/timeframe/strategy/signal_time/side, so logging is idempotent).
- **Not verified against the real exchange:** Telegram photos/buttons (tested with fakes), real testnet orders, the bracket/trailing
  field names, and the liquidation formula.
- **The worker only runs while the PC is on.** Deployment (Task Scheduler or a free cloud VM) has not been set up.
- **12 tests are stale** because `config/delta.yaml` was edited (`max_leverage` 10, `max_trades_per_day` 10, `min_score` 2.0). The tests still expect 3 / 3 / 3.0.
- The CONFIRMED alert prints "confirmed HH:MM" using the confirmation candle's *open* time (15 min early).
- One unexplained difference between a replay and the live worker on 29 Dec (reward rule), and small stop-level differences on the same trade.

## 9. What the data says so far (41 days, 15m, current rules)

- 362 triggers -> 12 confirmed (3%) -> about 10 trades. First failing rule: direction 56%, extended 17%, vwap 9%, reward 8%, ema20 4%, chop 2%.
- `momentum`: 8 trades, 12% win, -2.1R in the backtest, and negative in every sample so far. `vwap_pullback`: 2 trades, both wins (+4.1R).
  `breakout`, `reversal`, `trend_pullback`: no tradeable signals in 41 days.
- The VWAP-cross limit of 6 was an untested guess; limit 6 tested best of the variants tried, but on a tiny sample.
- Confirming on 5m candles instead of 15m gave the same total R (about +2.1), so it is not a fix for "extended" rejections.
- Live paper trades so far: 3 back-filled, 1 win and 2 losses (-$43.51). The sample is far too small to judge anything.

## 10. Ideas worth considering (none built yet)

1. Collect 30–50 live paper trades before tuning anything; change one thing at a time.
2. Drop or demote `momentum`; keep `breakout`/`reversal` as observation-only.
3. A pullback-entry strategy for fast moves (wait for a retrace instead of entering on confirmation).
4. A separate trend-following strategy module (EMA 7/21 + Supertrend + MACD + 4h EMA200). It needs its own simulator for
   Supertrend trailing and indicator exits. A plan is awaiting approval.
5. A worker-health banner, a monthly-return line in the digest, a manual practice order from the chart, and the deployment script.
