"""Central config. Put secrets in environment variables, never in code."""
import os

KITE_API_KEY = os.getenv("KITE_API_KEY", "")
KITE_API_SECRET = os.getenv("KITE_API_SECRET", "")
KITE_ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN", "")   # regenerated daily after login

# Risk settings used by the strategy engine
RISK_PER_TRADE_PCT = 1.0      # % of capital risked per trade
DEFAULT_CAPITAL = 500_000
ATR_PERIOD = 14
ATR_SL_MULT = 1.5             # stop = entry -/+ ATR * mult (or beyond nearest S/R, whichever is tighter-but-logical)
MIN_RR = 1.5                  # skip setups with reward:risk below this
MIN_SCORE = 3                 # minimum |confluence score| to emit a signal

# ---------------------------------------------------------------- paths / calendar / ops
from datetime import time as _time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(os.getenv("TRADEDESK_CACHE_DIR", BASE_DIR / "cache"))
SNAPSHOT_DIR = Path(os.getenv("TRADEDESK_SNAPSHOT_DIR", BASE_DIR / "data" / "snapshots"))
REPORT_DIR = Path(os.getenv("TRADEDESK_REPORT_DIR", BASE_DIR / "reports"))
HOLIDAYS_CSV = Path(os.getenv("TRADEDESK_HOLIDAYS_CSV", BASE_DIR / "holidays.csv"))
FII_DII_CSV = BASE_DIR / "fii_dii_history.csv"              # cash-market FII/DII net flows
FII_DII_DERIV_CSV = BASE_DIR / "fii_dii_deriv_history.csv"  # participant-wise F&O OI

TIMEZONE = "Asia/Kolkata"
MARKET_OPEN = _time(9, 15)
MARKET_CLOSE = _time(15, 30)
LIVE_REFRESH_SECONDS = 60

# Fallback lot sizes / strike steps (Kite's instrument dump is the source of truth for live lot sizes)
LOT_SIZES = {"NIFTY": 75, "BANKNIFTY": 30, "FINNIFTY": 65}
STRIKE_STEPS = {"NIFTY": 50, "BANKNIFTY": 100, "FINNIFTY": 50}
INDEX_SPOT_SYMBOLS = {"NIFTY": "NSE:NIFTY 50", "BANKNIFTY": "NSE:NIFTY BANK", "FINNIFTY": "NSE:NIFTY FIN SERVICE"}
INDEX_CANDLE_NAMES = {k: v.split(":", 1)[1] for k, v in INDEX_SPOT_SYMBOLS.items()}
KITE_QUOTE_BATCH = 500        # Kite's per-call instrument limit for quote()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# ---------------------------------------------------------------- VWAP intraday strategies
VWAP_BAND_K1, VWAP_BAND_K2 = 1.5, 2.0       # band multipliers (volume-weighted standard deviations)
VWAP_SKIP_FIRST_MINUTES = 5                  # no signal on bars opening before 09:20 IST
VWAP_LAST_SIGNAL_TIME = _time(15, 0)         # no signal on bars opening at/after 15:00 IST
VWAP_MAX_SIGNALS_PER_SIDE = 2                # per session, per side, per strategy
VWAP_MAX_CROSSES = 4                         # chop filter: more than this many VWAP crosses in the session -> no signals
ORB_MINUTES = 15                             # opening-range length
