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
