"""Zerodha Kite Connect wrapper: historical candles + LTP + login helper.

Kite Connect is a paid API (historical data is a separate add-on). Flow:
  1. kc = KiteData(); print(kc.login_url())
  2. Log in in browser -> you are redirected with ?request_token=XXXX
  3. kc.set_session(request_token)  -> access token (valid until ~6 AM next day)
"""
import logging

import pandas as pd

import config
from data import instruments
from data.retry import call_with_retry

log = logging.getLogger(__name__)

try:
    from kiteconnect import KiteConnect
except ImportError:  # keeps demo mode working without the package
    KiteConnect = None


class KiteData:
    def __init__(self, kite=None):
        """`kite` lets tests (or callers with their own session) inject a KiteConnect-compatible object."""
        if kite is not None:
            self.kite = kite
        else:
            if KiteConnect is None:
                raise RuntimeError("pip install kiteconnect")
            self.kite = KiteConnect(api_key=config.KITE_API_KEY)
            if config.KITE_ACCESS_TOKEN:
                self.kite.set_access_token(config.KITE_ACCESS_TOKEN)
        self._inst: dict[str, pd.DataFrame] = {}
        self.write_cache = True      # the morning job turns this off for --dry-run

    def login_url(self) -> str:
        return self.kite.login_url()

    def set_session(self, request_token: str) -> str:
        data = self.kite.generate_session(request_token, api_secret=config.KITE_API_SECRET)
        self.kite.set_access_token(data["access_token"])
        return data["access_token"]

    def token_for(self, exchange: str, tradingsymbol: str) -> int:
        if exchange not in self._inst:
            self._inst[exchange] = instruments.load_instruments(self.kite, exchange, write=self.write_cache)   # daily on-disk cache
        df = self._inst[exchange]
        row = df[df.tradingsymbol == tradingsymbol]
        if row.empty:
            raise ValueError(f"{exchange}:{tradingsymbol} not found")
        return int(row.iloc[0].instrument_token)

    def candles(self, exchange: str, symbol: str, interval="15minute", days=10) -> pd.DataFrame:
        """interval: minute, 3minute, 5minute, 10minute, 15minute, 30minute, 60minute, day"""
        to = pd.Timestamp.now()
        frm = to - pd.Timedelta(days=days)
        raw = call_with_retry(self.kite.historical_data, self.token_for(exchange, symbol), frm, to, interval)
        df = pd.DataFrame(raw).rename(columns={"date": "time"})
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
        return df.set_index("time")[["open", "high", "low", "close", "volume"]]

    def ltp(self, exchange: str, symbol: str) -> float:
        key = f"{exchange}:{symbol}"
        return call_with_retry(self.kite.ltp, [key])[key]["last_price"]

    def validate_token(self) -> bool:
        """True if the access token works. Raises on network trouble; returns False only for auth failures
        (TokenException), so callers can tell 'log in again' from 'Kite unreachable'."""
        try:
            self.kite.profile()
            return True
        except Exception as exc:  # noqa: BLE001
            if any(c.__name__ == "TokenException" for c in type(exc).__mro__):
                return False
            raise
