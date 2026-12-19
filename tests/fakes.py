"""Hand-rolled fakes for Kite Connect so tests never touch the network."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

import pandas as pd


class TokenException(Exception):
    """Same class name kiteconnect.exceptions.TokenException has (the code matches on the name)."""


class FakeKite:
    def __init__(self, n_strikes: int = 300, expiries=(date(2026, 12, 22), date(2026, 12, 29)), spot: float = 24000.0,
                 token_ok: bool = True, oi_fn=None, fail_quote_times: int = 0):
        self.n_strikes, self.expiries, self.spot, self.token_ok = n_strikes, expiries, spot, token_ok
        self.oi_fn = oi_fn or (lambda strike, side: int(100_000 + abs(strike - spot) * -5 + (1000 if side == "CE" else 2000)))
        self.quote_calls: list[int] = []
        self.instrument_calls = 0
        self.fail_quote_times = fail_quote_times

    # --- API surface used by the project -------------------------------------------------------
    def login_url(self) -> str:
        return "https://kite.zerodha.com/connect/login?api_key=fake"

    def profile(self):
        if not self.token_ok:
            raise TokenException("Incorrect `api_key` or `access_token`.")
        return {"user_id": "AB1234"}

    def _strikes(self):
        base = int(self.spot // 50 * 50)
        return [base + 50 * (i - self.n_strikes // 2) for i in range(self.n_strikes)]

    def instruments(self, exchange: str):
        self.instrument_calls += 1
        if exchange == "NSE":
            return [{"instrument_token": 256265, "tradingsymbol": "NIFTY 50", "name": "NIFTY 50", "segment": "INDICES",
                     "instrument_type": "EQ", "strike": 0.0, "expiry": None, "lot_size": 0},
                    {"instrument_token": 260105, "tradingsymbol": "NIFTY BANK", "name": "NIFTY BANK", "segment": "INDICES",
                     "instrument_type": "EQ", "strike": 0.0, "expiry": None, "lot_size": 0},
                    {"instrument_token": 257801, "tradingsymbol": "NIFTY FIN SERVICE", "name": "NIFTY FIN SERVICE",
                     "segment": "INDICES", "instrument_type": "EQ", "strike": 0.0, "expiry": None, "lot_size": 0}]
        rows = []
        for sym, lot in (("NIFTY", 75), ("BANKNIFTY", 30), ("FINNIFTY", 65)):
            for exp in self.expiries:
                for k in self._strikes():
                    for side in ("CE", "PE"):
                        rows.append({"instrument_token": len(rows) + 1000, "tradingsymbol": f"{sym}{exp:%y%m%d}{k}{side}",
                                     "name": sym, "segment": "NFO-OPT", "instrument_type": side, "strike": float(k),
                                     "expiry": exp, "lot_size": lot})
        rows.append({"instrument_token": 1, "tradingsymbol": "NIFTYFUT", "name": "NIFTY", "segment": "NFO-FUT",
                     "instrument_type": "FUT", "strike": 0.0, "expiry": self.expiries[0], "lot_size": 75})
        return rows

    def ltp(self, keys):
        return {k: {"last_price": self.spot} for k in keys}

    def quote(self, keys):
        self.quote_calls.append(len(keys))
        if len(self.quote_calls) <= self.fail_quote_times:
            raise ConnectionError("temporary network error")
        assert len(keys) <= 500, "Kite rejects quote() with more than 500 instruments"
        out = {}
        for k in keys:
            m = re.match(r"^[A-Z]+(\d{6})(\d+)(CE|PE)$", k.split(":")[1])
            strike, side = float(m.group(2)), m.group(3)
            out[k] = {"oi": self.oi_fn(strike, side), "last_price": 10.5}
        return out

    def historical_data(self, token, frm, to, interval):
        step = {"day": timedelta(days=1), "15minute": timedelta(minutes=15)}[interval]
        n = 40 if interval == "day" else 6 * 25
        t0 = datetime(2026, 12, 18, 15, 15) - step * (n - 1)
        return [{"date": t0 + step * i, "open": 100 + i, "high": 101 + i, "low": 99 + i, "close": 100.5 + i, "volume": 1000}
                for i in range(n)]
