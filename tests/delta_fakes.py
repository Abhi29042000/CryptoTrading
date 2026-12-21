"""Mocked HTTP for the Delta client: a fake requests.Session that behaves like the verified live API
(candle `time` = open time, start/end inclusive, newest-first, future windows padded with zero-volume candles)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

NOW = datetime(2026, 12, 21, 5, 44, 58, tzinfo=timezone.utc)      # 05:30 candle still forming; last closed = 05:15
NOW_TS = int(NOW.timestamp())


class FakeResp:
    def __init__(self, status: int = 200, body: Any = None, headers: dict | None = None, text: str = ""):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, text

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok(result: Any) -> FakeResp:
    return FakeResp(200, {"success": True, "result": result})


def candle_rows(start: int, end: int, res_s: int, base: float = 45000.0, now_ts: int = NOW_TS) -> list[dict]:
    """What the exchange returns for [start, end]: every open time in range, newest first; future ones flat/zero volume."""
    rows = []
    t = start - start % res_s
    if t < start:
        t += res_s
    while t <= end:
        if t > now_ts:                                            # placeholder padding (verified live behaviour)
            rows.append(dict(time=t, open=base, high=base, low=base, close=base, volume=0))
        else:
            k = (t // res_s) % 50
            px = base + k * 10
            rows.append(dict(time=t, open=px, high=px + 20, low=px - 20, close=px + 5, volume=100 + k))
        t += res_s
    return rows[::-1]


class FakeSession:
    """routes: path-suffix -> callable(params) -> FakeResp | list of responses to pop in order."""

    def __init__(self, routes: dict[str, Any] | None = None):
        self.routes = routes or {}
        self.calls: list[dict] = []

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, timeout: float | None = None):
        self.calls.append(dict(url=url, params=dict(params or {}), headers=dict(headers or {})))
        for suffix, h in self.routes.items():
            if url.split("?")[0].endswith(suffix) or (suffix.startswith("candles:") and url.endswith("/history/candles")
                                                       and (params or {}).get("symbol", "").startswith(suffix.split(":", 1)[1])):
                if isinstance(h, list):
                    r = h.pop(0)
                    return r(params) if callable(r) else r
                return h(params) if callable(h) else h
        raise AssertionError(f"unexpected GET {url} {params}")

    def post(self, *a, **k):                                     # pragma: no cover - must never be reached
        raise AssertionError("POST must never be called")


def candle_server(res_s: int = 900, base: float = 45000.0) -> Callable[[dict], FakeResp]:
    return lambda p: ok(candle_rows(int(p["start"]), int(p["end"]), res_s, base))


def ticker_payload(**over: Any) -> dict:
    d = {"symbol": "BTCUSD", "close": 45580.0, "mark_price": "45581.6", "funding_rate": "0.0055", "oi_contracts": "936361",
         "oi": "936.361", "oi_value_usd": "42695439.79", "spot_price": "45597.2", "timestamp": 1797831895861325,
         "quotes": {"best_bid": "45579.5", "best_ask": "45580"}}
    d.update(over)
    return d
