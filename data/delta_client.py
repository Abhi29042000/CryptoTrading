"""Read-only client for Delta Exchange India (BTC perpetual).

* Public endpoints need no keys: products, candles (paginated), tickers, L2 orderbook.
* Optional read-only keys come from DELTA_API_KEY / DELTA_API_SECRET and are never logged or echoed.
* GET only: `_request` refuses every other HTTP verb, so this class cannot place, edit or cancel an order.
* Candles are normalised to TradeDesk's OHLCV frame: UTC tz-aware DatetimeIndex (candle OPEN time), ascending,
  columns open/high/low/close/volume (volume in contracts), forming candle dropped.

Exchange facts (candle `time` = open time, inclusive start/end, newest-first, forming candle returned, future-padded
windows) were verified against the live API; see the comments in config/delta.yaml.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

from data import cache as dcache
from data import retry as _retry
from data.delta_settings import DeltaSettings, load_settings

log = logging.getLogger(__name__)
OHLCV = ["open", "high", "low", "close", "volume"]


class DeltaError(Exception):
    """Base class."""


class DeltaClientError(DeltaError, ValueError):
    """4xx / unusable request. Subclasses ValueError so data.retry treats it as NON-retryable."""


class DeltaServerError(DeltaError):
    """5xx, malformed body or transport trouble: retryable."""


class DeltaRateLimitError(DeltaError):
    """HTTP 429: retryable (we also wait for X-RATE-LIMIT-RESET)."""


class ReadOnlyViolation(DeltaError):
    """Raised if anything other than GET is attempted."""


@dataclass(frozen=True)
class Ticker:
    symbol: str
    ltp: float
    mark_price: float
    funding_rate_pct: float          # percent per 8h interval (see config/delta.yaml funding.rate_unit)
    oi_contracts: float
    oi_btc: float
    oi_value_usd: float
    spot_price: float
    best_bid: float | None
    best_ask: float | None
    exchange_time: datetime          # UTC
    fetched_at: datetime             # UTC


@dataclass
class MarketLoad:
    """Result of load_market(): candles + flow columns, with provenance for the freshness banner."""
    df: pd.DataFrame
    fetched_at: datetime
    source: str                      # "live" | "cache"
    resolution: str
    warning: str | None = None


def _f(x: Any, default: float | None = None) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DeltaClient:
    def __init__(self, settings: DeltaSettings | None = None, session: requests.Session | None = None,
                 api_key: str | None = None, api_secret: str | None = None,
                 clock: Callable[[], datetime] = utcnow) -> None:
        self.s = settings or load_settings()
        self._http = session or requests.Session()
        self._key = api_key if api_key is not None else os.getenv("DELTA_API_KEY", "")
        self._secret = api_secret if api_secret is not None else os.getenv("DELTA_API_SECRET", "")
        self._clock = clock
        self._last_call = 0.0

    def __repr__(self) -> str:                                   # never expose secrets
        return f"DeltaClient(env={self.s.environment!r}, keys={'set' if self._key else 'none'})"

    @property
    def has_keys(self) -> bool:
        return bool(self._key and self._secret)

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, params: dict[str, Any] | None = None, signed: bool = False) -> Any:
        if method.upper() != "GET":
            raise ReadOnlyViolation(f"{method} refused: this client is read-only and never places orders")
        url = f"{self.s.base_url}{self.s.api_prefix}{path}"
        return _retry.call_with_retry(self._get_once, url, path, params or {}, signed,
                                      attempts=self.s.http.retry_attempts)

    def _get_once(self, url: str, path: str, params: dict[str, Any], signed: bool) -> Any:
        gap = self.s.http.min_seconds_between_requests - (time.monotonic() - self._last_call)
        if gap > 0:
            _retry._sleep(gap)
        headers = {"User-Agent": self.s.http.user_agent, "Accept": "application/json"}
        if signed:
            headers.update(self._auth_headers("GET", f"{self.s.api_prefix}{path}", params))
        try:
            resp = self._http.get(url, params=params, headers=headers, timeout=self.s.http.timeout_seconds)
        except requests.RequestException as exc:
            raise DeltaServerError(f"transport error on {path}: {type(exc).__name__}") from None   # no URL/headers in the message
        finally:
            self._last_call = time.monotonic()
        if resp.status_code == 429:
            reset_ms = _f(resp.headers.get("X-RATE-LIMIT-RESET"), 1000.0) or 1000.0
            wait = min(30.0, reset_ms / 1000.0)
            log.warning("Delta rate limit hit on %s; waiting %.1fs", path, wait)
            _retry._sleep(wait)
            raise DeltaRateLimitError(f"429 on {path}")
        if resp.status_code >= 500:
            raise DeltaServerError(f"HTTP {resp.status_code} on {path}")
        if resp.status_code >= 400:
            raise DeltaClientError(f"HTTP {resp.status_code} on {path}: {self._err_text(resp)}")
        try:
            body = resp.json()
        except ValueError:
            raise DeltaServerError(f"non-JSON response on {path}") from None
        if not body.get("success", False):
            raise DeltaClientError(f"API error on {path}: {body.get('error')}")
        return body.get("result")

    @staticmethod
    def _err_text(resp: requests.Response) -> str:
        try:
            return str(resp.json().get("error"))[:200]
        except Exception:  # noqa: BLE001
            return resp.text[:200]

    def _auth_headers(self, method: str, path: str, params: dict[str, Any]) -> dict[str, str]:
        """HMAC-SHA256(method + timestamp + path + ?query + body) per docs.delta.exchange#authentication.
        UNTESTED against real keys (this project only needs public data). Secrets are never logged."""
        if not self.has_keys:
            raise DeltaClientError("DELTA_API_KEY / DELTA_API_SECRET are not set")
        ts = str(int(self._clock().timestamp()))
        query = ("?" + "&".join(f"{k}={v}" for k, v in params.items())) if params else ""
        sig = hmac.new(self._secret.encode(), (method + ts + path + query).encode(), hashlib.sha256).hexdigest()
        return {"api-key": self._key, "timestamp": ts, "signature": sig}

    # ------------------------------------------------------------------ public endpoints
    def products(self, contract_types: str = "perpetual_futures") -> list[dict]:
        return self._request("GET", "/products", {"contract_types": contract_types, "page_size": 200})

    def product(self, symbol: str | None = None) -> dict:
        return self._request("GET", f"/products/{symbol or self.s.exchange.symbol}")

    def ticker(self, symbol: str | None = None) -> Ticker:
        sym = symbol or self.s.exchange.symbol
        r = self._request("GET", f"/tickers/{sym}")
        q = r.get("quotes") or {}
        ts = _f(r.get("timestamp"))
        ex_time = datetime.fromtimestamp(ts / 1e6, tz=timezone.utc) if ts else self._clock()   # microseconds (verified)
        return Ticker(symbol=r.get("symbol", sym), ltp=_f(r.get("close"), float("nan")), mark_price=_f(r.get("mark_price"), float("nan")),
                      funding_rate_pct=_f(r.get("funding_rate"), 0.0), oi_contracts=_f(r.get("oi_contracts"), 0.0),
                      oi_btc=_f(r.get("oi"), 0.0), oi_value_usd=_f(r.get("oi_value_usd"), 0.0),
                      spot_price=_f(r.get("spot_price"), float("nan")), best_bid=_f(q.get("best_bid")), best_ask=_f(q.get("best_ask")),
                      exchange_time=ex_time, fetched_at=self._clock())

    def orderbook(self, symbol: str | None = None, depth: int = 10) -> dict[str, pd.DataFrame]:
        r = self._request("GET", f"/l2orderbook/{symbol or self.s.exchange.symbol}", {"depth": depth})
        mk = lambda rows: pd.DataFrame([{"price": float(x["price"]), "size": float(x["size"])} for x in rows or []],
                                       columns=["price", "size"])
        return {"bids": mk(r.get("buy")), "asks": mk(r.get("sell"))}

    def balances(self) -> Any:
        """Optional read-only wallet read (needs keys). Provided for completeness; nothing in TradeDesk depends on it."""
        return self._request("GET", "/wallet/balances", signed=True)

    # ------------------------------------------------------------------ candles
    def _floor(self, ts: int, res_s: int) -> int:
        return ts - ts % res_s

    def candles_raw(self, symbol: str, resolution: str, start: int, end: int) -> list[dict]:
        """Paginated GET /history/candles for [start, end] (unix seconds, both inclusive on the candle OPEN time).
        Each request covers at most max_candles_per_request candles. Returns raw rows, any order, de-duplicated."""
        res_s = self.s.resolution_seconds(resolution)
        per = self.s.exchange.max_candles_per_request
        start, end = self._floor(int(start), res_s), int(end)
        rows: dict[int, dict] = {}
        cs = start
        while cs <= end:
            ce = min(end, cs + (per - 1) * res_s)
            got = self._request("GET", "/history/candles", {"symbol": symbol, "resolution": resolution, "start": cs, "end": ce}) or []
            for c in got:
                if cs <= int(c["time"]) <= ce:
                    rows[int(c["time"])] = c
            cs = ce + res_s
        return [rows[k] for k in sorted(rows)]

    def _clamp_end(self, resolution: str, end: int | None) -> int:
        """Never ask past 'now': the API pads future windows with flat zero-volume candles."""
        now = int(self._clock().timestamp())
        return min(now, int(end)) if end is not None else now

    def ohlcv(self, resolution: str, bars: int | None = None, start: int | None = None, end: int | None = None,
              symbol: str | None = None) -> pd.DataFrame:
        sym = symbol or self.s.exchange.symbol
        res_s = self.s.resolution_seconds(resolution)
        now = int(self._clock().timestamp())
        end = self._clamp_end(resolution, end)
        if start is None:
            n = bars or self.s.session.default_history_bars
            start = self._floor(end, res_s) - n * res_s
        df = self.normalise(self.candles_raw(sym, resolution, start, end), res_s, now if self.s.exchange.drop_incomplete_candles else None)
        if bars:
            df = df.iloc[-bars:]
        return df

    def forming_candle(self, resolution: str, symbol: str | None = None) -> pd.Series | None:
        """The in-progress candle (open time = current bar), for DRAWING only. Never feed it to signal logic."""
        res_s = self.s.resolution_seconds(resolution)
        now = int(self._clock().timestamp())
        raw = self.candles_raw(symbol or self.s.exchange.symbol, resolution, self._floor(now, res_s), now)
        df = self.normalise(raw, res_s, None)
        if not len(df):
            return None
        row = df.iloc[-1]
        return row if df.index[-1] + pd.Timedelta(seconds=res_s) > pd.Timestamp(now, unit="s", tz="UTC") else None

    @staticmethod
    def normalise(raw: list[dict], res_s: int, now_ts: int | None) -> pd.DataFrame:
        """Raw candle dicts -> OHLCV frame (UTC index = open time). Drops candles still forming at now_ts."""
        if not raw:
            return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="time"))
        df = pd.DataFrame(raw)
        df["time"] = pd.to_numeric(df["time"]).astype("int64")
        if now_ts is not None:
            df = df[df["time"] + res_s <= now_ts]                 # open + resolution in the future => still forming
        df = df.drop_duplicates("time").sort_values("time")
        out = df[OHLCV].apply(pd.to_numeric, errors="coerce")
        out["volume"] = out["volume"].fillna(0.0)
        out.index = pd.to_datetime(df["time"].to_numpy(), unit="s", utc=True)
        out.index.name = "time"
        return out.dropna(subset=["open", "high", "low", "close"])

    def series(self, prefix: str, resolution: str, start: int, end: int | None = None, symbol: str | None = None) -> pd.Series:
        """Close of a derived candle series: 'FUNDING:' (percent per 8h) or 'OI:' (BTC), 'MARK:' (price)."""
        sym = prefix + (symbol or self.s.exchange.symbol)
        res_s = self.s.resolution_seconds(resolution)
        end = self._clamp_end(resolution, end)
        df = self.normalise(self.candles_raw(sym, resolution, start, end), res_s, None)
        return df["close"].rename(prefix.strip(":").lower()) if len(df) else pd.Series(dtype=float, name=prefix.strip(":").lower(),
                                                                                       index=pd.DatetimeIndex([], tz="UTC"))

    def funding_history(self, start: int, end: int | None = None, resolution: str = "1h") -> pd.Series:
        return self.series(self.s.exchange.funding_symbol_prefix, resolution, start, end)

    def oi_history(self, resolution: str, start: int, end: int | None = None) -> pd.Series:
        return self.series(self.s.exchange.oi_symbol_prefix, resolution, start, end)


# ---------------------------------------------------------------------- market loader + cache
def add_flow_columns(df: pd.DataFrame, oi: pd.Series, funding: pd.Series) -> pd.DataFrame:
    """Attach `oi` (BTC, same resolution) and `funding_pct` (forward-filled from the hourly FUNDING series) to candles."""
    out = df.copy()
    out["oi"] = oi.reindex(out.index).ffill() if len(oi) else float("nan")
    if len(funding):
        f = funding.sort_index()
        out["funding_pct"] = f.reindex(f.index.union(out.index)).ffill().reindex(out.index)
    else:
        out["funding_pct"] = float("nan")
    return out


def _dataset_name(s: DeltaSettings, resolution: str) -> str:
    return f"{s.cache_prefix}_{s.exchange.symbol}_{resolution}_{s.environment}"


def load_market(client: DeltaClient, resolution: str, bars: int | None = None, cache_dir: Path | None = None) -> MarketLoad:
    """Candles + OI + funding for the app/jobs. Fetches only what the cache lacks; falls back to the cache if the API fails."""
    s = client.s
    res_s = s.resolution_seconds(resolution)
    bars = bars or s.session.default_history_bars
    name = _dataset_name(s, resolution)
    cached = dcache.load_dataset(name, cache_dir)
    old = cached[0] if cached else None
    now = client._clock()
    end = int(now.timestamp())
    try:
        if old is not None and len(old) and old.index[-1] >= pd.Timestamp(end - (bars + 5) * res_s, unit="s", tz="UTC"):
            start = int(old.index[-1].timestamp()) - 3 * res_s            # incremental: refresh the last few bars
        else:
            start = (end - end % res_s) - bars * res_s
        fresh = client.ohlcv(resolution, start=start, end=end)
        flow_start = int(fresh.index[0].timestamp()) if len(fresh) else start
        fresh = add_flow_columns(fresh, client.oi_history(resolution, flow_start, end),
                                 client.funding_history(flow_start - 8 * 3600, end))
        df = fresh if old is None else pd.concat([old[~old.index.isin(fresh.index)], fresh]).sort_index()
        df = df.iloc[-bars:]
        dcache.save_dataset(name, df, source=f"delta:{s.environment}", cache_dir=cache_dir, fetched_at=now)
        return MarketLoad(df, now, "live", resolution)
    except Exception as exc:  # noqa: BLE001 - degrade to cache, never crash the app
        log.exception("Delta fetch failed")
        if old is None or not len(old):
            raise
        meta = dcache.load_meta(name, cache_dir)
        fa = dcache.fetched_at_of(meta) or now
        return MarketLoad(old.iloc[-bars:], fa.astimezone(timezone.utc), "cache", resolution,
                          f"Live fetch failed ({type(exc).__name__}); showing cached candles.")


def freshness_banner(load: MarketLoad, now: datetime | None = None, stale_after_bars: float = 2.0,
                     res_seconds: int | None = None) -> str | None:
    """Text for the red banner if the data is stale, else None. Stale = fetched_at older than 2 bars OR the last candle's
    OPEN time is older than 2x the timeframe (normally a closed bar opened 1-2 bars ago; 24/7 market, no 'closed' excuse)."""
    now = now or utcnow()
    if res_seconds is None:
        res_seconds = {"m": 60, "h": 3600, "d": 86400, "w": 604800}[load.resolution[-1]] * int(load.resolution[:-1])
    age = (now - load.fetched_at).total_seconds()
    problems = []
    if age > stale_after_bars * res_seconds:
        problems.append(f"data was fetched {age / 60:.0f} min ago (fetched_at {load.fetched_at:%Y-%m-%d %H:%M} UTC)")
    if len(load.df):
        lag = (now - load.df.index[-1].to_pydatetime()).total_seconds()
        if lag > stale_after_bars * res_seconds:
            problems.append(f"last closed candle opened {load.df.index[-1]:%Y-%m-%d %H:%M} UTC")
    else:
        problems.append("no candles loaded")
    if load.warning:
        problems.append(load.warning)
    return "Stale data: " + "; ".join(problems) if problems else None
