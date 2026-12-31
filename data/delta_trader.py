"""Order client for the Delta Exchange India TESTNET (demo account, fake money). Separate from the read-only DeltaClient.

Safety design - every order must pass ALL of these, and each refusal raises `TradeRefused` before any HTTP call:
  1. Environment gate: testnet (host must be the testnet host) is always allowed. PRODUCTION (real money) is refused unless ALL of:
     environment == 'production' AND host == api.india.delta.exchange AND env var TRADEDESK_LIVE_ORDERS=1 (set only by
     `deploy/switch-env.sh production --live`). Live additionally enforces a contract cap (TRADEDESK_LIVE_MAX_CONTRACTS, default 1)
     and a kill switch (an existing file data/crypto/KILL blocks every new entry; closing a position stays allowed).
  2. Manual confirmation: `confirmed=True` must be passed explicitly (the UI sets it from a checkbox + button click, never automatically).
  3. One position at a time: refuses if the account already has a position or any open order on the product.
  4. Risk plan limits re-checked: leverage <= configured cap, whole contracts >= 1, stop on the correct side of entry.
  5. Price-drift guard: refuses if the live price has moved too far from the plan's entry (market order would fill somewhere else).
     The limit is config `risk.max_price_drift_pct` - the SAME value the alert quotes, so an alert never calls a trade valid that this refuses.
Entry is a MARKET order with an attached bracket (stop-loss + take-profit at TP1, whole position). TP2 / partial exits are NOT replicated.

UNVERIFIED: written from Delta's public API docs and tested only against fakes - never run against real testnet keys. Field names
(`bracket_stop_loss_price`, `bracket_take_profit_price`, leverage endpoint) must be checked on first use. Keys come from
DELTA_API_KEY / DELTA_API_SECRET (testnet keys; they are not interchangeable with production) and are never logged.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests

from data.delta_client import DeltaClient, DeltaClientError, DeltaError, DeltaServerError
from data.delta_settings import DeltaSettings

log = logging.getLogger(__name__)
TESTNET_HOST_SUFFIX = "testnet.deltaex.org"
PRODUCTION_HOST = "api.india.delta.exchange"


class TradeRefused(DeltaError):
    """A safety check refused the order. Nothing was sent."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DeltaTrader:
    def __init__(self, settings: DeltaSettings, session: requests.Session | None = None, api_key: str | None = None,
                 api_secret: str | None = None, clock: Callable[[], datetime] = _now, audit_path: Path | str | None = None,
                 max_price_drift_pct: float | None = None) -> None:
        host = urlparse(settings.base_url).hostname or ""
        testnet = settings.environment == "testnet" and host.endswith(TESTNET_HOST_SUFFIX)
        live = settings.environment == "production" and host == PRODUCTION_HOST
        if live and os.getenv("TRADEDESK_LIVE_ORDERS") != "1":
            raise TradeRefused("live (production) orders are disabled: TRADEDESK_LIVE_ORDERS=1 is not set (deploy/switch-env.sh production --live)")
        if not (testnet or live):
            raise TradeRefused(f"order placement is only allowed on the Delta testnet or the live production host (environment={settings.environment!r}, host={host!r})")
        self.live = live
        try:
            self._live_max_contracts = max(1, int(os.getenv("TRADEDESK_LIVE_MAX_CONTRACTS", "1")))
        except ValueError:
            self._live_max_contracts = 1
        self.s = settings
        self._http = session or requests.Session()
        self._key = api_key if api_key is not None else os.getenv("DELTA_API_KEY", "")
        self._secret = api_secret if api_secret is not None else os.getenv("DELTA_API_SECRET", "")
        self._clock = clock
        self._audit = Path(audit_path) if audit_path else settings.path("data/crypto/live_orders.jsonl" if live else "data/crypto/testnet_orders.jsonl")
        # single source of truth: the same number the alert quotes as the setup's validity window (config risk.max_price_drift_pct)
        self._drift = settings.risk.max_price_drift_pct if max_price_drift_pct is None else max_price_drift_pct
        self._reader = DeltaClient(settings, session=self._http)      # read-only public data (ticker)

    def __repr__(self) -> str:
        return f"DeltaTrader(live={self.live}, host={urlparse(self.s.base_url).hostname!r}, keys={'set' if self.has_keys else 'none'})"

    @property
    def has_keys(self) -> bool:
        return bool(self._key and self._secret)

    # ------------------------------------------------------------------ signed transport
    def _call(self, method: str, path: str, params: dict[str, Any] | None = None, body: dict[str, Any] | None = None) -> Any:
        if not self.has_keys:
            raise DeltaClientError("DELTA_API_KEY / DELTA_API_SECRET are not set")
        full = f"{self.s.api_prefix}{path}"
        query = ("?" + "&".join(f"{k}={v}" for k, v in params.items())) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        ts = str(int(self._clock().timestamp()))
        sig = hmac.new(self._secret.encode(), (method + ts + full + query + payload).encode(), hashlib.sha256).hexdigest()
        headers = {"api-key": self._key, "timestamp": ts, "signature": sig, "User-Agent": self.s.http.user_agent,
                   "Accept": "application/json", "Content-Type": "application/json"}
        try:
            resp = self._http.request(method, f"{self.s.base_url}{full}", params=params, data=payload or None, headers=headers,
                                      timeout=self.s.http.timeout_seconds)
        except requests.RequestException as exc:
            raise DeltaServerError(f"transport error on {method} {path}: {type(exc).__name__}") from None
        if resp.status_code >= 500:
            raise DeltaServerError(f"HTTP {resp.status_code} on {method} {path}")        # NOT retried: an order may have been accepted
        try:
            data = resp.json()
        except ValueError:
            raise DeltaServerError(f"non-JSON response on {method} {path}") from None
        if resp.status_code >= 400 or not data.get("success", False):
            raise DeltaClientError(f"{method} {path}: HTTP {resp.status_code}: {str(data.get('error'))[:200]}")
        return data.get("result")

    # ------------------------------------------------------------------ reads
    def positions(self) -> list[dict]:
        r = self._call("GET", "/positions", {"product_id": self.s.exchange.product_id}) or []
        rows = [r] if isinstance(r, dict) else r
        return [p for p in rows if float(p.get("size") or 0) != 0]

    def open_orders(self) -> list[dict]:
        return self._call("GET", "/orders", {"product_id": self.s.exchange.product_id, "state": "open"}) or []

    # ------------------------------------------------------------------ writes
    def _check_plan(self, plan, confirmed: bool) -> None:
        if confirmed is not True:
            raise TradeRefused("manual confirmation required (confirmed=True); nothing sent")
        if plan.side not in ("LONG", "SHORT"):
            raise TradeRefused(f"unknown side {plan.side!r}")
        if plan.leverage > self.s.risk.max_leverage or plan.leverage <= 0:
            raise TradeRefused(f"leverage {plan.leverage}x exceeds the {self.s.risk.max_leverage:g}x cap")
        if int(plan.contracts) < max(1, self.s.risk.min_contracts):
            raise TradeRefused("plan has fewer than the minimum whole contracts")
        if self.live:
            if int(plan.contracts) > self._live_max_contracts:
                raise TradeRefused(f"live cap: plan has {plan.contracts} contracts, TRADEDESK_LIVE_MAX_CONTRACTS={self._live_max_contracts}")
            if self.s.path("data/crypto/KILL").exists():
                raise TradeRefused("kill switch active (data/crypto/KILL exists); no new live entries")
        long = plan.side == "LONG"
        if not ((plan.sl < plan.entry < plan.tp1) if long else (plan.tp1 < plan.entry < plan.sl)):
            raise TradeRefused("stop/target are not on the correct sides of entry")

    def place_bracket(self, plan, confirmed: bool = False) -> dict:
        """Market entry + attached SL/TP1 for a risk-checked TradePlan. Returns the exchange's order result."""
        self._check_plan(plan, confirmed)
        if not self.has_keys:
            raise DeltaClientError("DELTA_API_KEY / DELTA_API_SECRET are not set")
        # one position at a time - checked against the EXCHANGE, not just the local journal
        if self.positions():
            raise TradeRefused("a position is already open on the account (one position at a time)")
        if self.open_orders():
            raise TradeRefused("an order is already open on the account (one position at a time)")
        tick = self._reader.ticker()
        px = tick.best_ask if plan.side == "LONG" and tick.best_ask else tick.best_bid if plan.side == "SHORT" and tick.best_bid else tick.ltp
        drift = abs(px - plan.entry) / plan.entry * 100
        if drift > self._drift:
            raise TradeRefused(f"price moved {drift:.2f}% from the plan entry (limit {self._drift}%); re-evaluate the signal")
        if (plan.side == "LONG" and px <= plan.sl) or (plan.side == "SHORT" and px >= plan.sl):
            raise TradeRefused("live price is already beyond the stop; signal is stale")
        pid = self.s.exchange.product_id
        self._call("POST", f"/products/{pid}/orders/leverage", body={"leverage": plan.leverage})
        body = {"product_id": pid, "size": int(plan.contracts), "side": "buy" if plan.side == "LONG" else "sell",
                "order_type": "market_order", "bracket_stop_loss_price": str(plan.sl), "bracket_take_profit_price": str(plan.tp1),
                "bracket_stop_trigger_method": "last_traded_price", "client_order_id": f"td-{int(self._clock().timestamp())}"}
        trail = float(getattr(plan, "trail_distance", 0.0) or 0.0)
        if trail > 0:                                                    # UNVERIFIED field name: check on the first testnet order
            body["bracket_trail_amount"] = str(trail)
        result = self._call("POST", "/orders", body=body)
        self._record("place_bracket", body, result)
        return result

    def close_position(self, confirmed: bool = False) -> dict | None:
        """Reduce-only market order that flattens the open position (also needs manual confirmation)."""
        if confirmed is not True:
            raise TradeRefused("manual confirmation required (confirmed=True); nothing sent")
        pos = self.positions()
        if not pos:
            return None
        size = float(pos[0]["size"])
        body = {"product_id": self.s.exchange.product_id, "size": int(abs(size)), "side": "sell" if size > 0 else "buy",
                "order_type": "market_order", "reduce_only": True}
        result = self._call("POST", "/orders", body=body)
        self._record("close_position", body, result)
        return result

    def _record(self, action: str, body: dict, result: Any) -> None:
        try:
            self._audit.parent.mkdir(parents=True, exist_ok=True)
            with self._audit.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": self._clock().isoformat(), "action": action, "request": body, "result": result}, default=str) + "\n")
        except OSError:
            log.warning("could not write order audit log")


DeltaTestnetTrader = DeltaTrader          # backwards-compatible name
