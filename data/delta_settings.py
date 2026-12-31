"""Typed loader for config/delta.yaml - the single home of every Delta-specific number."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_YAML = BASE_DIR / "config" / "delta.yaml"


@dataclass(frozen=True)
class Exchange:
    symbol: str
    product_id: int
    settling_currency: str
    contract_value: float
    tick_size: float
    max_candles_per_request: int
    resolutions: dict[str, int]
    drop_incomplete_candles: bool
    funding_symbol_prefix: str
    oi_symbol_prefix: str


@dataclass(frozen=True)
class Fees:
    taker_rate: float
    maker_rate: float
    gst_on_fees: float
    fee_basis: str

    def rate(self, role: str) -> float:
        """All-in fee rate (incl. GST) for 'taker' or 'maker'."""
        if role not in ("taker", "maker"):
            raise ValueError(f"unknown fee role {role!r}")
        return (self.taker_rate if role == "taker" else self.maker_rate) * (1 + self.gst_on_fees)


@dataclass(frozen=True)
class Margin:
    initial_margin_rate: float
    maintenance_margin_rate: float
    liquidation_penalty_rate: float
    liquidation_model_verified: bool


@dataclass(frozen=True)
class Funding:
    interval_hours: int
    settlement_hours_utc: tuple[int, ...]
    rate_unit: str
    clamp_pct: float
    longs_pay_when_positive: bool
    default_rate_pct: float


@dataclass(frozen=True)
class Session:
    vwap_mode: str
    vwap_reset_hour_utc: int
    vwap_rolling_bars: int
    timeframes: tuple[str, ...]
    default_timeframe: str
    default_history_bars: int


@dataclass(frozen=True)
class Risk:
    max_leverage: float
    default_leverage: float
    risk_per_trade_pct: float
    daily_loss_limit_pct: float
    max_trades_per_day: int
    cooldown_after_consecutive_losses: int
    cooldown_minutes: int
    max_concurrent_positions: int
    liq_buffer_multiple: float
    max_price_drift_pct: float
    min_contracts: int
    default_capital_usd: float


@dataclass(frozen=True)
class Chop:
    adx_period: int
    adx_min: float
    max_vwap_crosses: int


@dataclass(frozen=True)
class Flows:
    funding_elevated_pct: float
    funding_extreme_pct: float
    funding_elevated_penalty: float
    funding_extreme_penalty: float
    oi_lookback_bars: int
    oi_min_change_pct: float
    price_min_change_pct: float
    oi_confirm_bonus: float
    oi_weak_penalty: float
    history_csv: str


@dataclass(frozen=True)
class Strategy:
    strategies: tuple[str, ...]
    atr_stop_clamp: tuple[float, float]
    min_rr: float
    min_score: float
    require_confirmation: bool
    chop: Chop
    flows: Flows


@dataclass(frozen=True)
class Backtest:
    max_bars_in_trade: int
    tp1_close_fraction: float
    slippage_bps: float
    entry_role: str
    sl_exit_role: str
    tp_exit_role: str
    entry_mode: str
    refresh_levels_every: int
    walk_forward_train_fraction: float
    warning: str


@dataclass(frozen=True)
class Paper:
    db_path: str
    entry_mode: str
    limit_valid_bars: int
    min_closed_trades_for_stats_message: int
    catchup_bars: int


@dataclass(frozen=True)
class Http:
    timeout_seconds: float
    retry_attempts: int
    user_agent: str
    min_seconds_between_requests: float


@dataclass(frozen=True)
class Worker:
    poll_seconds: int
    heartbeat_hours: float
    api_failures_before_alert: int
    max_chase_atr: float
    replay_window_bars: int
    replay_candles_per_poll: int
    replay_poll_seconds: float


@dataclass(frozen=True)
class Alerts:
    terminal: bool
    sound: bool
    desktop: bool
    telegram: bool
    banner_minutes: int


@dataclass(frozen=True)
class Tiers:
    setup_forming: bool
    confirmed: bool
    not_confirmed: bool


@dataclass(frozen=True)
class QuietHours:
    enabled: bool
    start: str
    end: str


@dataclass(frozen=True)
class OutboxCfg:
    max_attempts: int
    base_delay_seconds: float
    max_delay_seconds: float


@dataclass(frozen=True)
class ChartCfg:
    enabled: bool
    candles: int
    width: int
    height: int


@dataclass(frozen=True)
class BotCfg:
    enabled: bool
    app_url: str


@dataclass(frozen=True)
class DigestCfg:
    enabled: bool
    time: str


@dataclass(frozen=True)
class Notifications:
    timezone: str
    paused_reminder_hours: float
    tiers: Tiers
    quiet_hours: QuietHours
    chart: ChartCfg
    bot: BotCfg
    digest: DigestCfg
    outbox: OutboxCfg


@dataclass(frozen=True)
class Live:
    poll_seconds: int


@dataclass(frozen=True)
class TrendFollow:
    """The `trend_follow` strategy (config/delta.yaml `trend_follow:`). Every default below is the spec's; the whole section may be
    absent from the YAML, in which case these defaults apply. Strategy-level risk numbers can only TIGHTEN the global caps
    (see strategy/trend_follow.py: effective_settings)."""
    enabled: bool = True
    mode: str = "observe"                  # observe = alerts only, no paper trade logged | paper = also journal it
    htf_timeframe: str = "4h"              # trend filter timeframe, built by resampling the entry candles
    # indicators
    ema_fast: int = 7
    ema_slow: int = 21
    htf_ema: int = 200
    htf_warmup_bars: int = 200             # complete HTF candles required before the HTF filter (and so any signal) is valid
    st_period: int = 10
    st_mult: float = 3.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    adx_period: int = 14
    vol_sma: int = 20
    atr_period: int = 14
    rsi_period: int = 14
    # entry checks
    adx_min: float = 20.0
    vol_mult: float = 1.2
    max_ext_atr: float = 1.5
    rsi_long_max: float = 75.0
    rsi_short_min: float = 25.0
    signal_window: int = 3                 # K: the other checks may complete up to K bars after the EMA cross; 0 = same bar only
    st_flip_lookback: int = 3              # only used to word the reasons ("flipped N bars ago"): "Supertrend is up" already covers it
    use_htf: bool = True                   # per-check switches (the ablation study turns them off one at a time)
    use_adx: bool = True
    use_supertrend: bool = True
    use_macd: bool = True
    use_volume: bool = True
    use_extension: bool = True
    use_rsi: bool = True
    use_candle: bool = False               # optional candle-quality filter
    candle_body_min: float = 0.5           # body >= this share of the candle range ...
    candle_zone: float = 0.4               # ... and the close inside the favourable `zone` of the range
    # stop / exits
    sl_atr_mult: float = 1.5
    min_stop_atr: float = 0.75             # minimum-distance guard: the stop is never closer than this many ATR
    tp_r_multiple: float = 1.5             # first target / partial take-profit level, in R
    max_target_r: float = 6.0              # far safety cap standing in for "no fixed target"
    partial_tp: bool = False
    tp_partial_pct: float = 0.5
    trail_supertrend: bool = True
    exit_on_st_flip: bool = True
    exit_on_ema_cross: bool = True
    max_bars_in_trade: int = 288           # this strategy only (288 x 15m = 3 days); the global backtest.max_bars_in_trade is untouched
    # risk (strategy-level, can only be stricter than the global risk section)
    risk_per_trade_pct: float = 0.5
    max_leverage: float = 3.0
    # data
    history_bars: int = 9600               # candles the worker keeps for this strategy (about 100 days of 15m): the 4h EMA200 needs the margin
    history_months: int = 12               # how far back data/history.py fetches for research

    def __post_init__(self):
        if self.mode not in ("observe", "paper"):
            raise ValueError(f"trend_follow.mode must be 'observe' or 'paper', got {self.mode!r}")
        if self.signal_window < 0:
            raise ValueError("trend_follow.signal_window must be >= 0")
        if self.ema_fast >= self.ema_slow:
            raise ValueError("trend_follow.ema_fast must be smaller than ema_slow")
        if self.htf_warmup_bars < self.htf_ema:
            raise ValueError("trend_follow.htf_warmup_bars must be at least htf_ema (an EMA is not valid before its own length)")
        if not (0 < self.risk_per_trade_pct <= 100) or self.max_leverage <= 0:
            raise ValueError("trend_follow.risk_per_trade_pct must be in (0, 100] and max_leverage positive")
        if not (0 < self.tp_partial_pct < 1) or self.tp_r_multiple <= 0 or self.max_target_r <= self.tp_r_multiple:
            raise ValueError("trend_follow target settings are inconsistent")
        if self.sl_atr_mult <= 0 or self.min_stop_atr <= 0 or self.max_bars_in_trade < 1 or self.history_bars < 1:
            raise ValueError("trend_follow stop / bar settings must be positive")


def parse_trend_follow(raw: dict | None) -> TrendFollow:
    """Build the section from YAML (missing section or keys -> defaults; an unknown key is an error, so typos cannot be silently ignored)."""
    raw = dict(raw or {})
    known = {f.name for f in fields(TrendFollow)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"config/delta.yaml trend_follow: unknown key(s) {unknown}")
    return TrendFollow(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items()})


@dataclass(frozen=True)
class DeltaSettings:
    environment: str
    base_url: str
    api_prefix: str
    http: Http
    exchange: Exchange
    fees: Fees
    margin: Margin
    funding: Funding
    session: Session
    usd_inr: float
    risk: Risk
    strategy: Strategy
    backtest: Backtest
    paper: Paper
    cache_prefix: str
    live: Live
    worker: Worker
    alerts: Alerts
    notifications: Notifications
    trend_follow: TrendFollow = field(default_factory=TrendFollow)

    def resolution_seconds(self, resolution: str) -> int:
        try:
            return self.exchange.resolutions[resolution]
        except KeyError:
            raise ValueError(f"unsupported resolution {resolution!r}; allowed: {sorted(self.exchange.resolutions)}") from None

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else BASE_DIR / p


def _build(cls: type, raw: dict[str, Any], **over: Any):
    kwargs = {}
    for f in cls.__dataclass_fields__:                      # type: ignore[attr-defined]
        if f in over:
            kwargs[f] = over[f]
        elif f in raw:
            v = raw[f]
            kwargs[f] = tuple(v) if isinstance(v, list) else v
        else:
            raise KeyError(f"config/delta.yaml: missing key '{f}' for section {cls.__name__}")
    return cls(**kwargs)


def parse(raw: dict[str, Any], environment: str | None = None) -> DeltaSettings:
    env = (environment or os.getenv("DELTA_ENV") or raw["environment"]).lower()
    if env not in raw["base_urls"]:
        raise ValueError(f"environment must be one of {sorted(raw['base_urls'])}, got {env!r}")
    st, nt = raw["strategy"], raw["notifications"]
    strategy = _build(Strategy, st, chop=_build(Chop, st["chop"]), flows=_build(Flows, st["flows"]))
    s = DeltaSettings(
        environment=env, base_url=raw["base_urls"][env].rstrip("/"), api_prefix=raw["api_prefix"],
        http=_build(Http, raw["http"]), exchange=_build(Exchange, raw["exchange"]), fees=_build(Fees, raw["fees"]),
        margin=_build(Margin, raw["margin"]), funding=_build(Funding, raw["funding"]),
        session=_build(Session, raw["session"]), usd_inr=float(raw["usd_inr"]), risk=_build(Risk, raw["risk"]),
        strategy=strategy, backtest=_build(Backtest, raw["backtest"]), paper=_build(Paper, raw["paper"]),
        cache_prefix=raw["paths"]["cache_prefix"], live=_build(Live, raw["live"]),
        worker=_build(Worker, raw["worker"]), alerts=_build(Alerts, raw["alerts"]),
        notifications=_build(Notifications, nt, tiers=_build(Tiers, nt["tiers"]), quiet_hours=_build(QuietHours, nt["quiet_hours"]),
                             chart=_build(ChartCfg, nt["chart"]), bot=_build(BotCfg, nt["bot"]), digest=_build(DigestCfg, nt["digest"]),
                             outbox=_build(OutboxCfg, nt["outbox"])),
        trend_follow=parse_trend_follow(raw.get("trend_follow")))
    if s.risk.max_leverage <= 0 or s.risk.default_leverage > s.risk.max_leverage:
        raise ValueError("risk.default_leverage must be within (0, risk.max_leverage]")
    if not 30 <= s.live.poll_seconds <= 60:
        raise ValueError("live.poll_seconds must be between 30 and 60")
    if not 30 <= s.worker.poll_seconds <= 60:
        raise ValueError("worker.poll_seconds must be between 30 and 60")
    if s.paper.entry_mode not in ("limit", "next_open") or s.backtest.entry_mode not in ("limit", "next_open"):
        raise ValueError("entry_mode must be limit or next_open")
    if s.risk.max_price_drift_pct <= 0:
        raise ValueError("risk.max_price_drift_pct must be positive")
    try:
        ZoneInfo(s.notifications.timezone)
    except Exception as exc:                                    # noqa: BLE001 - bad tz name or missing tzdata
        raise ValueError(f"notifications.timezone {s.notifications.timezone!r} is not a known time zone: {type(exc).__name__}") from None
    for name, v in (("quiet_hours.start", s.notifications.quiet_hours.start), ("quiet_hours.end", s.notifications.quiet_hours.end),
                    ("digest.time", s.notifications.digest.time)):
        try:
            hh, mm = str(v).split(":")
            assert 0 <= int(hh) <= 23 and 0 <= int(mm) <= 59
        except Exception:                                       # noqa: BLE001
            raise ValueError(f"notifications.{name} must be HH:MM, got {v!r}") from None
    if not 20 <= s.notifications.chart.candles <= 400:
        raise ValueError("notifications.chart.candles must be between 20 and 400")
    app_url = s.notifications.bot.app_url
    if app_url and not str(app_url).lower().startswith("https://"):
        raise ValueError("notifications.bot.app_url must be empty or an https:// URL (Telegram rejects http/localhost buttons)")
    return s


@lru_cache(maxsize=4)
def load_settings(path: str | None = None, environment: str | None = None) -> DeltaSettings:
    p = Path(path) if path else DEFAULT_YAML
    with p.open("r", encoding="utf-8") as fh:
        return parse(yaml.safe_load(fh), environment)
