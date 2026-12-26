"""Tiered alert texts, the display timezone, quiet hours, and the single source of the price-drift guard."""
import dataclasses

import pandas as pd
import pytest

from alerts.format import (AlertContext, format_confirmed, format_invalidated, format_not_confirmed, format_paused,
                           format_setup_forming, fmt_time)
from alerts.outbox import ALWAYS_DELIVER, in_quiet_hours, suppression, tier_enabled
from data import delta_settings as ds
from data.delta_trader import DeltaTestnetTrader
from strategy import risk_crypto as rc
from strategy.crypto_engine import SignalOutcome
from strategy.engine import Position

S = ds.load_settings()
C = AlertContext("BTCUSD", "15m", tz="Asia/Kolkata", usd_inr=85.0, risk_pct=1.0, drift_pct=0.3, trades_today=1,
                 max_trades=3, daily_pnl_usd=12.4)
T = pd.Timestamp("2026-12-25 09:15", tz="UTC")                      # 14:45 IST


def _quiet(start, end, enabled=True, tz="Asia/Kolkata"):
    n = S.notifications
    return dataclasses.replace(n, timezone=tz, quiet_hours=dataclasses.replace(n.quiet_hours, enabled=enabled, start=start, end=end))


def _plan(trail=0.0):
    pos = Position("LONG", T, 50_000.0, 49_580.0, 50_840.0, 51_680.0, 2.0, 4.5, "momentum", reasons=["because"], trail=trail)
    p = rc.plan_trade(pos, 5_000, 2, S)
    assert p, getattr(p, "reason", "")
    return p


# ---------------------------------------------------------------- timezone (display only)
def test_times_render_in_the_configured_zone():
    assert fmt_time(T, "Asia/Kolkata") == "14:45 IST"
    assert fmt_time(T, "UTC") == "09:15 UTC"
    assert fmt_time(None, "UTC") == "n/a"


def test_asia_kolkata_has_no_dst_so_the_offset_never_moves():
    """India keeps UTC+5:30 all year: a quiet window must not drift in June vs December."""
    for month in range(1, 13):
        t = pd.Timestamp(f"2026-{month:02d}-15 09:15", tz="UTC")
        assert fmt_time(t, "Asia/Kolkata") == "14:45 IST"


# ---------------------------------------------------------------- quiet hours
def test_quiet_hours_wrap_past_midnight():
    """23:00-07:00 must silence late evening AND early morning - the classic wrap bug makes it silence nothing."""
    n = _quiet("23:00", "07:00")
    quiet_ist = ["23:00", "23:30", "00:00", "03:00", "06:59"]
    loud_ist = ["07:00", "09:00", "14:45", "22:59"]
    for hhmm in quiet_ist:
        assert in_quiet_hours(pd.Timestamp(f"2026-12-25 {hhmm}", tz="Asia/Kolkata").tz_convert("UTC"), n), hhmm
    for hhmm in loud_ist:
        assert not in_quiet_hours(pd.Timestamp(f"2026-12-25 {hhmm}", tz="Asia/Kolkata").tz_convert("UTC"), n), hhmm


def test_quiet_hours_without_a_wrap_and_when_disabled():
    day = _quiet("09:00", "17:00")
    assert in_quiet_hours(pd.Timestamp("2026-12-25 12:00", tz="Asia/Kolkata").tz_convert("UTC"), day)
    assert not in_quiet_hours(pd.Timestamp("2026-12-25 08:59", tz="Asia/Kolkata").tz_convert("UTC"), day)
    assert not in_quiet_hours(T, _quiet("23:00", "07:00", enabled=False))
    assert not in_quiet_hours(T, _quiet("07:00", "07:00"))            # zero-length window silences nothing


@pytest.mark.parametrize("kind", sorted(ALWAYS_DELIVER))
def test_the_tradeable_tier_and_health_alerts_are_never_suppressed(kind):
    n = _quiet("00:00", "23:59")
    assert suppression(kind, T, n, paused=True) == ""


@pytest.mark.parametrize("kind", ["setup_forming", "not_confirmed", "not_tradeable", "heartbeat"])
def test_informational_tiers_are_dropped_when_quiet_or_paused(kind):
    assert suppression(kind, T, _quiet("00:00", "23:59")) == "quiet"
    assert suppression(kind, T, _quiet("00:00", "23:59", enabled=False), paused=True) == "paused"
    assert suppression(kind, T, _quiet("00:00", "23:59", enabled=False)) == ""


def test_tier_switches():
    n = S.notifications
    off = dataclasses.replace(n, tiers=dataclasses.replace(n.tiers, setup_forming=False, not_confirmed=False))
    assert not tier_enabled("setup_forming", off) and not tier_enabled("not_confirmed", off)
    assert not tier_enabled("not_tradeable", off)
    assert tier_enabled("confirmed", off)                             # the tradeable tier has no off switch
    assert tier_enabled("setup_forming", n) and tier_enabled("not_confirmed", n)


# ---------------------------------------------------------------- wording discipline
def test_the_three_outcomes_never_borrow_each_others_words():
    forming = format_setup_forming(SignalOutcome("forming", "momentum", "LONG", trigger_time=T, next_close=T + pd.Timedelta(minutes=30)), C)
    failed = format_not_confirmed(SignalOutcome("not_confirmed", "breakout", "SHORT", trigger_time=T, detail="close is below VWAP 50,120.0"), C)
    dropped = format_not_confirmed(SignalOutcome("not_tradeable", "reversal", "LONG", trigger_time=T, detail="chop: ADX 14.2 < 18"), C)
    invalid = format_invalidated({"side": "LONG", "strategy": "momentum", "signal_time": T}, "price reached TP1", "BTCUSD", "15m")

    assert "failed confirmation" in failed and "invalidated" not in failed.lower() and "not tradeable" not in failed
    assert "not tradeable" in dropped and "failed confirmation" not in dropped and "invalidated" not in dropped.lower()
    assert "INVALIDATED" in invalid and "confirmation" not in invalid.lower()
    assert "No entry yet" in forming and "invalidated" not in forming.lower()
    for text in (forming, failed, dropped):                           # informational tiers must not look tradeable
        assert " | LONG" not in text and " | SHORT" not in text


def test_confirmed_text_carries_everything_needed_to_place_the_trade():
    text = format_confirmed(_plan(), C)
    for must in ["| LONG (momentum) |", "Entry 50,000", "SL 49,580", "TP1 50,840 (2R)", "Leverage 2x",
                 "Risk 1% =", "\u20b9", "Why: because", "0.3% of entry", "Today: 1/3 trades",
                 "realised P&L $+12.40", "Place the stop-loss on the exchange."]:
        assert must in text, must
    assert "14:45 IST" in text and "Trailing stop" not in text


def test_trailing_stop_is_explained_only_when_there_is_one():
    trailing = format_confirmed(_plan(trail=420.0), C)
    fixed = format_confirmed(_plan(), C)
    assert "Trailing stop 420" in trailing and "only tightens" in trailing and "TP2" not in trailing
    assert "TP2" in fixed and "Trailing" not in fixed


def test_paused_text_says_evaluation_continues():
    t = format_paused(C, "09:00 IST")
    assert "paused" in t.lower() and "still being evaluated" in t and "dropped, not queued" in t


# ---------------------------------------------------------------- one drift guard, two readers
def test_alert_and_trader_read_the_same_drift_guard():
    """If these ever diverge, an alert calls a trade valid that the trader then refuses."""
    s = ds.load_settings(environment="testnet")
    assert DeltaTestnetTrader(s, api_key="k", api_secret="s")._drift == s.risk.max_price_drift_pct
    moved = dataclasses.replace(s, risk=dataclasses.replace(s.risk, max_price_drift_pct=0.9))
    assert DeltaTestnetTrader(moved, api_key="k", api_secret="s")._drift == 0.9
    text = format_confirmed(_plan(), dataclasses.replace(C, drift_pct=moved.risk.max_price_drift_pct))
    assert "0.9% of entry" in text                                    # the quoted window follows the same setting
