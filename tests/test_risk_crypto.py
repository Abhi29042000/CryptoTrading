"""Risk engine: leverage cap, sizing math, liquidation buffer, daily loss limit, max trades, cooldown."""
import copy
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from data import delta_settings as ds
from strategy import risk_crypto as rc

S = ds.load_settings()
T = pd.Timestamp("2026-03-10 12:00", tz="UTC")


def settings(**risk_over):
    raw = yaml.safe_load(ds.DEFAULT_YAML.read_text(encoding="utf-8"))
    raw["risk"].update(risk_over)
    return ds.parse(raw)


def pos(side="LONG", entry=50_000.0, sl=49_000.0, tp1=51_500.0, tp2=53_000.0):
    return SimpleNamespace(side=side, time=T, entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=1.5, score=4.0, strategy="breakout", reasons=["x"])


# ------------------------------------------------------------------ hard leverage cap
def test_cap_comes_from_config():
    assert S.risk.max_leverage == 3


@pytest.mark.parametrize("bad", [3.01, 4, 10, 100])
def test_engine_rejects_leverage_above_cap(bad):
    with pytest.raises(rc.LeverageError):
        rc.plan_trade(pos(), 10_000, bad, S)
    with pytest.raises(rc.LeverageError):                          # also through the one-call entry point
        rc.evaluate(pos(), 10_000, bad, T, [], [], 0, S)


@pytest.mark.parametrize("bad", [0, -1])
def test_non_positive_leverage_rejected(bad):
    with pytest.raises(rc.LeverageError):
        rc.validate_leverage(bad, S)


def test_cap_itself_is_allowed():
    assert isinstance(rc.plan_trade(pos(), 10_000, 3, S), rc.TradePlan)


# ------------------------------------------------------------------ position sizing math
def test_size_from_risk_uses_contract_value_and_includes_fees_and_slippage():
    capital, entry, sl = 10_000.0, 50_000.0, 49_000.0
    p = rc.plan_trade(pos(entry=entry, sl=sl), capital, 2, S)
    cv = 0.001
    taker = 0.0005 * 1.18
    per_contract = (1000 * cv) + entry * cv * taker + sl * cv * taker + (entry + sl) * cv * 2.0 / 1e4
    expected = int(100.0 // per_contract)                           # 1% of 10,000 = $100 risk budget
    assert p.contracts == expected == 92
    assert p.qty_btc == pytest.approx(92 * 0.001)
    assert p.notional == pytest.approx(92 * 0.001 * 50_000)
    assert p.price_risk_usd == pytest.approx(92 * 0.001 * 1000)
    assert p.risk_usd == pytest.approx(p.price_risk_usd + p.fees_roundtrip_at_sl + p.slippage_est)   # 1R = full planned stop-out loss
    assert 99.0 < p.risk_usd <= 100.0                               # the stop-out loss fits the $100 budget (and nearly uses it)
    assert p.margin == pytest.approx(p.notional / 2)
    assert p.effective_leverage == pytest.approx(p.notional / capital) and p.effective_leverage <= 2


def test_notional_is_capped_so_effective_leverage_never_exceeds_cap():
    capital = 1_000.0                                              # very tight stop would imply a huge size by risk alone
    p = rc.plan_trade(pos(entry=50_000, sl=49_980, tp1=50_040, tp2=50_100), capital, 3, S)
    assert p.contracts == int(capital * 3 // (50_000 * 0.001)) == 60
    assert p.effective_leverage <= 3.0 + 1e-9 and p.notional <= capital * 3
    q = rc.plan_trade(pos(entry=50_000, sl=49_980, tp1=50_040, tp2=50_100), capital, 1, S)
    assert q.contracts == 20 and q.effective_leverage <= 1.0 + 1e-9    # a lower chosen leverage caps notional harder


def test_risk_pct_is_configurable():
    a = rc.plan_trade(pos(), 10_000, 2, S)
    b = rc.plan_trade(pos(), 10_000, 2, settings(risk_per_trade_pct=0.5))
    assert b.contracts == pytest.approx(a.contracts / 2, abs=1)


def test_short_stop_rounds_away_and_prices_snap_to_tick():
    p = rc.plan_trade(pos("SHORT", entry=50_000.2, sl=51_000.1, tp1=48_500.3, tp2=47_000.4), 10_000, 2, S)
    assert p.entry == 50_000.0 and p.sl == 51_000.5 and p.tp1 == 48_500.5     # sl rounded UP (away), others nearest 0.5


def test_too_small_account_is_rejected_not_rounded_up_to_one_contract():
    r = rc.plan_trade(pos(), 50.0, 2, S)                           # $0.50 risk budget < cost of one contract
    assert isinstance(r, rc.Rejection) and r.code == "size" and not r


def test_stop_on_wrong_side_is_rejected():
    r = rc.plan_trade(pos("LONG", entry=50_000, sl=50_100), 10_000, 2, S)
    assert isinstance(r, rc.Rejection) and r.code == "stop"


# ------------------------------------------------------------------ liquidation
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_liquidation_price_solves_the_margin_equation(side):
    entry, contracts, lev = 50_000.0, 40, 3.0
    liq = rc.liquidation_price(side, entry, contracts, lev, S)
    qty, notional = contracts * 0.001, contracts * 0.001 * entry
    m = notional / lev - notional * S.fees.rate("taker")
    k = S.margin.maintenance_margin_rate + S.margin.liquidation_penalty_rate + S.fees.rate("taker")
    d = 1 if side == "LONG" else -1
    equity = m + qty * (liq - entry) * d
    assert equity == pytest.approx(qty * liq * k, rel=1e-9)
    assert (liq < entry) if side == "LONG" else (liq > entry)


def test_higher_leverage_moves_liquidation_closer():
    far = rc.liquidation_price("LONG", 50_000, 10, 1.5, S)
    near = rc.liquidation_price("LONG", 50_000, 10, 3.0, S)
    assert far < near < 50_000


def test_plan_rejected_when_liquidation_is_too_close_to_the_stop():
    # 3x -> liquidation ~33% away; a 25% stop leaves only ~1.3x the stop distance (< 1.5x required)
    r = rc.plan_trade(pos("LONG", entry=50_000, sl=37_500, tp1=60_000, tp2=70_000), 100_000, 3, S)
    assert isinstance(r, rc.Rejection) and r.code == "liquidation"
    # same stop is fine at 1x leverage (liquidation far below)
    assert isinstance(rc.plan_trade(pos("LONG", entry=50_000, sl=37_500, tp1=60_000, tp2=70_000), 100_000, 1, S), rc.TradePlan)


def test_liquidation_buffer_binds_at_higher_caps():
    wide = settings(max_leverage=10, default_leverage=10)
    p = pos("LONG", entry=50_000, sl=46_000, tp1=56_000, tp2=60_000)         # 8% stop, 10x -> liquidation ~ 9.4% away < 12%
    r = rc.plan_trade(p, 100_000, 10, wide)
    assert isinstance(r, rc.Rejection) and r.code == "liquidation"
    ok = rc.plan_trade(pos("LONG", entry=50_000, sl=48_000, tp1=53_000, tp2=56_000), 100_000, 10, wide)   # 4% stop, needs 6% < 9.4%
    assert isinstance(ok, rc.TradePlan) and ok.liq_distance_pct >= 1.5 * 4.0


def test_short_plan_liquidation_is_above_stop():
    p = rc.plan_trade(pos("SHORT", entry=50_000, sl=51_000, tp1=48_500, tp2=47_000), 10_000, 3, S)
    assert p.liquidation_price > p.sl > p.entry


def test_signal_card_fields_present():
    p = rc.plan_trade(pos(), 10_000, 2, S).asdict()
    for k in ("leverage", "notional", "margin", "liquidation_price", "fees_entry", "fees_exit_sl", "fees_roundtrip_at_sl"):
        assert p[k] > 0


# ------------------------------------------------------------------ daily gates
def closed(exit_time, pnl, entry_time=None):
    et = pd.Timestamp(exit_time, tz="UTC")
    return rc.ClosedTrade(entry_time=pd.Timestamp(entry_time or exit_time, tz="UTC") - pd.Timedelta(hours=1), exit_time=et, pnl_usd=pnl)


def test_daily_loss_limit_blocks_rest_of_utc_day_and_resets_at_midnight():
    capital = 10_000.0                                             # 3% = $300
    trades = [closed("2026-03-10 03:00", -150.0), closed("2026-03-10 06:00", -150.0)]
    entries = [t.entry_time for t in trades]
    g = rc.gate_check(pd.Timestamp("2026-03-10 23:59", tz="UTC"), capital, entries, trades, 0, S)
    assert not g and g.code == "gate:daily_loss"
    assert rc.gate_check(pd.Timestamp("2026-03-11 00:00", tz="UTC"), capital, entries, trades, 0, S)     # next UTC day
    just_under = [closed("2026-03-10 03:00", -299.0)]
    assert rc.gate_check(T, capital, [just_under[0].entry_time], just_under, 0, S)


def test_evaluate_produces_no_signal_after_daily_loss_limit():
    trades = [closed("2026-03-10 03:00", -300.0)]
    r = rc.evaluate(pos(), 10_000, 2, T, [trades[0].entry_time], trades, 0, S)
    assert isinstance(r, rc.Rejection) and r.code == "gate:daily_loss"


def test_wins_offset_losses_in_the_daily_total():
    trades = [closed("2026-03-10 01:00", -250.0), closed("2026-03-10 02:00", +200.0)]
    assert rc.gate_check(T, 10_000, [t.entry_time for t in trades], trades, 0, S)


def test_max_three_trades_per_day_counts_open_trades_too():
    entries = [pd.Timestamp(f"2026-03-10 0{h}:00", tz="UTC") for h in (1, 2, 3)]
    g = rc.gate_check(T, 10_000, entries, [], 0, S)
    assert not g and g.code == "gate:max_trades"
    yesterday = [pd.Timestamp("2026-03-09 23:00", tz="UTC")] * 3
    assert rc.gate_check(T, 10_000, yesterday, [], 0, S)


def test_cooldown_after_two_consecutive_losses_then_expires():
    ts = [closed("2026-03-10 08:00", -20.0), closed("2026-03-10 09:00", -20.0)]
    ents = [t.entry_time for t in ts]
    g = rc.gate_check(pd.Timestamp("2026-03-10 10:00", tz="UTC"), 10_000, ents, ts, 0, S)
    assert not g and g.code == "gate:cooldown"
    assert rc.gate_check(pd.Timestamp("2026-03-10 13:00", tz="UTC"), 10_000, ents, ts, 0, S)     # 09:00 + 240 min = 13:00
    mixed = [closed("2026-03-10 08:00", -20.0), closed("2026-03-10 09:00", +5.0)]
    assert rc.gate_check(pd.Timestamp("2026-03-10 09:30", tz="UTC"), 10_000, [t.entry_time for t in mixed], mixed, 0, S)
    one = [closed("2026-03-10 09:00", -20.0)]
    assert rc.gate_check(pd.Timestamp("2026-03-10 09:30", tz="UTC"), 10_000, [one[0].entry_time], one, 0, S)


def test_one_position_at_a_time():
    g = rc.gate_check(T, 10_000, [], [], 1, S)
    assert not g and g.code == "gate:open_position"
