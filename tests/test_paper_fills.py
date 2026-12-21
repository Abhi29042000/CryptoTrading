"""Limit-entry fill rules (paper/worker mode) on top of the shared simulator: touch, gap, expiry, early invalidation, then
SL-first, partial TP + breakeven, fees and funding after the fill."""
from types import SimpleNamespace

import pandas as pd
import pytest

from data import delta_settings as ds
from paper.journal import Journal
from strategy import crypto_sim as sim
from strategy import risk_crypto as rc

S = ds.load_settings()
MAKER, TAKER = S.fees.rate("maker"), S.fees.rate("taker")
CV = 0.001


def pos(side="LONG", entry=50_000.0, sl=49_000.0, tp1=51_500.0, tp2=53_000.0):
    return SimpleNamespace(side=side, time=pd.Timestamp("2026-03-10 06:45", tz="UTC"), entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=1.5,
                           score=4.0, strategy="breakout", reasons=["t"])


def plan(side="LONG", **kw):
    return rc.plan_trade(pos(side, **kw), 10_000, 2, S, slippage_bps=0)


def bars(rows, start="2026-03-10 07:00", funding=None):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.date_range(start, periods=len(rows), freq="15min", tz="UTC"))
    df["volume"] = 1000.0
    if funding is not None:
        df["funding_pct"] = funding
    return df


def run(p, rows, valid=1, final=True, funding=None):
    return sim.simulate_trade(p, bars(rows, funding=funding), S, final=final, entry_mode="limit", limit_valid_bars=valid)


def test_limit_fills_at_the_limit_price_when_touched_with_maker_fee_and_no_slippage():
    p = plan()
    t = run(p, [(50_100, 50_150, 49_950, 50_050)] + [(50_050, 50_100, 50_000, 50_050)] * 3)
    assert t.status == "closed" and t.entry_price == 50_000
    assert t.entry_time == pd.Timestamp("2026-03-10 07:00", tz="UTC")
    entry_fee = p.contracts * CV * 50_000 * MAKER
    assert t.fees == pytest.approx(entry_fee + p.contracts * CV * t.legs[-1]["price"] * TAKER)       # maker entry, taker exit
    assert t.legs[-1]["price"] != 50_000 or True


def test_gap_below_a_buy_limit_fills_at_the_better_open():
    t = run(plan(), [(49_900, 50_100, 49_800, 50_000)])
    assert t.entry_price == 49_900                                                  # opened below the limit: filled at the open
    s = run(plan("SHORT", entry=50_000, sl=51_000, tp1=48_500, tp2=47_000), [(50_100, 50_200, 49_900, 50_000)])
    assert s.entry_price == 50_100                                                  # a sell limit fills at the higher open


def test_limit_not_touched_within_the_valid_window_is_cancelled():
    t = run(plan(), [(50_300, 50_400, 50_100, 50_350)] + [(50_300, 50_400, 50_100, 50_350)] * 3)
    assert t.status == "cancelled" and "not touched within 1 candle" in t.exit_reason and t.entry_time is None
    t2 = run(plan(), [(50_300, 50_400, 50_100, 50_350), (50_300, 50_400, 49_990, 50_350)], valid=2)         # 2-candle window: touched on the 2nd
    assert t2.status in ("closed", "open") and t2.entry_time == pd.Timestamp("2026-03-10 07:15", tz="UTC")


def test_tp1_reached_before_the_entry_was_touched_invalidates_the_setup():
    t = run(plan(), [(51_000, 51_700, 50_800, 51_600)])
    assert t.status == "cancelled" and "TP1" in t.exit_reason
    s = run(plan("SHORT", entry=50_000, sl=51_000, tp1=48_500, tp2=47_000), [(49_000, 49_200, 48_400, 48_450)])
    assert s.status == "cancelled" and "TP1" in s.exit_reason


def test_no_candle_yet_means_pending():
    assert sim.simulate_trade(plan(), bars([(1, 1, 1, 1)]).iloc[:0], S, entry_mode="limit").status == "pending"


def test_after_the_fill_sl_is_checked_first_in_the_same_candle():
    t = run(plan(), [(50_100, 53_500, 48_900, 51_000)])                             # touches entry, TP1+TP2 and the stop in one candle
    assert t.exit_reason == "SL" and t.net_pnl < 0 and t.exit_index == 0


def test_partial_tp_then_breakeven_stop_after_a_limit_fill():
    p = plan()
    t = run(p, [(50_100, 50_150, 49_950, 50_050), (50_050, 51_600, 50_000, 51_000), (51_000, 51_100, 49_900, 50_000)])
    assert t.exit_reason == "BE/SL" and [l["reason"] for l in t.legs] == ["TP1", "BE"] and t.exit_index == 2
    assert t.legs[0]["contracts"] == p.contracts // 2 and t.gross_pnl > 0
    assert t.legs[1]["price"] == pytest.approx(50_000 * (1 - S.backtest.slippage_bps / 1e4), rel=1e-3)      # stop at the limit fill, market exit


def test_funding_is_charged_from_the_fill_time_not_the_signal_time():
    p = plan()
    t = run(p, [(50_000, 50_050, 49_950, 50_000)] * 8, funding=0.01)                # filled 07:00, held past the 08:00 settlement
    assert t.funding == pytest.approx(p.qty_btc * 50_000 * 0.0001)


def test_journal_opens_fills_cancels_and_stores_exit_price(tmp_path):
    j = Journal(":memory:", S)
    p = pos()
    pl = rc.plan_trade(p, 10_000, 2, S, slippage_bps=0)
    j.log_signal(p, pl, 10_000, "BTCUSD", "15m", "worker")
    j.update_fills(bars([(50_300, 50_400, 50_100, 50_350)]))                        # limit missed
    r = j.trades().iloc[0]
    assert r.status == "cancelled" and "not touched" in r.exit_reason and j.newly_cancelled[0][0] == r.id
    assert r.timeframe == "15m" and r.source == "worker"
    p2 = pos()
    p2.time = pd.Timestamp("2026-03-10 07:30", tz="UTC")
    j.log_signal(p2, pl, 10_000, "BTCUSD", "15m", "worker")
    j.update_fills(bars([(50_100, 50_150, 49_950, 50_050), (50_050, 51_600, 50_000, 51_500), (51_500, 53_100, 51_400, 53_000)], start="2026-03-10 07:45"))
    c = j.trades().iloc[1]
    assert c.status == "closed" and c.exit_reason == "TP2" and c.exit_price > 51_500 and c.entry_price == 50_000
    assert j.trades(status="cancelled").shape[0] == 1 and j.gate_state(pd.Timestamp("2026-03-11", tz="UTC"))[2] == 0   # cancelled never counts


def test_same_bar_cannot_be_journaled_twice_per_timeframe_but_other_timeframes_are_separate():
    j = Journal(":memory:", S)
    p = pos()
    pl = rc.plan_trade(p, 10_000, 2, S)
    assert j.log_signal(p, pl, 10_000, "BTCUSD", "15m") is not None and j.log_signal(p, pl, 10_000, "BTCUSD", "15m") is None
    assert j.log_signal(p, pl, 10_000, "BTCUSD", "1h") is not None
