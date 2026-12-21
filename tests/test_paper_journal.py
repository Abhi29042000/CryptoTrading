"""Paper journal: signal logging, deduplication, fill simulation on later candles, gate state, statistics, N=50 readiness."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import paper.runner as runner
from data import delta_settings as ds
from paper import stats as pstats
from paper.journal import Journal
from strategy import risk_crypto as rc
from strategy.crypto_sim import simulate_trade

T0 = pd.Timestamp("2026-03-10 06:45", tz="UTC")          # signal bar (open time); entry fills at the 07:00 bar's open


def settings(**sections):
    raw = yaml.safe_load(ds.DEFAULT_YAML.read_text(encoding="utf-8"))
    raw["paper"]["entry_mode"] = "next_open"                 # legacy fill rules; limit-entry rules are tested in test_paper_fills.py
    for sec, over in sections.items():
        raw[sec].update(over)
    return ds.parse(raw)


S = settings(paper={"entry_mode": "next_open"})     # legacy fill rules; limit-entry rules are tested in test_paper_fills.py


def pos(side="LONG", t=T0, strategy="breakout", entry=50_000.0, sl=49_000.0, tp1=51_500.0, tp2=53_000.0):
    return SimpleNamespace(side=side, time=t, entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=1.5, score=4.0 if side == "LONG" else -4.0,
                           strategy=strategy, reasons=["because"])


def candles(rows, start="2026-03-10 07:00"):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.date_range(start, periods=len(rows), freq="15min", tz="UTC"))
    df["volume"] = 1000.0
    return df


def new_journal(tmp_path=None, s=S):
    return Journal(":memory:" if tmp_path is None else tmp_path / "j.sqlite", s)


def taken(p=None, capital=10_000):
    p = p or pos()
    return p, rc.plan_trade(p, capital, 2, S, slippage_bps=0)


# ------------------------------------------------------------------ logging
def test_signal_logged_with_all_card_fields_and_reasons():
    j = new_journal()
    p, plan = taken()
    rid = j.log_signal(p, plan, 10_000)
    row = j.trades().iloc[0]
    assert rid == 1 and row.status == "pending" and row.side == "LONG" and row.strategy == "breakout"
    for k in ("entry", "sl", "tp1", "tp2", "contracts", "leverage", "notional", "margin", "liq_price", "risk_usd", "fees_est"):
        assert row[k] > 0
    assert row.signal_time == T0 and json.loads(row.reasons) == ["because"]


def test_duplicate_signal_for_same_bar_strategy_side_is_ignored():
    j = new_journal()
    p, plan = taken()
    assert j.log_signal(p, plan, 10_000) == 1 and j.log_signal(p, plan, 10_000) is None
    assert len(j.trades()) == 1
    assert j.log_signal(pos(strategy="reversal"), plan, 10_000) == 2           # different strategy, same bar: its own row


def test_rejected_signals_are_journaled_but_never_counted_as_trades():
    j = new_journal()
    j.log_signal(pos(), rc.Rejection("gate:daily_loss", "limit hit"), 10_000)
    r = j.trades().iloc[0]
    assert r.status == "rejected" and r.reject_code == "gate:daily_loss"
    entries, closed, open_n = j.gate_state(T0 + pd.Timedelta(days=1))
    assert (entries, closed, open_n) == ([], [], 0)
    assert j.update_fills(candles([(50_000, 50_100, 49_900, 50_000)])) == 0


def test_journal_persists_on_disk_and_exports_csv(tmp_path):
    j = new_journal(tmp_path)
    p, plan = taken()
    j.log_signal(p, plan, 10_000)
    assert len(Journal(tmp_path / "j.sqlite", S).trades()) == 1
    out = j.export_csv(tmp_path / "x" / "journal.csv")
    assert pd.read_csv(out).loc[0, "strategy"] == "breakout"


# ------------------------------------------------------------------ fill simulation on later candles
def test_pending_until_next_bar_then_fills_at_next_open_and_stays_open():
    j = new_journal()
    p, plan = taken()
    j.log_signal(p, plan, 10_000)
    assert j.update_fills(candles([(50_000, 50_000, 50_000, 50_000)]).iloc[:0]) == 0
    assert j.trades().iloc[0].status == "pending"
    j.update_fills(candles([(50_020, 50_100, 49_900, 50_050), (50_050, 50_200, 49_950, 50_100)]))
    r = j.trades().iloc[0]
    assert r.status == "open" and r.entry_time == pd.Timestamp("2026-03-10 07:00", tz="UTC")
    assert r.entry_price == pytest.approx(50_020 * (1 + S.backtest.slippage_bps / 1e4)) and pd.isna(r.exit_time)
    assert r.remaining_contracts == plan.contracts


def test_candle_at_or_before_the_signal_bar_is_never_used_for_the_fill():
    j = new_journal()
    p, plan = taken()
    j.log_signal(p, plan, 10_000)
    early = candles([(1, 1_000_000, 0.5, 1)] * 3, start="2026-03-10 06:15")        # 06:15, 06:30, 06:45 = signal bar itself
    assert j.update_fills(early) == 0 and j.trades().iloc[0].status == "pending"


def test_target_fill_closes_trade_and_matches_the_backtest_simulator():
    j = new_journal()
    p, plan = taken()
    j.log_signal(p, plan, 10_000)
    rows = [(50_000, 50_100, 49_900, 50_050), (50_050, 51_600, 50_000, 51_500), (51_500, 53_100, 51_400, 53_000)]
    j.update_fills(candles(rows))
    r = j.trades().iloc[0]
    ref = simulate_trade(plan, candles(rows), S)
    assert r.status == "closed" and r.exit_reason == "TP2" == ref.exit_reason
    assert r.net_pnl == pytest.approx(ref.net_pnl) and r.r_multiple == pytest.approx(ref.r_multiple) and r.fees == pytest.approx(ref.fees)
    assert r.exit_time == pd.Timestamp("2026-03-10 07:30", tz="UTC")


def test_update_is_idempotent_and_extends_as_new_bars_arrive():
    j = new_journal()
    p, plan = taken()
    j.log_signal(p, plan, 10_000)
    rows = [(50_000, 50_100, 49_900, 50_050)] * 3
    j.update_fills(candles(rows))
    a = j.trades().iloc[0].to_dict()
    j.update_fills(candles(rows))
    assert j.trades().iloc[0].to_dict()["net_pnl"] == a["net_pnl"] and j.trades().iloc[0].status == "open"
    j.update_fills(candles(rows + [(50_050, 50_100, 48_800, 49_000)]))                # stop hit on the new bar
    r = j.trades().iloc[0]
    assert r.status == "closed" and r.exit_reason == "SL" and r.net_pnl < 0 and -1.5 < r.r_multiple < -0.8
    n_before = j.update_fills(candles(rows + [(50_050, 50_100, 48_800, 49_000)]))
    assert n_before == 0                                                              # closed trades are left alone


def test_short_trade_fill_and_stop():
    j = new_journal()
    p = pos("SHORT", entry=50_000, sl=51_000, tp1=48_500, tp2=47_000)
    plan = rc.plan_trade(p, 10_000, 2, S, slippage_bps=0)
    j.log_signal(p, plan, 10_000)
    j.update_fills(candles([(50_000, 51_200, 49_900, 51_000)]))
    r = j.trades().iloc[0]
    assert r.status == "closed" and r.exit_reason == "SL" and r.net_pnl < 0


# ------------------------------------------------------------------ gate state as of a moment in time
def test_gate_state_only_counts_what_had_happened_by_then():
    j = new_journal()
    p, plan = taken()
    j.log_signal(p, plan, 10_000)
    j.update_fills(candles([(50_000, 50_100, 48_800, 49_000)]))                        # entry+stop in the 07:00 bar
    after = pd.Timestamp("2026-03-10 12:00", tz="UTC")
    entries, closed, open_n = j.gate_state(after)
    assert len(entries) == 1 and len(closed) == 1 and open_n == 0 and closed[0].pnl_usd < 0
    bar = pd.Timedelta("15min")
    e2, c2, o2 = j.gate_state(pd.Timestamp("2026-03-10 07:00", tz="UTC"), bar)         # the exit bar opens 07:00 and closes 07:15
    assert c2 == [] and o2 == 1
    assert len(j.gate_state(pd.Timestamp("2026-03-10 07:15", tz="UTC"), bar)[1]) == 1
    assert j.gate_state(T0 - pd.Timedelta(hours=1)) == ([], [], 0)


# ------------------------------------------------------------------ statistics + N=50 readiness
def closed_df(rs, strategy="breakout", usd_per_r=50.0):
    return pd.DataFrame({"strategy": strategy, "r_multiple": rs, "net_pnl": [r * usd_per_r for r in rs],
                         "fees": 1.0, "funding": 0.1})


def test_summary_win_rate_avg_r_expectancy_and_profit_factor():
    st = pstats.summarize(closed_df([2.0, -1.0, -1.0, 2.0]))
    assert st["trades"] == 4 and st["win_rate_pct"] == 50.0 and st["avg_R"] == 0.5 == st["expectancy_R"]
    assert st["expectancy_usd"] == 25.0 and st["profit_factor"] == 2.0 and st["total_R"] == 2.0
    assert st["win_rate_ci95"][0] < 50 < st["win_rate_ci95"][1] and st["avg_R_ci95"][0] < 0.5 < st["avg_R_ci95"][1]
    assert pstats.summarize(closed_df([])) == {"trades": 0}


def test_per_strategy_breakdown():
    df = pd.concat([closed_df([1.0, -1.0, 1.0], "breakout"), closed_df([-1.0, -1.0], "reversal")], ignore_index=True)
    ps = pstats.per_strategy(df).set_index("strategy")
    assert ps.loc["breakout", "trades"] == 3 and ps.loc["breakout", "avg_R"] == pytest.approx(0.333, abs=1e-3)
    assert ps.loc["reversal", "win_rate_pct"] == 0.0 and ps.loc["reversal", "trades"] == 2


def test_wilson_interval_bounds():
    lo, hi = pstats.wilson_interval(0, 10)
    assert lo == 0 and 0 < hi < 40
    assert all(np.isnan(x) for x in pstats.wilson_interval(0, 0))


@pytest.mark.parametrize("n", [0, 1, 49])
def test_below_fifty_closed_trades_shows_progress_only(n):
    rd = pstats.readiness(n, 50, {})                                                    # `overall` is never touched below the threshold
    assert rd["reached"] is False and f"{n} of 50" in rd["message"]
    assert "win rate" not in rd["message"].lower() and "average R" not in rd["message"]


def test_at_fifty_states_statistics_only_and_never_says_go_live():
    rs = [1.5, -1.0] * 25
    n = len(rs)
    rd = pstats.readiness(n, 50, pstats.summarize(closed_df(rs)))
    msg = rd["message"].lower()
    assert rd["reached"] is True and "statistics only" in msg and "win rate 50.0%" in msg and "average r 0.25" in msg
    for banned in ("go live", "ready for live", "ready to trade", "you should", "recommend trading"):
        assert banned not in msg
    assert "not a recommendation" in msg
    assert pstats.readiness(50, 50, pstats.summarize(closed_df(rs)))["reached"] and not pstats.readiness(49, 50, {})["reached"]


def test_min_closed_trades_threshold_comes_from_config():
    assert S.paper.min_closed_trades_for_stats_message == 50


# ------------------------------------------------------------------ runner: scan, journal, fills, gate
def flat_df(n=400, seed=1):
    rng = np.random.default_rng(seed)
    px = 50_000 + rng.normal(0, 5, n)
    return pd.DataFrame({"open": px, "high": px + 10, "low": px - 10, "close": px, "volume": 1000.0, "funding_pct": 0.01},
                        index=pd.date_range("2026-03-01", periods=n, freq="15min", tz="UTC"))


def patch_signal(monkeypatch, every=100, sl_pct=0.02, tp_pct=0.04, first=60):
    def fake(ctx, pats, levels, i, strategy, s):
        if i < first or i % every:
            return None, None
        e = float(ctx.close.iloc[i])
        return SimpleNamespace(side="LONG", time=ctx.index[i], entry=e, sl=e * (1 - sl_pct), tp1=e * (1 + tp_pct), tp2=e * (1 + 2 * tp_pct),
                               rr=2.0, score=4.0, strategy=strategy, reasons=["patched"]), None
    monkeypatch.setattr(runner, "crypto_signal_ex", fake)


def test_scan_logs_every_signal_simulates_fills_and_is_idempotent(monkeypatch):
    patch_signal(monkeypatch)
    s_nc = settings(risk={"cooldown_after_consecutive_losses": 0}, paper={"catchup_bars": 1000})   # time-stopped trades lose fees: no cooldown
    j = new_journal(s=s_nc)
    df = flat_df()
    res = runner.scan_and_log(j, df, s_nc, 10_000, 2, strategies=("breakout",))
    t = j.trades()
    assert res.new_signals == 3 == len(t) and (t.status == "closed").all() and (t.exit_reason == "TIME").all()
    assert list(t.signal_time) == [df.index[i] for i in (100, 200, 300)]
    again = runner.scan_and_log(j, df, s_nc, 10_000, 2, strategies=("breakout",))
    assert again.new_signals == 0 and len(j.trades()) == 3


def test_scan_picks_up_only_new_bars_on_the_next_refresh(monkeypatch):
    patch_signal(monkeypatch, every=100)
    s_nc = settings(risk={"cooldown_after_consecutive_losses": 0}, paper={"catchup_bars": 1000})
    j = new_journal(s=s_nc)
    df = flat_df(450)
    runner.scan_and_log(j, df.iloc[:250], s_nc, 10_000, 2, strategies=("breakout",))
    assert len(j.trades()) == 2                                                        # bars 100, 200
    runner.scan_and_log(j, df, s_nc, 10_000, 2, strategies=("breakout",))
    t = j.trades()
    assert len(t) == 4 and t.signal_time.is_unique                                     # + bars 300, 400


def test_scan_applies_the_risk_gate_and_generates_no_signal_when_blocked(monkeypatch):
    s2 = settings(risk={"risk_per_trade_pct": 2.0, "cooldown_after_consecutive_losses": 0, "max_trades_per_day": 99}, paper={"catchup_bars": 1000})
    n = 300
    px = 50_000 * 0.9985 ** np.arange(n)
    df = pd.DataFrame({"open": px, "high": px * 1.0001, "low": px * 0.9995, "close": px, "volume": 1000.0},
                      index=pd.date_range("2026-03-01", periods=n, freq="15min", tz="UTC"))
    patch_signal(monkeypatch, every=1, sl_pct=0.01, tp_pct=0.5, first=60)
    j = new_journal(s=s2)
    runner.scan_and_log(j, df, s2, 10_000, 2, strategies=("breakout",))
    t = j.trades()
    assert (t.status != "rejected").all()                  # gate closed => no signal generated, so nothing to reject or journal
    assert (t.groupby(t.entry_time.dt.normalize()).size() <= 2).all()    # -3% daily limit after two ~-1.8% stops


def test_one_position_at_a_time_across_strategies(monkeypatch):
    s1 = settings(risk={"cooldown_after_consecutive_losses": 0, "daily_loss_limit_pct": 100.0, "max_trades_per_day": 99}, paper={"catchup_bars": 1000})
    patch_signal(monkeypatch, every=1, sl_pct=0.02, tp_pct=0.04, first=60)         # every strategy fires on every bar
    j = new_journal(s=s1)
    runner.scan_and_log(j, flat_df(400), s1, 10_000, 2, strategies=("breakout", "reversal", "trend_pullback"))
    t = j.trades().sort_values("entry_time")
    assert len(t) >= 2 and (t.status.iloc[:-1] == "closed").all()          # the last one may still be running when the data ends
    assert (t.entry_time.iloc[1:].to_numpy() > t.exit_time.iloc[:-1].to_numpy()).all()      # no overlap: next entry after previous exit
    assert t.groupby("signal_time").size().max() == 1                                       # one strategy per bar takes the slot


def test_scan_only_examines_new_bars_after_the_watermark(monkeypatch):
    calls = []
    def spy(ctx, pats, levels, i, strategy, s):
        calls.append(i)
        return None, None
    monkeypatch.setattr(runner, "crypto_signal_ex", spy)
    s1 = settings(paper={"catchup_bars": 1000})
    j = new_journal(s=s1)
    df = flat_df(300)
    runner.scan_and_log(j, df.iloc[:250], s1, 10_000, 2, strategies=("breakout",))
    calls.clear()
    runner.scan_and_log(j, df, s1, 10_000, 2, strategies=("breakout",))
    assert calls == list(range(250, 300))


def test_scan_refuses_leverage_above_cap():
    with pytest.raises(rc.LeverageError):
        runner.scan_and_log(new_journal(), flat_df(100), S, 10_000, 4)
