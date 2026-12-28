"""Catch-up: trades the worker would have taken while it was off are RECORDED (paper journal, source='backfill'),
never alerted as tradeable and never sent anywhere."""
import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import worker as wk
from alerts.channels import Notifier
from alerts.store import AlertStore
from data import delta_settings as ds
from data import synthetic
from data.feeds import Snapshot
from paper import catchup
from paper.journal import Journal
from strategy.crypto_engine import SignalOutcome

S = ds.load_settings()
DF = synthetic.make_btc(400, seed=11)
BAR = pd.Timedelta(minutes=15)
STRATS = ("trend_pullback",)


def fires_at(*bars, side="LONG"):
    """Stand-in for crypto_signal_detail: a confirmed outcome on exactly these bar numbers, nothing elsewhere."""
    def f(ctx, pats, levels, i, name, s):
        if i not in bars:
            return [SignalOutcome("none", name)]
        e = float(DF.open.iloc[i + 1])
        p = SimpleNamespace(side=side, time=DF.index[i], entry=e, sl=e - 300.0, tp1=e + 540.0, tp2=e + 900.0, rr=1.8, score=4.0,
                            strategy=name, reasons=["test"])
        return [SignalOutcome("confirmed", name, side, p, trigger_time=DF.index[i - 1], confirm_time=DF.index[i])]
    return f


def journal():
    return Journal(":memory:", S)


def run(j, bars, last_done_bar=150, df=DF, max_hours=catchup.MAX_HOURS, monkeypatch=None, **kw):
    monkeypatch.setattr(catchup, "crypto_signal_detail", fires_at(*bars, **kw))
    return catchup.run(j, df, S, "BTCUSD", "15m", STRATS, 5000, 2, df.index[last_done_bar], max_hours)


def test_a_missed_trade_is_recorded_with_entry_stop_target_and_outcome(monkeypatch):
    j = journal()
    res = run(j, [200], monkeypatch=monkeypatch)
    assert res.checked == 398 - 150 and res.first == DF.index[151] and res.last == DF.index[398]
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t["source"] == "backfill" and t["side"] == "LONG" and t["strategy"] == "trend_pullback"
    assert t["sl"] < t["entry"] < t["tp1"] and t["contracts"] > 0
    assert t["status"] in ("closed", "open") and (t["status"] != "closed" or t["exit_reason"] and t["net_pnl"] is not None)
    assert len(j.trades()) == 1


def test_running_it_again_never_duplicates(monkeypatch):
    j = journal()
    run(j, [200], monkeypatch=monkeypatch)
    again = run(j, [200], monkeypatch=monkeypatch)
    assert again.trades == [] and len(j.trades()) == 1


def test_a_trade_the_live_worker_already_logged_is_not_logged_again(monkeypatch):
    j = journal()
    p = fires_at(200)(None, None, None, 200, "trend_pullback", S)[0].position
    from strategy import risk_crypto as rc
    plan = rc.evaluate(p, 5000, 2, DF.index[200] + BAR, [], [], 0, S, day_start_capital=5000)
    assert plan and j.log_signal(p, plan, 5000, "BTCUSD", "15m", "worker")
    res = run(j, [200], monkeypatch=monkeypatch)
    assert res.trades == [] and len(j.trades()) == 1 and j.trades().source.iloc[0] == "worker"


def test_one_position_at_a_time_holds_while_catching_up(monkeypatch):
    j = journal()
    res = run(j, [200, 201], monkeypatch=monkeypatch)                      # a second signal on the very next candle
    assert len(res.trades) == 1                                           # the first is still open, so the second is not taken


def test_only_candles_after_the_last_handled_one_and_before_the_newest(monkeypatch):
    j = journal()
    assert run(j, [], last_done_bar=398, monkeypatch=monkeypatch) is None  # nothing in between
    assert run(j, [], last_done_bar=399, monkeypatch=monkeypatch) is None
    res = run(j, [399], last_done_bar=300, monkeypatch=monkeypatch)        # the newest candle belongs to the normal flow
    assert res.last == DF.index[398] and res.trades == []


def test_the_automatic_lookback_is_capped(monkeypatch):
    j = journal()
    res = run(j, [], max_hours=2, monkeypatch=monkeypatch)
    assert res.first >= DF.index[-1] - pd.Timedelta(hours=2) and res.checked <= 8
    explicit = run(j, [], max_hours=None, monkeypatch=monkeypatch)
    assert explicit.checked == 398 - 150


def test_the_message_is_records_only_and_cannot_pass_for_a_live_alert(monkeypatch):
    from alerts.format import AlertContext, format_catch_up
    j = journal()
    c = AlertContext("BTCUSD", "15m", "Asia/Kolkata")
    for res in (run(j, [200], monkeypatch=monkeypatch), run(journal(), [], monkeypatch=monkeypatch)):
        text = format_catch_up(res, c)
        assert "RECORDS ONLY" in text and "no order was placed" in text
        assert " | LONG" not in text and " | SHORT" not in text
    text = format_catch_up(run(journal(), [200], monkeypatch=monkeypatch), c)
    assert "#1 LONG (trend_pullback)" in text and "SL " in text and "TP " in text and "entry " in text
    assert "No trade would have been taken" in format_catch_up(run(journal(), [], monkeypatch=monkeypatch), c)


def test_the_module_has_no_order_or_network_code():
    tree = ast.parse(Path(catchup.__file__).read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and ("delta_trader" in m or "requests" in m or "telegram" in m or "client" in m) for m in mods), mods


# ------------------------------------------------------------------ inside the worker
class OneShot:
    exhausted, check_stale = False, False

    def __init__(self, n=300):
        now = DF.index[n] + pd.Timedelta(seconds=5)
        self.snap = Snapshot(DF.iloc[:n], None, float(DF.open.iloc[n]), 0.0, now, now)

    def poll(self):
        return self.snap


def worker(monkeypatch, tmp_path, signals=(200,), n=300):
    monkeypatch.setattr(catchup, "crypto_signal_detail", fires_at(*signals))
    monkeypatch.setattr(wk, "crypto_signal_detail", lambda *a: [SignalOutcome("none", "trend_pullback")])
    out = []
    path = str(tmp_path / "w.sqlite")
    cfg = ds.Alerts(terminal=True, sound=False, desktop=False, telegram=False, banner_minutes=60)
    w = wk.Worker(OneShot(n), Journal(path, S), AlertStore(path), Notifier(cfg, out=out.append), S, "BTCUSD", "15m", STRATS, 5000, 2)
    return w, out


def test_worker_catches_up_on_its_first_poll_and_sends_one_records_only_summary(monkeypatch, tmp_path):
    w, out = worker(monkeypatch, tmp_path)
    w.store.set("last_candle:BTCUSD:15m", DF.index[150].isoformat())      # it was last running at bar 150
    w.tick()
    trades = w.journal.trades()
    assert list(trades.source) == ["backfill"] and trades.side.iloc[0] == "LONG"
    text = "\n".join(out)
    assert text.count("CATCH-UP") == 1 and "RECORDS ONLY" in text
    assert " | LONG" not in text and "CONFIRMED" not in text              # not alerted as a live, tradeable setup
    assert not w.journal.decisions().shape[0]                             # and no button / decision was created
    w.tick()
    assert text.count("CATCH-UP") == 1 and len(w.journal.trades()) == 1   # once per start


def test_first_ever_run_has_nothing_to_catch_up(monkeypatch, tmp_path):
    w, out = worker(monkeypatch, tmp_path)
    w.tick()
    assert w.journal.trades().empty and "CATCH-UP" not in "\n".join(out)


def test_explicit_backfill_since_is_used_even_without_history(monkeypatch, tmp_path):
    w, out = worker(monkeypatch, tmp_path)
    w.backfill_since = DF.index[150]
    w.tick()
    assert len(w.journal.trades()) == 1 and "CATCH-UP" in "\n".join(out)


def test_a_short_gap_with_no_trade_stays_silent(monkeypatch, tmp_path):
    w, out = worker(monkeypatch, tmp_path, signals=())
    w.store.set("last_candle:BTCUSD:15m", DF.index[295].isoformat())      # 3 candles missed: not worth a message
    w.tick()
    assert "CATCH-UP" not in "\n".join(out) and w.journal.trades().empty


def test_a_catch_up_failure_never_stops_live_signalling(monkeypatch, tmp_path):
    w, out = worker(monkeypatch, tmp_path)
    monkeypatch.setattr(catchup, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    w.store.set("last_candle:BTCUSD:15m", DF.index[150].isoformat())
    res = w.tick()
    assert res["status"] == "ok" and w.store.get("last_candle:BTCUSD:15m") == DF.index[299].isoformat()


def test_cli_flag_is_validated():
    a = wk.parse_args(["--backfill-since", "2026-12-28 00:00"])
    assert a.backfill_since == "2026-12-28 00:00"
