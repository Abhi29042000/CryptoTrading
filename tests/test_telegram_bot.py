"""Inbound Telegram: chat filtering, strict button parsing, commands, backlog handling, and the no-order guarantee."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from alert_fakes import FakeApi, FakeHost, journal_with_trade, msg, tap
from alerts.store import AlertStore
from alerts.telegram_api import TelegramError
from alerts.telegram_bot import COMMANDS, TelegramBot, decision_buttons

ROOT = Path(__file__).resolve().parents[1]


def bot(updates=(), journal=None, **kw):
    j = journal or journal_with_trade()[0]
    api = FakeApi(updates, **kw)
    host, store = FakeHost(), AlertStore(":memory:")
    store.set("tg_offset", "1")                                            # past the first-start backlog discard
    return TelegramBot(api, store, j, host, clock=lambda: pd.Timestamp("2026-12-25 09:30", tz="UTC")), api, host, store, j


# ---------------------------------------------------------------- only your chat is obeyed
def test_other_chats_are_ignored_without_a_reply():
    b, api, host, _, j = bot([msg("/pause", chat=999), msg("/status", chat=-100123, uid=2), tap("d:take:1", chat=999, uid=3)])
    assert b.poll() == 0
    assert host.calls == [] and api.sent == [] and api.answered == [] and b.ignored == 3     # not even a "who are you"
    assert j.decisions().empty


def test_chat_ids_compare_as_text_so_int_and_str_both_match():
    b, api, host, *_ = bot([msg("/status", chat="42")])
    assert b.poll() == 1 and host.calls == ["status"]


def test_the_authorised_chat_can_use_every_command():
    b, api, host, *_ = bot([msg(c, uid=i + 1) for i, c in enumerate(COMMANDS)])
    assert b.poll() == len(COMMANDS)
    assert host.calls == ["status", "last", "today", "pause", "resume"]
    assert api.sent == ["STATUS ok", "LAST ok", "TODAY ok", "paused", "resumed"]


def test_command_variants_and_chatter():
    b, api, host, *_ = bot([msg("/Status@MyBot now", uid=1), msg("hello there", uid=2), msg("/frobnicate", uid=3), msg("", uid=4)])
    b.poll()
    assert host.calls == ["status"]                                        # group-style @bot suffix and case are accepted
    assert len(api.sent) == 2 and "Commands:" in api.sent[1]               # unknown command -> help; plain chatter -> silence


# ---------------------------------------------------------------- buttons record a decision and nothing else
def test_taking_it_and_skipping_are_recorded_and_the_last_tap_wins():
    j, tid = journal_with_trade()
    b, api, _, _, _ = bot([tap(f"d:take:{tid}", uid=1, cid="a")], journal=j)
    b.poll()
    assert j.decisions().iloc[0].decision == "take" and "Nothing was ordered" in api.answered[0][1]
    assert api.removed == [(42, 7)]                                        # the keyboard is taken off so it cannot be tapped twice
    api.updates = [tap(f"d:skip:{tid}", uid=2, cid="b")]
    b.poll()
    d = j.decisions()
    assert len(d) == 1 and d.iloc[0].decision == "skip"


def test_a_tap_never_changes_the_trade_itself():
    j, tid = journal_with_trade()
    before = j.trades().drop(columns=["updated_at"]).to_dict("records")
    b, *_ = bot([tap(f"d:take:{tid}")], journal=j)
    b.poll()
    assert j.trades().drop(columns=["updated_at"]).to_dict("records") == before


@pytest.mark.parametrize("payload", ["d:take:1;DROP TABLE trades", "d:buy:1", "d:take:", "d:take:-1", "D:TAKE:1", "d:take:1 ", "d:take:12345678901",
                                     "place_bracket", "d:take:1\nd:skip:1", "../../etc/passwd", "d:take:١", "", "x" * 500])
def test_anything_but_the_exact_pattern_is_refused(payload):
    j, _ = journal_with_trade()
    b, api, host, *_ = bot([tap(payload)], journal=j)
    assert b.poll() == 0
    assert j.decisions().empty and api.answered and "Unknown" in api.answered[0][1]


def test_a_decision_for_an_alert_that_is_not_in_the_journal_is_refused():
    b, api, *_ , j = bot([tap("d:take:99999")])
    assert b.poll() == 0 and j.decisions().empty and "no longer" in api.answered[0][1]


def test_button_layout_hides_open_app_unless_there_is_a_real_url():
    assert [b["callback_data"] for b in decision_buttons(7)[0]] == ["d:take:7", "d:skip:7"] and len(decision_buttons(7)) == 1
    rows = decision_buttons(7, "https://example.com/app")
    assert rows[1][0]["url"] == "https://example.com/app"


# ---------------------------------------------------------------- polling behaviour
def test_the_first_poll_ever_discards_the_backlog():
    api = FakeApi([msg("/pause", uid=10), msg("/pause", uid=11)])
    host, store = FakeHost(), AlertStore(":memory:")
    b = TelegramBot(api, store, journal_with_trade()[0], host)
    assert b.poll() == 0 and host.calls == [] and store.get("tg_offset") == "12"    # nothing acted on; offset moved past it
    api.updates = [msg("/status", uid=12)]
    assert b.poll() == 1 and host.calls == ["status"] and api.offsets[-1] == 12


def test_offset_advances_so_an_update_is_never_handled_twice():
    b, api, host, store, _ = bot([msg("/status", uid=5), msg("/today", uid=6)])
    b.poll()
    assert store.get("tg_offset") == "7"
    b.poll()
    assert api.offsets == [1, 7] and host.calls == ["status", "today"]


def test_a_conflicting_poller_backs_off_for_five_minutes_without_raising():
    b, api, host, store, _ = bot(fail=TelegramError("getUpdates", 409))
    assert b.poll() == 0
    n = len(api.offsets)
    assert b.poll() == 0 and len(api.offsets) == n                         # inside the back-off window: no request at all
    assert pd.Timestamp(store.get("tg_backoff_until")) == pd.Timestamp("2026-12-25 09:35", tz="UTC")


def test_a_refused_token_switches_the_bot_off_but_never_raises():
    b, api, *_ = bot(fail=TelegramError("getUpdates", 401))
    assert b.poll() == 0 and b.disabled
    assert b.poll() == 0 and len(api.offsets) == 1


def test_network_trouble_is_swallowed():
    b, *_ = bot(fail=RuntimeError("boom"))
    assert b.poll() == 0


# ---------------------------------------------------------------- THE NO-ORDER GUARANTEE
def test_the_worker_and_bot_modules_never_import_the_order_client():
    """In a clean interpreter: import everything the worker process loads and check data.delta_trader is not among it."""
    code = ("import sys, worker, alerts.telegram_bot, alerts.telegram_api, alerts.digest, alerts.outbox, charts.snapshot;"
            "bad = [m for m in sys.modules if m.endswith('delta_trader')];"
            "print('LOADED:' + ','.join(bad)) if bad else print('CLEAN')")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-400:]
    assert out.stdout.strip().endswith("CLEAN"), out.stdout


def test_no_alert_module_imports_or_names_the_order_client():
    """Static check on the code itself (docstrings may talk about it): no import of it, no call to its methods."""
    import ast
    forbidden_names = {"DeltaTestnetTrader", "place_bracket", "close_position"}
    for f in list((ROOT / "alerts").glob("*.py")) + [ROOT / "worker.py", ROOT / "charts" / "snapshot.py"]:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any("delta_trader" in a.name for a in node.names), f"{f.name} imports the order client"
            elif isinstance(node, ast.ImportFrom):
                assert "delta_trader" not in (node.module or "") and not any("delta_trader" in a.name for a in node.names), f.name
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_names, f"{f.name} names {node.id}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_names, f"{f.name} uses .{node.attr}"


def test_hostile_payloads_cannot_reach_a_single_trader_method(monkeypatch):
    """Even with the order client imported and every method booby-trapped, nothing the bot can be sent makes it run."""
    from data import delta_trader as dt

    def boom(*a, **k):
        raise AssertionError("an order path was reached from Telegram input")

    for name in ("place_bracket", "close_position", "_call", "positions", "open_orders", "__init__"):
        monkeypatch.setattr(dt.DeltaTestnetTrader, name, boom)
    j, tid = journal_with_trade()
    hostile = [tap(p, uid=i + 1) for i, p in enumerate(["d:take:1;place_bracket", "place_bracket", "close_position", "d:buy:1",
                                                         f"d:take:{tid}", f"d:skip:{tid}", "{'cmd':'order'}", "d:take:1\nclose"])]
    hostile += [msg(t, uid=50 + i) for i, t in enumerate(["/buy", "/sell 1", "/order BTCUSD", "/close", "/place_bracket", "/long", "/confirm",
                                                           "/pause; close_position()", "buy now"])]
    b, api, host, *_ = bot(hostile, journal=j)
    b.poll()                                                                 # an AssertionError here would fail the test
    assert set(host.calls) <= {"pause"}                                      # the only command that can act is /pause (alerts flag)
    assert list(j.decisions().decision) == ["skip"]                          # the valid taps just recorded an answer (last one wins)


def test_buttons_and_commands_leave_the_trade_table_untouched():
    j, tid = journal_with_trade()
    snapshot = lambda: j.trades().drop(columns=["updated_at"]).to_dict("records")
    before = snapshot()
    b, *_ = bot([tap(f"d:take:{tid}", uid=1), msg("/pause", uid=2), msg("/resume", uid=3), msg("/status", uid=4)], journal=j)
    b.poll()
    assert snapshot() == before and len(j.decisions()) == 1
