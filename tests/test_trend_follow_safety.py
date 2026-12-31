"""Hard safety rules for trend_follow, enforced by tests (they must keep passing as later stages add modules):

  * no new module imports or names the order client (data/delta_trader.py) or any network / Telegram code;
  * the existing 5 strategies produce EXACTLY the same signals and backtest trades as before trend_follow existed
    (compared with a golden snapshot captured from the untouched tree, using pinned settings - not delta.yaml values).
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

NEW_MODULES = ["analysis/trend_indicators.py", "strategy/trend_follow.py", "strategy/trend_follow_exits.py",
               "strategy/trend_follow_backtest.py", "data/history.py"]
FORBIDDEN = ("delta_trader", "requests", "telegram", "socket", "urllib", "http.client", "websocket")
ORDER_WORDS = ("place_order", "submit_order", "send_order", "create_order", "cancel_order", "bracket_order")


def existing_new_modules():
    return [ROOT / p for p in NEW_MODULES if (ROOT / p).exists()]


def test_at_least_the_indicator_module_is_covered():
    assert ROOT / "analysis/trend_indicators.py" in existing_new_modules()


@pytest.mark.parametrize("path", existing_new_modules(), ids=lambda p: p.name)
def test_new_modules_import_no_order_or_network_code(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mods.add(n.module or "")
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
    bad = [m for m in mods if any(f in m for f in FORBIDDEN)]
    # data/history.py may use the project's GET-only DeltaClient to fetch candles; it must never touch the order client
    if path.name == "history.py":
        bad = [m for m in bad if "delta_trader" in m or "telegram" in m]
    assert not bad, f"{path.name} imports {bad}"
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not [w for w in ORDER_WORDS if w in names], f"{path.name} mentions an order call"


def test_worker_process_still_never_loads_the_order_client():
    import subprocess
    code = ("import sys; sys.path.insert(0, r'%s'); import worker, paper.catchup, paper.journal, strategy.crypto_engine;"
            "bad=[m for m in sys.modules if m.endswith('delta_trader')]; print('LOADED' if bad else 'CLEAN')" % ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120).stdout.strip()
    assert out == "CLEAN", out


def test_existing_strategies_are_unchanged_by_trend_follow():
    """Signals (stage, failed rule, side, entry) bar by bar AND full backtest trades/stats, for confirmation on and off."""
    import golden_helpers as g
    golden = json.loads(g.GOLDEN.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(g.snapshot(), sort_keys=True))
    assert set(now["trades"]) == set(golden["trades"])
    for k in golden["trades"]:
        assert now["trades"][k] == golden["trades"][k], f"backtest trades changed for {k}"
        assert now["stats"][k] == golden["stats"][k], f"backtest stats changed for {k}"
    assert now["stages"] == golden["stages"], "signal stages changed for an existing strategy"
    assert sum(len(v) for v in golden["trades"].values()) > 50, "golden file must actually contain trades"
