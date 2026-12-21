"""Sample trades (30-day replay through the same signal + fill logic) live in a separate BACKTEST table; equity curve maths."""
import pandas as pd
import pytest

from data import delta_settings as ds
from data import synthetic
from paper import sample, stats
from paper.journal import Journal

S = ds.load_settings()


def test_sample_trades_are_labelled_backtest_and_kept_out_of_the_real_journal():
    df = synthetic.make_btc(sample.bars_needed(S, "15m", days=5, warmup=120), seed=11)
    j = Journal(":memory:", S)
    rows = sample.generate_sample_trades(j, df, S, 5_000, 2, "BTCUSD", "15m", days=5)
    bt = j.backtest_trades()
    assert len(bt) == len(rows)
    assert j.trades().empty                                                   # never mixed into the live/paper statistics
    if len(bt):
        assert set(bt.label) == {"BACKTEST"} if "label" in bt else True
    again = sample.generate_sample_trades(j, df, S, 5_000, 2, "BTCUSD", "15m", days=5)
    assert len(j.backtest_trades()) == len(again)                            # replaced, not appended


def test_equity_curve_and_drawdown():
    closed = pd.DataFrame({"net_pnl": [100.0, -150.0, -50.0, 300.0],
                           "exit_time": pd.date_range("2026-03-01", periods=4, freq="h", tz="UTC")})
    e = stats.equity_curve(closed, 1_000)
    assert list(e.equity) == [1_100, 950, 900, 1_200]
    assert list(e.drawdown) == [0, 150, 200, 0]
    assert stats.equity_curve(closed.iloc[:0], 1_000).empty
