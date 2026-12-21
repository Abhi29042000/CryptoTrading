"""VWAP strategies on hand-built 5-minute candles. Every scenario is LONG; mirror() produces the SHORT twin."""
import pandas as pd
import pytest

import config
from analysis.patterns import detect_patterns
from strategy import vwap_rules as R
from strategy.engine import STRATEGIES, build_context, generate_signal
from tests import vwap_helpers as H

BOTH = pytest.mark.parametrize("flip", [False, True], ids=["long", "short"])


def side(flip):
    return "SHORT" if flip else "LONG"


def maybe(day, flip):
    return H.mirror(day) if flip else day


def check_plan(pos, flip):
    if flip:
        assert pos.side == "SHORT" and pos.tp2 < pos.tp1 < pos.entry < pos.sl and pos.score < 0
    else:
        assert pos.side == "LONG" and pos.sl < pos.entry < pos.tp1 < pos.tp2 and pos.score > 0
    assert pos.rr >= 1.0 and pos.qty > 0 and pos.reasons


def test_all_four_registered():
    for name in R.VWAP_STRATEGIES:
        assert name in STRATEGIES and STRATEGIES[name]
    assert set(R.VWAP_STRATEGIES) == {"vwap_pullback", "vwap_reclaim", "vwap_reversion", "orb_vwap"}


# ------------------------------------------------------------------ orb_vwap
@BOTH
def test_orb_breakout_signals_on_the_breakout_bar_only(flip):
    sig = H.signals(maybe(H.orb_breakout(), flip), "orb_vwap")
    assert list(sig) == [6]
    check_plan(sig[6], flip)
    assert sig[6].strategy == "orb_vwap" and "opening range" in sig[6].reasons[0]


@BOTH
def test_orb_needs_volume_above_1_2x_the_20_bar_average(flip):
    # threshold: v > 1.2 * (19*1000 + v)/20  ->  v > ~1213
    assert H.signals(maybe(H.orb_breakout(vol=1200), flip), "orb_vwap") == {}
    assert list(H.signals(maybe(H.orb_breakout(vol=1250), flip), "orb_vwap")) == [6]


def test_orb_ignores_moves_inside_the_opening_range():
    day = H.orb_breakout()[:6] + [H.B(100.2, 100.35, v=3000)]       # high volume but still inside the range
    assert H.signals(day, "orb_vwap") == {}


def test_orb_does_not_fire_inside_the_range_window_itself():
    """A thrust during 09:15-09:30 defines the range; it is never a breakout signal."""
    day = [H.B(100.0, 100.2), H.B(100.2, 101.5, v=5000), H.B(101.5, 101.6)]
    assert H.signals(day, "orb_vwap") == {}


# ------------------------------------------------------------------ vwap_pullback
@BOTH
def test_pullback_to_vwap_in_a_trend(flip):
    day, trig = H.rising_then_dip(24, 0.3, 0.5)
    sig = H.signals(maybe(day, flip), "vwap_pullback")
    assert trig in sig
    check_plan(sig[trig], flip)
    assert "VWAP" in sig[trig].reasons[0]


def test_pullback_needs_a_rejection_candle():
    day, trig = H.rising_then_dip(24, 0.3, 0.5)
    o, h, l, c, v = day[trig]
    day[trig] = (c, h, l, o, v)                                      # same bar but red (close < open)
    assert trig not in H.signals(day, "vwap_pullback")


def test_pullback_never_fires_while_the_chop_filter_is_tripped():
    df, ctx, _ = H.build(H.wave(60, 1.0, 20))
    longs, shorts = R.triggers(ctx, "vwap_pullback")
    assert not (longs.iloc[75:] & (R.cross_counts(ctx).iloc[75:] > config.VWAP_MAX_CROSSES)).any()


# ------------------------------------------------------------------ vwap_reclaim
@BOTH
def test_reclaim_after_several_closes_on_the_wrong_side(flip):
    day, trig = H.falling_then_reclaim()
    sig = H.signals(maybe(day, flip), "vwap_reclaim")
    assert list(sig) == [trig]
    check_plan(sig[trig], flip)
    assert "VWAP" in sig[trig].reasons[0]


def test_reclaim_needs_volume_at_least_the_average():
    day, trig = H.falling_then_reclaim(vol_reclaim=500)
    assert H.signals(day, "vwap_reclaim") == {}


def test_reclaim_needs_three_closes_on_the_other_side():
    day, trig = H.falling_then_reclaim(fall_bars=2)
    assert H.signals(day, "vwap_reclaim") == {}


# ------------------------------------------------------------------ vwap_reversion
@BOTH
def test_reversion_from_the_two_sigma_band_targets_vwap(flip):
    day, trig = H.reversion_flush()
    df, ctx, pats = H.build(maybe(day, flip))
    sig = H.signals(maybe(day, flip), "vwap_reversion")
    assert trig in sig
    pos = sig[trig]
    check_plan(pos, flip)
    assert pos.tp1 == pytest.approx(ctx.vwap.iloc[75 + trig])
    row = ctx.iloc[75 + trig]
    if flip:
        assert row.high >= row.vwap_u2 and row.close < row.vwap_u2
    else:
        assert row.low <= row.vwap_l2 and row.close > row.vwap_l2


def test_reversion_is_not_taken_on_a_trending_session():
    day, _ = H.rising_then_dip(24, 0.3, 0.5)
    assert H.signals(day, "vwap_reversion") == {}


# ------------------------------------------------------------------ session rules
def test_trading_window_boundaries():
    idx = pd.DatetimeIndex(pd.to_datetime(["2026-03-03 09:15", "2026-03-03 09:19", "2026-03-03 09:20",
                                           "2026-03-03 14:55", "2026-03-03 14:59", "2026-03-03 15:00", "2026-03-03 15:15"]))
    assert R.in_trading_window(idx).tolist() == [False, False, True, True, True, False, False]


def test_no_signal_in_the_first_five_minutes():
    day, trig = H.falling_then_reclaim()                             # trigger is bar 6 of the session
    assert list(H.signals(day, "vwap_reclaim", start2="08:50")) == [trig]     # trigger bar opens 09:20 -> allowed
    assert H.signals(day, "vwap_reclaim", start2="08:45") == {}               # trigger bar opens 09:15 -> blocked


def test_no_signal_at_or_after_3pm():
    day, trig = H.falling_then_reclaim()
    assert list(H.signals(day, "vwap_reclaim", start2="14:25")) == [trig]     # opens 14:55 -> allowed
    assert H.signals(day, "vwap_reclaim", start2="14:30") == {}               # opens 15:00 -> blocked


@BOTH
def test_max_two_signals_per_day_per_side(flip):
    day = maybe(H.orb_three_breakouts(), flip)
    df, ctx, _ = H.build(day)
    sess = R.session_keys(ctx.index)
    raw = R._raw(ctx, "orb_vwap", sess)[1 if flip else 0]
    allowed = R.triggers(ctx, "orb_vwap")[1 if flip else 0]
    other = R.triggers(ctx, "orb_vwap")[0 if flip else 1]
    assert [k - 75 for k in range(len(raw)) if raw.iloc[k]] == [3, 5, 7, 9]        # four raw breakouts ...
    assert [k - 75 for k in range(len(allowed)) if allowed.iloc[k]] == [3, 5]      # ... only the first two pass
    assert not other.any()
    assert list(H.signals(day, "orb_vwap")) == [3, 5]


def test_cap_counts_each_session_separately():
    day1 = H.orb_three_breakouts()
    # session 1 = three-breakout day, session 2 = a fresh single breakout on the next date: must still be allowed
    quiet = H.frame(H.quiet_day(), [])
    s1 = pd.DataFrame(day1, columns=quiet.columns, index=pd.date_range("2026-03-03 09:15", periods=len(day1), freq="5min"))
    s2_bars = H.orb_breakout()
    s2 = pd.DataFrame(s2_bars, columns=quiet.columns, index=pd.date_range("2026-03-04 09:15", periods=len(s2_bars), freq="5min"))
    df = pd.concat([quiet, s1, s2])
    ctx = build_context(df)
    longs, _ = R.triggers(ctx, "orb_vwap")
    n = len(quiet) + len(s1)
    assert longs.iloc[len(quiet):n].sum() == 2 and longs.iloc[n:].sum() == 1


# ------------------------------------------------------------------ chop filter
def test_chop_filter_blocks_after_more_than_four_vwap_crosses():
    allowed, _ = H.orb_with_chop(2)
    blocked, _ = H.orb_with_chop(3)
    for day, expect_signal in ((allowed, True), (blocked, False)):
        df, ctx, _ = H.build(day)
        crosses = int(R.cross_counts(ctx).iloc[-1])
        sig = H.signals(day, "orb_vwap")
        assert (len(day) - 1 in sig) is expect_signal
        assert (crosses <= config.VWAP_MAX_CROSSES) is expect_signal
    df, ctx, _ = H.build(allowed)
    assert int(R.cross_counts(ctx).iloc[-1]) == 4                    # exactly four crosses is still allowed
    df, ctx, _ = H.build(blocked)
    assert int(R.cross_counts(ctx).iloc[-1]) > 4


def test_chop_filter_applies_to_the_short_side_too():
    blocked, _ = H.orb_with_chop(3)
    assert H.signals(H.mirror(blocked), "orb_vwap") == {}


def test_vwap_cross_count_resets_each_session():
    day, _ = H.orb_with_chop(3)
    df, ctx, _ = H.build(day)
    cc = R.cross_counts(ctx)
    assert cc.iloc[74] > 4                       # the quiet previous session flips across VWAP all day ...
    assert cc.iloc[75] == 0 and cc.iloc[-1] > 4  # ... and the new session starts from zero


# ------------------------------------------------------------------ eligibility
@pytest.mark.parametrize("strategy", R.VWAP_STRATEGIES)
def test_disabled_on_daily_timeframe(strategy):
    bars = H.quiet_day() + H.orb_breakout()
    idx = pd.date_range("2026-01-01", periods=len(bars), freq="1D")
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close", "volume"], index=idx)
    ctx, pats = build_context(df), detect_patterns(df)
    assert "intraday only" in R.status(df)
    assert all(generate_signal(ctx, pats, H.NO_LEVELS, i=i, strategy=strategy) is None for i in range(55, len(df)))


@pytest.mark.parametrize("strategy", R.VWAP_STRATEGIES)
def test_no_volume_means_no_signal_and_a_clear_reason(strategy):
    day = [(o, h, l, c, 0) for o, h, l, c, v in H.orb_breakout()]
    quiet = [(o, h, l, c, 0) for o, h, l, c, v in H.quiet_day()]
    df, ctx, pats = H.build(day, day1=quiet)
    assert "Volume is zero" in R.status(df) and "futures" in R.status(df)
    assert H.signals(day, strategy, day1=quiet) == {}


def test_orb_refuses_bars_longer_than_the_opening_range():
    bars = H.quiet_day() + H.orb_breakout()
    idx = pd.date_range("2026-03-02 09:15", periods=len(bars), freq="30min")
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close", "volume"], index=idx)
    assert "15 minutes or less" in R.status(df, "orb_vwap")
    assert R.status(df, "vwap_reclaim") is None


def test_triggers_are_causal():
    """Appending later bars must not change earlier decisions (no look-ahead)."""
    day, _ = H.reversion_flush()
    full = R.triggers(H.build(day)[1], "vwap_reversion")
    cut = R.triggers(H.build(day[:-4])[1], "vwap_reversion")
    n = 75 + len(day) - 4
    for a, b in zip(full, cut):
        assert a.iloc[:n].tolist() == b.tolist()
