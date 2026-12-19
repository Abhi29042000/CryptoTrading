import pandas as pd
import pytest

from analysis.options import analyze_chain, max_pain


def chain(strikes, ce, pe, ce_chg=None, pe_chg=None):
    n = len(strikes)
    return pd.DataFrame({"strike": strikes, "ce_oi": ce, "pe_oi": pe, "ce_chg_oi": ce_chg or [0] * n,
                         "pe_chg_oi": pe_chg or [0] * n, "ce_ltp": 1.0, "pe_ltp": 1.0})


def test_max_pain_hand_calculated_symmetric():
    # K=100: pe payout (10*200 + 20*100)=4000 ; K=110: ce 1000 + pe 1000 = 2000 ; K=120: ce 4000
    assert max_pain(chain([100, 110, 120], [100, 200, 300], [300, 200, 100])) == 110.0


def test_max_pain_moves_toward_heavy_call_oi_at_lowest_strike():
    # Huge call OI at 120 and almost no puts: writers lose least if expiry is at/below 100.
    # K=100: 300 ; K=110: 1100 ; K=120: 3000
    assert max_pain(chain([100, 110, 120], [100, 100, 1000], [10, 10, 10])) == 100.0


def test_max_pain_single_strike_and_unsorted_input():
    assert max_pain(chain([100], [5], [5])) == 100.0
    c = chain([120, 100, 110], [300, 100, 200], [100, 300, 200])        # same data as the first test, shuffled
    assert max_pain(c) == 110.0


def test_analyze_chain_neutral_hand_check():
    oa = analyze_chain(chain([100, 110, 120], [100, 200, 300], [400, 200, 100]), spot=110)
    assert oa["pcr"] == pytest.approx(700 / 600)
    assert oa["max_pain"] == 110.0
    assert oa["resistance_wall"] == 120.0 and oa["support_wall"] == 100.0
    assert oa["bias_score"] == 0.0


def test_analyze_chain_bullish_put_writing():
    c = chain([100, 110, 120], [100, 100, 100], [500, 300, 100], pe_chg=[100, 50, 0])
    oa = analyze_chain(c, spot=115)
    # PCR 3.0 (+1), fresh put additions (+1), spot above max pain 110 (+0.5)
    assert oa["bias_score"] == 2.5
    assert oa["max_pe_addition"] == 100.0


def test_analyze_chain_bearish_call_writing():
    c = chain([100, 110, 120], [500, 300, 100], [100, 100, 100], ce_chg=[100, 50, 0])
    oa = analyze_chain(c, spot=105)
    assert oa["bias_score"] < 0 and any("Fresh call OI" in n for n in oa["notes"])


def test_zero_oi_change_means_no_fresh_flow_signal():
    """Regression guard for the OI-baseline work: a chain without a baseline (all change = 0) adds no flow bias."""
    oa = analyze_chain(chain([100, 110, 120], [100, 100, 100], [100, 100, 100]), spot=110)
    assert oa["pcr_change"] == 0.0
    assert not any("Fresh" in n for n in oa["notes"])
