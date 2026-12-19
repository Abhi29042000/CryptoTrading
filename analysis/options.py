"""Option-chain analytics: PCR, max pain, OI walls, OI build-up, and a directional bias."""
import numpy as np
import pandas as pd


def max_pain(chain: pd.DataFrame) -> float:
    """Strike at which total option-writer payout is minimal."""
    strikes = chain.strike.values
    pain = []
    for k in strikes:
        ce_loss = ((k - strikes).clip(min=0) * chain.ce_oi.values).sum()   # CE holders gain when spot>strike
        pe_loss = ((strikes - k).clip(min=0) * chain.pe_oi.values).sum()
        pain.append(ce_loss + pe_loss)
    return float(strikes[int(np.argmin(pain))])


def analyze_chain(chain: pd.DataFrame, spot: float) -> dict:
    tot_ce, tot_pe = chain.ce_oi.sum(), chain.pe_oi.sum()
    pcr = tot_pe / tot_ce if tot_ce else np.nan
    # net fresh positioning: +ve = more put OI added than call OI (bullish), -ve = more call OI added (bearish)
    pe_add, ce_add = chain.pe_chg_oi.sum(), chain.ce_chg_oi.sum()
    pcr_chg = (pe_add - ce_add) / (abs(pe_add) + abs(ce_add) + 1)      # -1 .. +1

    # OI "walls": heavy call OI above spot = resistance, heavy put OI below spot = support
    above = chain[chain.strike >= spot]
    below = chain[chain.strike <= spot]
    res = float(above.loc[above.ce_oi.idxmax(), "strike"]) if len(above) else None
    sup = float(below.loc[below.pe_oi.idxmax(), "strike"]) if len(below) else None
    res2 = [float(x) for x in above.sort_values("ce_oi", ascending=False).strike.iloc[:3]]
    sup2 = [float(x) for x in below.sort_values("pe_oi", ascending=False).strike.iloc[:3]]

    # Fresh writing: biggest OI additions
    ce_write = chain.loc[chain.ce_chg_oi.idxmax(), "strike"]
    pe_write = chain.loc[chain.pe_chg_oi.idxmax(), "strike"]

    mp = max_pain(chain)

    # --- bias score (-3..+3) ---
    score, notes = 0, []
    if pcr > 1.2:
        score += 1; notes.append(f"PCR {pcr:.2f} > 1.2 (put-heavy, supportive)")
    elif pcr < 0.8:
        score -= 1; notes.append(f"PCR {pcr:.2f} < 0.8 (call-heavy, bearish)")
    else:
        notes.append(f"PCR {pcr:.2f} neutral")
    if pd.notna(pcr_chg):
        if pcr_chg > 0.2:
            score += 1; notes.append("Fresh put OI additions outpacing call additions")
        elif pcr_chg < -0.2:
            score -= 1; notes.append("Fresh call OI additions outpacing put additions")
    if spot > mp * 1.003:
        score += 0.5; notes.append(f"Spot above max pain {mp:.0f}")
    elif spot < mp * 0.997:
        score -= 0.5; notes.append(f"Spot below max pain {mp:.0f}")
    # proximity to walls
    if res and (res - spot) / spot < 0.004:
        score -= 1; notes.append(f"Spot hugging call wall {res:.0f}")
    if sup and (spot - sup) / spot < 0.004:
        score += 1; notes.append(f"Spot hugging put wall {sup:.0f}")

    return dict(pcr=float(pcr), pcr_change=float(pcr_chg) if pd.notna(pcr_chg) else None,
                max_pain=mp, resistance_wall=res, support_wall=sup, top_resistances=res2, top_supports=sup2,
                max_ce_addition=float(ce_write), max_pe_addition=float(pe_write),
                bias_score=float(np.clip(score, -3, 3)), notes=notes)


def buildup(chain: pd.DataFrame) -> pd.DataFrame:
    """Classify each strike's activity (needs price change; here uses OI-change sign only as a light proxy)."""
    c = chain.copy()
    c["ce_action"] = np.where(c.ce_chg_oi > 0, "writing/long build", np.where(c.ce_chg_oi < 0, "unwinding", "-"))
    c["pe_action"] = np.where(c.pe_chg_oi > 0, "writing/long build", np.where(c.pe_chg_oi < 0, "unwinding", "-"))
    return c
