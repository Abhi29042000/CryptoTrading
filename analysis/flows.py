"""FII / DII flow bias from daily net cash-market flows (Rs crore)."""
import pandas as pd


def flow_bias(df: pd.DataFrame, window=5) -> dict:
    """df: columns date, fii_net, dii_net. Score -2..+2; FII flows weigh more than DII."""
    df = df.sort_values("date").tail(window)
    fii, dii = df.fii_net.sum(), df.dii_net.sum()
    last = df.iloc[-1]
    score, notes = 0.0, []
    if fii > 2000: score += 1; notes.append(f"FII net buyers {fii:,.0f} cr over {len(df)}d")
    elif fii < -2000: score -= 1; notes.append(f"FII net sellers {fii:,.0f} cr over {len(df)}d")
    else: notes.append(f"FII flat ({fii:,.0f} cr)")
    if dii > 2000: score += 0.5; notes.append(f"DII supporting {dii:,.0f} cr")
    elif dii < -2000: score -= 0.5; notes.append(f"DII selling {dii:,.0f} cr")
    if last.fii_net > 0 and last.dii_net > 0: score += 0.5; notes.append("Both buying today")
    if last.fii_net < 0 and last.dii_net < 0: score -= 0.5; notes.append("Both selling today")
    return dict(fii_sum=float(fii), dii_sum=float(dii), bias_score=max(-2.0, min(2.0, score)), notes=notes)
