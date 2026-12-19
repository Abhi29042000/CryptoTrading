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


def participant_bias(df: pd.DataFrame) -> dict:
    """Heuristic -1..+1 read of FII index-futures positioning from participant-wise OI history
    (columns: date, client, idx_fut_long, idx_fut_short, idx_fut_net, idx_call_net, idx_put_net).
    +/-0.5 from the FII long share of index futures (>60% / <40%), +/-0.5 from the day-over-day net change
    (|change| > 5,000 contracts). Index options are reported in the notes only."""
    f = df[df.client.astype(str).str.upper() == "FII"].sort_values("date") if len(df) else df
    if f.empty:
        return dict(bias_score=0.0, notes=["No participant-wise OI data yet"])
    last = f.iloc[-1]
    gross = last.idx_fut_long + last.idx_fut_short
    share = last.idx_fut_long / gross if gross else 0.5
    score, notes = 0.0, [f"FII index futures: {last.idx_fut_long:,.0f} long / {last.idx_fut_short:,.0f} short "
                         f"({share:.0%} long, net {last.idx_fut_net:+,.0f})"]
    if share > 0.6: score += 0.5
    elif share < 0.4: score -= 0.5
    if len(f) >= 2:
        chg = last.idx_fut_net - f.iloc[-2].idx_fut_net
        if chg > 5_000: score += 0.5; notes.append(f"FII net index-futures long +{chg:,.0f} vs previous day")
        elif chg < -5_000: score -= 0.5; notes.append(f"FII net index-futures short {chg:,.0f} vs previous day")
    notes.append(f"FII index options net: calls {last.idx_call_net:+,.0f}, puts {last.idx_put_net:+,.0f}")
    return dict(bias_score=score, notes=notes)
