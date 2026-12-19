"""Builds the morning report (Markdown) from already-computed analysis results. Pure formatting + analysis glue."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from analysis.flows import flow_bias, participant_bias
from analysis.levels import floor_pivots, support_resistance
from analysis.options import analyze_chain


@dataclass
class SymbolInputs:
    symbol: str
    daily: pd.DataFrame | None = None          # completed daily candles
    m15: pd.DataFrame | None = None            # 15-minute candles
    chain: pd.DataFrame | None = None          # chain with change-in-OI vs previous snapshot
    spot: float | None = None
    expiry: date | None = None
    lot_size: int | None = None
    oi_change_basis: str = ""                  # e.g. "vs snapshot 2026-12-18"
    notes: list[str] = field(default_factory=list)


def completed_daily(daily: pd.DataFrame, today: date) -> pd.DataFrame:
    """Drop today's (partial) bar if the job was run after the open."""
    return daily[daily.index.date < today] if len(daily) else daily


def symbol_section(si: SymbolInputs, today: date) -> tuple[str, dict]:
    """Returns (markdown, results) where results carries the numbers for tests / Telegram."""
    out: dict = {}
    L = [f"## {si.symbol}"]
    d = completed_daily(si.daily, today) if si.daily is not None else None
    if d is not None and len(d):
        last = d.iloc[-1]
        fp = floor_pivots(last.high, last.low, last.close)
        out["pivots"] = fp
        L.append(f"**Previous close** {last.close:,.1f} (H {last.high:,.1f} / L {last.low:,.1f}, {d.index[-1]:%Y-%m-%d})")
        L.append("**Floor pivots:** " + " · ".join(f"{k} {v:,.0f}" for k, v in fp.items()))
    else:
        L.append("_No daily candles available - floor pivots skipped._")

    if si.m15 is not None and len(si.m15) > 30:
        lv = support_resistance(si.m15)
        out["levels"] = lv
        if len(lv):
            L.append("\n**S/R levels (15m swing clusters):**\n")
            L.append("| Level | Kind | Touches | Strength |\n|---|---|---|---|")
            for r in lv.sort_values("level", ascending=False).itertuples():
                L.append(f"| {r.level:,.1f} | {r.kind} | {r.touches} | {r.strength} |")
        else:
            L.append("_No S/R clusters found on 15m data._")
    else:
        L.append("_Not enough 15m candles for S/R._")

    if si.chain is not None and len(si.chain) and si.spot:
        oa = analyze_chain(si.chain, si.spot)
        out["options"] = oa
        L.append(f"\n**Options** (expiry {si.expiry}, lot {si.lot_size}, spot {si.spot:,.1f}; OI change {si.oi_change_basis or 'n/a'})")
        L.append(f"- Bias score **{oa['bias_score']:+.1f}** (-3 bearish … +3 bullish) · PCR {oa['pcr']:.2f} · max pain {oa['max_pain']:,.0f}")
        L.append(f"- Call walls {oa['top_resistances']} · put walls {oa['top_supports']}")
        L.append(f"- Largest CE addition {oa['max_ce_addition']:.0f} · PE addition {oa['max_pe_addition']:.0f}")
        L += [f"- {n}" for n in oa["notes"]]
    else:
        L.append("_Option chain unavailable._")
    L += [f"> {n}" for n in si.notes]
    return "\n".join(L), out


def build_report(today: date, symbols: list[SymbolInputs], fii: pd.DataFrame | None, participants: pd.DataFrame | None,
                 step_summary: list[tuple[str, str, str]], dry_run: bool = False) -> tuple[str, dict]:
    head = [f"# TradeDesk morning report - {today:%A %d %b %Y}" + ("  (DRY RUN)" if dry_run else "")]
    failed = [s for s in step_summary if s[1] != "ok"]
    if failed:
        head.append("\n**⚠ Some steps did not complete - data below may be stale:**")
        head += [f"- {n}: {st} {detail}".rstrip() for n, st, detail in failed]
    results: dict = {}
    body = []
    for si in symbols:
        md, res = symbol_section(si, today)
        body.append(md)
        results[si.symbol] = res

    flow = ["## Flows"]
    if fii is not None and len(fii):
        fb = flow_bias(fii)
        results["flow"] = fb
        flow.append(f"**FII/DII cash flow bias {fb['bias_score']:+.1f}** (-2 … +2) · FII {fb['fii_sum']:,.0f} cr / DII {fb['dii_sum']:,.0f} cr (last 5 sessions)")
        flow += [f"- {n}" for n in fb["notes"]]
    else:
        flow.append("_No FII/DII cash data._")
    if participants is not None and len(participants):
        pb = participant_bias(participants)
        results["participants"] = pb
        flow.append(f"**FII derivatives positioning {pb['bias_score']:+.1f}** (-1 … +1)")
        flow += [f"- {n}" for n in pb["notes"]]
    else:
        flow.append("_No participant-wise OI data._")

    tail = ["## Job steps", "| Step | Status | Detail |", "|---|---|---|"] + [f"| {n} | {st} | {d} |" for n, st, d in step_summary]
    return "\n\n".join(["\n".join(head), *body, "\n".join(flow), "\n".join(tail)]) + "\n", results
