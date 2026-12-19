"""Pre-market job: run ~08:45 IST on trading days, after you have logged in to Kite (~08:30).

    python -m jobs.morning [--dry-run] [--force] [--symbols NIFTY BANKNIFTY]

Steps (each logged, each failure-tolerant - one failing step never stops the rest):
  a) validate the Kite access token (expired -> print login URL, exit 2; NO automated login / TOTP)
  b) refresh the instruments cache
  c) download + cache daily and 15-minute candles (last ~12 sessions)
  d) FII/DII cash flows + participant-wise derivatives OI -> append to CSV histories (no duplicates)
  e) save the OI baseline snapshot (previous-close OI) used for change-in-OI
  f) recompute S/R, floor pivots, option bias, flow bias -> reports/YYYY-MM-DD.md (+ Telegram if configured)

--dry-run: still fetches (read-only) but writes NOTHING (no cache, snapshots, CSVs, report) and sends no Telegram.
Exit codes: 0 ok / non-trading day, 1 one or more steps failed, 2 Kite token expired.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from logging.handlers import RotatingFileHandler
from typing import Any, Callable

import pandas as pd

import config
from data import cache, instruments, nse, oi_snapshots
from data import kite_option_chain as koc
from data.kite_client import KiteData
from data.trading_calendar import is_trading_day, now_ist, previous_trading_day, warn_if_holidays_stale
from jobs import notify
from jobs.report import SymbolInputs, build_report

log = logging.getLogger("tradedesk.morning")

SESSIONS_15M = 12
DAILY_DAYS = 60
EXIT_OK, EXIT_STEP_FAILED, EXIT_TOKEN = 0, 1, 2


class TokenExpired(Exception):
    pass


@dataclass
class StepResult:
    name: str
    status: str                  # ok | failed | skipped
    detail: str = ""
    seconds: float = 0.0


@dataclass
class Context:
    today: date
    now: datetime
    dry_run: bool
    force: bool
    kd: Any                      # KiteData (or compatible)
    symbols: list[str]
    kite_ok: bool = True
    candles: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    chains: dict[str, koc.ChainResult] = field(default_factory=dict)
    chain_basis: dict[str, str] = field(default_factory=dict)
    fii: pd.DataFrame | None = None
    participants: pd.DataFrame | None = None
    report_path: Any = None
    report_text: str = ""
    summary: list[tuple[str, str, str]] = field(default_factory=list)


# ------------------------------------------------------------------ steps
def step_token(ctx: Context) -> str:
    try:
        valid = ctx.kd.validate_token()
    except Exception:
        ctx.kite_ok = False           # Kite unreachable: skip Kite steps instead of burning retries on each
        raise
    if not valid:
        raise TokenExpired
    return "token valid"


def step_instruments(ctx: Context) -> str:
    n = {}
    for ex in ("NSE", "NFO"):
        n[ex] = len(instruments.refresh_instruments(ctx.kd.kite, ex, write=not ctx.dry_run))
    return ", ".join(f"{k}:{v}" for k, v in n.items())


def _trim_sessions(df: pd.DataFrame, sessions: int) -> pd.DataFrame:
    days = sorted(set(df.index.date))[-sessions:]
    return df[[d in days for d in df.index.date]]


def step_candles(ctx: Context) -> str:
    done, errors = 0, []
    for sym in ctx.symbols:
        name = config.INDEX_CANDLE_NAMES[sym]
        for interval, days in (("day", DAILY_DAYS), ("15minute", 20)):
            try:
                df = ctx.kd.candles("NSE", name, interval, days=days)
                if interval == "15minute":
                    df = _trim_sessions(df, SESSIONS_15M)
                if df.empty:
                    raise ValueError("no candles returned")
                ctx.candles[(sym, interval)] = df
                if not ctx.dry_run:
                    cache.save_dataset(cache.candles_name(sym, interval), df, source="kite.historical_data",
                                       symbol=sym, interval=interval)
                done += 1
            except Exception as exc:  # noqa: BLE001 - per-dataset tolerance
                log.exception("candles %s %s failed", sym, interval)
                errors.append(f"{sym}/{interval}: {type(exc).__name__}")
    if errors:
        raise RuntimeError(f"{done} datasets ok; failed: {'; '.join(errors)}")
    return f"{done} datasets"


def step_flows(ctx: Context) -> str:
    msgs, errors = [], []
    prev = previous_trading_day(ctx.today)
    try:
        new = nse.fii_dii()
        ctx.fii = new
        got = pd.Timestamp(new["date"].iloc[0]).date()
        if got != prev:
            log.warning("FII/DII cash data is for %s, expected %s (NSE publishes provisional figures in the evening)", got, prev)
        if not ctx.dry_run:
            hist = nse.append_history(new, config.FII_DII_CSV, ["date"])
            cache.touch_csv_meta(config.FII_DII_CSV, "nse fiidiiTradeReact", len(hist))
            ctx.fii = hist
        msgs.append(f"cash {got}")
    except Exception as exc:  # noqa: BLE001
        log.exception("FII/DII cash fetch failed")
        errors.append(f"cash: {type(exc).__name__}")
    try:
        new = nse.fetch_participant_oi(prev)
        ctx.participants = new
        if not ctx.dry_run:
            hist = nse.append_history(new, config.FII_DII_DERIV_CSV, ["date", "client"])
            cache.touch_csv_meta(config.FII_DII_DERIV_CSV, "nse archive fao_participant_oi", len(hist))
            ctx.participants = hist
        msgs.append(f"participant OI {prev}")
    except Exception as exc:  # noqa: BLE001
        log.exception("participant OI fetch failed")
        errors.append(f"participant OI: {type(exc).__name__}")
    if errors:
        raise RuntimeError(f"{'; '.join(msgs) or 'nothing fetched'}; failed: {'; '.join(errors)}")
    return "; ".join(msgs)


def step_baseline(ctx: Context) -> str:
    """Fetch the chain once; diff against the previous snapshot (= yesterday's session change, for the report);
    then store today's pre-market OI (= previous close) as the baseline for intraday change-in-OI."""
    saved, kept, errors = 0, 0, []
    before_open = ctx.now.time() < config.MARKET_OPEN
    for sym in ctx.symbols:
        try:
            raw = koc.fetch_raw_chain(ctx.kd.kite, sym, today=ctx.today, write_cache=not ctx.dry_run)
            prior, prior_date = oi_snapshots.load_baseline(sym, raw.expiry, ctx.today, "prior")
            raw.chain = oi_snapshots.compute_oi_change(raw.chain, prior)[koc.CHAIN_COLUMNS]
            raw.baseline_date = prior_date
            ctx.chains[sym] = raw
            ctx.chain_basis[sym] = f"vs snapshot {prior_date}" if prior_date else "no earlier snapshot (change = 0)"
            if ctx.dry_run:
                continue
            if not before_open and not ctx.force:
                log.warning("%s: it is past 09:15 IST, current OI is no longer the previous close - baseline NOT saved "
                            "(use --force to override)", sym)
                continue
            if oi_snapshots.save_snapshot(raw.chain, sym, raw.expiry, ctx.today):
                saved += 1
            else:
                kept += 1
        except Exception as exc:  # noqa: BLE001
            log.exception("baseline %s failed", sym)
            errors.append(f"{sym}: {type(exc).__name__}")
    if errors:
        raise RuntimeError(f"saved {saved}; failed: {'; '.join(errors)}")
    return f"{saved} saved, {kept} already present" + (" (dry-run: not written)" if ctx.dry_run else "")


def _cached(sym: str, interval: str, ctx: Context) -> pd.DataFrame | None:
    if (sym, interval) in ctx.candles:
        return ctx.candles[(sym, interval)]
    hit = cache.load_dataset(cache.candles_name(sym, interval))
    if hit is not None:
        log.warning("Using CACHED %s %s candles (fetched %s)", sym, interval, hit[1].get("fetched_at"))
    return hit[0] if hit else None


def step_report(ctx: Context) -> str:
    ctx_fii = ctx.fii
    if ctx_fii is None and config.FII_DII_CSV.exists():
        ctx_fii = pd.read_csv(config.FII_DII_CSV, parse_dates=["date"])
    parts = ctx.participants
    if parts is None and config.FII_DII_DERIV_CSV.exists():
        parts = pd.read_csv(config.FII_DII_DERIV_CSV, parse_dates=["date"])
    inputs = []
    for sym in ctx.symbols:
        ch = ctx.chains.get(sym)
        inputs.append(SymbolInputs(sym, _cached(sym, "day", ctx), _cached(sym, "15minute", ctx),
                                   ch.chain if ch else None, ch.spot if ch else None, ch.expiry if ch else None,
                                   ch.lot_size if ch else None, ctx.chain_basis.get(sym, "")))
    text, _ = build_report(ctx.today, inputs, ctx_fii, parts, ctx.summary, ctx.dry_run)
    ctx.report_text = text
    if ctx.dry_run:
        log.info("DRY RUN - report not written. Preview:\n%s", text)
        return "dry-run: not written"
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ctx.report_path = config.REPORT_DIR / f"{ctx.today:%Y-%m-%d}.md"
    ctx.report_path.write_text(text, encoding="utf-8")
    return f"wrote {ctx.report_path}"


def step_notify(ctx: Context) -> str:
    if not notify.telegram_configured():
        return "skipped (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set)"
    if ctx.dry_run:
        return "dry-run: not sent"
    n = notify.send_telegram(ctx.report_text)
    return f"{n} message(s) sent"


# ------------------------------------------------------------------ runner
KITE_STEPS = {"instruments", "candles", "baseline"}
PER_ITEM_STEPS = {"candles", "flows", "baseline"}
STEPS: list[tuple[str, Callable[[Context], str]]] = [
    ("token", step_token), ("instruments", step_instruments), ("candles", step_candles),
    ("flows", step_flows), ("baseline", step_baseline), ("report", step_report), ("notify", step_notify),
]


def run(dry_run: bool = False, force: bool = False, symbols: list[str] | None = None, kd: Any = None,
        now: datetime | None = None) -> tuple[int, list[StepResult]]:
    now = now or now_ist()
    today = now.date()
    warn_if_holidays_stale(today)
    if not is_trading_day(today) and not force:
        log.info("%s is not an NSE trading day (weekend/holiday) - nothing to do", today)
        return EXIT_OK, []
    kd = kd or KiteData()
    kd.write_cache = not dry_run
    ctx = Context(today, now, dry_run, force, kd, [s.upper() for s in (symbols or list(config.INDEX_SPOT_SYMBOLS))])
    log.info("Morning job %s%s", today, " [DRY RUN]" if dry_run else "")
    results: list[StepResult] = []
    for name, fn in STEPS:
        if name in KITE_STEPS and not ctx.kite_ok:
            results.append(StepResult(name, "skipped", "Kite unreachable"))
            log.warning("[%s] skipped - Kite unreachable", name)
            continue
        if name == "report":                                   # report includes the outcome of earlier steps
            ctx.summary = [(r.name, r.status, r.detail) for r in results]
        t0 = time.monotonic()
        try:
            detail = fn(ctx)
            res = StepResult(name, "ok", detail)
            log.info("[%s] ok - %s", name, detail)
        except TokenExpired:
            log.error("Kite access token is expired or missing. Log in once, then re-run:\n    %s\n"
                      "Complete the login in your browser, copy request_token from the redirect URL and run "
                      "KiteData().set_session(request_token) (see README). This job never automates login or TOTP.",
                      ctx.kd.login_url())
            results.append(StepResult(name, "failed", "token expired", time.monotonic() - t0))
            return EXIT_TOKEN, results
        except Exception as exc:  # noqa: BLE001 - failure tolerance is the point
            res = StepResult(name, "failed", f"{type(exc).__name__}: {exc}")
            if name in PER_ITEM_STEPS:          # these already logged a traceback for each failing item
                log.error("[%s] failed - %s", name, res.detail)
            else:
                log.exception("[%s] failed", name)
        res.seconds = time.monotonic() - t0
        results.append(res)
    bad = [r for r in results if r.status == "failed"]
    log.info("Done: %s", "; ".join(f"{r.name}={r.status}" for r in results))
    return (EXIT_STEP_FAILED if bad else EXIT_OK), results


def setup_logging(verbose: bool = False, log_file: bool = True) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if log_file:
        d = config.BASE_DIR / "logs"
        d.mkdir(exist_ok=True)
        fh = RotatingFileHandler(d / "morning.log", maxBytes=1_000_000, backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TradeDesk pre-market job")
    ap.add_argument("--dry-run", action="store_true", help="fetch but write nothing and send nothing")
    ap.add_argument("--force", action="store_true", help="run on a non-trading day / after the open")
    ap.add_argument("--symbols", nargs="+", default=None, choices=list(config.INDEX_SPOT_SYMBOLS))
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    setup_logging(a.verbose)
    code, _ = run(a.dry_run, a.force, a.symbols)
    return code


if __name__ == "__main__":
    sys.exit(main())
