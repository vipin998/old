"""One-command HISTORICAL replay runner (DATA_MODE=HISTORICAL).

Runs the EXACT live pipeline on recorded ticks: same session loop, same
driver/builder/store, same optimizer sweep, same stability engine and same
execution-state writer. Only the tick source (recorded CSV) and the clock
(ReplayClock) are swapped; outputs land in ``exports/replay_<date>/`` which
the optionChain bridge never watches.

Usage (from the project root)::

    # ONE command: auto-builds the 10-day warm-up (recorded -> REST) and
    # replays the recorded session through the live pipeline
    python scripts/run_replay.py --date 2026-12-24 --start 09:15 --trigger 1min

    # Same, but use a specific warm-up CSV (skip auto-prepare)
    python scripts/run_replay.py --date 2026-12-24 --start 12:36 --trigger 1min `
        --warmup exports/warmup_replay_20261224.csv

    # Faster: 5-minute trigger (~4-5x fewer scans)
    python scripts/run_replay.py --date 2026-12-24 --start 09:15 --trigger 5min

    # Offline (no Dhan REST at all)
    python scripts/run_replay.py --date 2026-12-24 --start 12:36 --offline

    # Single preset only (~1-2s per scan)
    python scripts/run_replay.py --date 2026-12-24 --preset 32

    # Check what WOULD run without starting the replay
    python scripts/run_replay.py --date 2026-12-24 --start 09:15 --dry-run

Defaults: ticks from ``exports/live_feed_<date>/ticks_<date>.csv`` (the
file a live session records), speed 0 (instant), trigger 1min, all presets.
Without ``--warmup`` the warm-up is prepared automatically (reuse the
newest recorded ``live_feed_*/warmup_1m.csv``, otherwise fetch Dhan REST)
and saved to ``exports/warmup_replay_<date>.csv``.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, timedelta

import pandas as pd

# Deterministic: ignore any DATA_MODE/REPLAY_* env leftovers.
for _var in ("DATA_MODE", "REPLAY_DATE", "REPLAY_SPEED",
             "REPLAY_START_TIME", "REPLAY_END_TIME",
             "REPLAY_TICKS_FILE", "REPLAY_WARMUP_FILE",
             "LIVE_FEED_TRIGGER_TF", "LIVE_FEED_RECOMPUTE_ON"):
    os.environ.pop(_var, None)
# Diagnostic per-bar console spam (pure noise, hundreds of thousands of
# lines on a full day - would drown the console and slow the run).
os.environ["EXEC_PNL_PATH_DIVERGENCE_ALERT_PCT"] = "0"

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_args():
    p = argparse.ArgumentParser(
        description="Replay a recorded live session through the live pipeline."
    )
    p.add_argument("--date", required=True, help="Replay date YYYY-MM-DD")
    p.add_argument("--ticks", default="",
                   help="Ticks CSV (default exports/live_feed_<date>/"
                        "ticks_<date>.csv)")
    p.add_argument("--warmup", default="",
                   help="Warm-up CSV (blank = auto-prepare: reuse the newest "
                        "recorded live warm-up, else fetch Dhan REST; see "
                        "scripts/prepare_replay_warmup.py)")
    p.add_argument("--no-prepare", action="store_true",
                   help="Skip auto-prepare; warm-up runs through the "
                        "engine's own Dhan REST path (like a live session)")
    p.add_argument("--start", default="09:15",
                   help="Replay start HH:MM (default 09:15)")
    p.add_argument("--end", default="",
                   help="Replay end HH:MM (blank = session close)")
    p.add_argument("--speed", type=float, default=0.0,
                   help="Replay speed (0 = instant, 60 = 60x; default 0)")
    p.add_argument("--trigger", default="1min",
                   help="Trigger timeframe 1min/2min/5min/... (default 1min)")
    p.add_argument("--tf-min-bars", default="",
                   help="Override the minimum-bars-per-timeframe gate, e.g. "
                        "'1=15,2=7,5=5,15=1' (blank = live defaults). "
                        "Lower values rank timeframes on less session data - "
                        "noisier early stats, more morning winner churn.")
    p.add_argument("--early-mode", action="store_true",
                   help="Catch morning trends: time-based TF minimums "
                        "(1=15,2=7,3=5,5=3,10=1,15=1) + run every TF each "
                        "scan. Same as live EARLY_ENTRY_MODE=1. "
                        "--tf-min-bars overrides the floor.")
    p.add_argument("--no-tf-skip", action="store_true",
                   help="Run every timeframe each scan even when it is below "
                        "its minimum-bars gate (tf_skip_on_insufficient_data="
                        "False).")
    p.add_argument("--no-htf-confirm", action="store_true",
                   help="Disable the DEFAULT primary-HTF trend confirmation: "
                        "entries must normally agree with the primary "
                        "higher-timeframe trend (15min anchor). Same as live "
                        "HTF_CONFIRM=0 / LIVE_HTF_ALIGNMENT=0.")
    p.add_argument("--htf-confirm2", action="store_true",
                   help="Additionally require the secondary higher-timeframe "
                        "trend (1h anchor) to agree. Same as live "
                        "HTF_CONFIRM2=1.")
    p.add_argument("--preset", default="0",
                   help="Preset key 1-35 for a single-preset replay, or 0 for "
                        "ALL presets (default 0)")
    p.add_argument("--offline", action="store_true",
                   help="Stub Dhan REST (no network): warm-up MUST be found "
                        "from a recorded file (auto-prepare) or given via "
                        "--warmup; bar reconciliation is skipped")
    p.add_argument("--dry-run", action="store_true",
                   help="Prepare/validate everything, then exit without "
                        "running the replay")
    return p.parse_args()


def _configure_logging() -> None:
    """Centralized logging so a replay writes logs/application.log exactly
    like the interactive entry (main.py). Never let logging break a replay:
    an invalid/missing config falls back to the built-in defaults."""
    try:
        from trading_engine.monitoring.logging_config import (
            LoggingConfigError,
            configure_logging_from_file,
        )

        configure_logging_from_file(watch=False)
    except LoggingConfigError:
        try:
            configure_logging_from_file(watch=False, force=True,
                                        use_defaults=True)
        except Exception:
            pass
    except Exception:
        pass


def main() -> int:
    args = _parse_args()
    _configure_logging()
    try:
        return _run(args)
    finally:
        try:
            from trading_engine.monitoring.logging_config import shutdown_logging

            shutdown_logging()
        except Exception:
            pass


def _run(args) -> int:
    replay_date = date.fromisoformat(args.date)
    date_str = replay_date.strftime("%Y%m%d")

    ticks_path = args.ticks or os.path.join(
        _PROJECT_ROOT, "exports", f"live_feed_{date_str}",
        f"ticks_{date_str}.csv")
    if not os.path.isfile(ticks_path):
        print(f"ERROR: ticks file not found: {ticks_path}", file=sys.stderr)
        return 2

    # Truncation guard: a full NSE session records ~90k+ ticks. A much
    # smaller file usually means an interrupted download/partial write
    # clobbered the source (the replay only READS it - but helper scripts
    # like download_ticks.py write this path). Fail loudly instead of
    # replaying a 20-minute sliver of a day.
    if os.path.getsize(ticks_path) < 500_000:
        print(
            f"ERROR: ticks file looks truncated ({os.path.getsize(ticks_path)} "
            f"bytes, expected ~5MB+ for a full session): {ticks_path}",
            file=sys.stderr,
        )
        print("       Restore it from the recorded live session "
              "(exports/live_feed_<date>/ticks_<date>.csv or "
              "exports/oldlive_feed_<date>/) and re-run.", file=sys.stderr)
        return 2

    warmup_path = args.warmup
    if not warmup_path and not args.no_prepare:
        # ONE-COMMAND flow: build the warm-up automatically (reuse the
        # newest recorded live warm-up, else fetch Dhan REST), then replay.
        _scripts_dir = os.path.dirname(os.path.abspath(__file__))
        if _scripts_dir not in sys.path:
            sys.path.insert(0, _scripts_dir)
        import prepare_replay_warmup as _pw

        try:
            warmup_path = _pw.build_warmup(
                replay_date, args.start, days=10,
                source="", out="", no_rest=args.offline,
            )
        except RuntimeError as exc:
            print(f"  [REPLAY] warm-up prepare failed: {exc}", file=sys.stderr)
            if args.offline:
                return 2
            print("  [REPLAY] continuing - the engine will attempt its own "
                  "Dhan REST warm-up path (like a live session)")
    if warmup_path and not os.path.isfile(warmup_path):
        print(f"ERROR: warm-up file not found: {warmup_path}", file=sys.stderr)
        return 2

    if args.offline:
        import trading_engine.market_data.live_repository as _lr

        class _OfflineHist:
            def fetch_intraday(self, from_date, to_date, interval, config=None):
                return pd.DataFrame()

            def fetch_daily(self, from_date, to_date, config=None):
                return pd.DataFrame(
                    columns=["datetime", "open", "high", "low", "close",
                             "volume"])

        _lr.DhanRepository = lambda *a, **k: _OfflineHist()
        if not warmup_path:
            print("ERROR: --offline requires --warmup (no REST available).",
                  file=sys.stderr)
            return 2

    from trading_engine.engine import Application
    from trading_engine.models import BacktestConfig
    from trading_engine.risk.presets import RR_PRESETS

    run_all = args.preset == "0"
    preset_key = args.preset if not run_all else "1"
    label = RR_PRESETS.get(preset_key, ("Preset",))[0] if not run_all else ""

    from trading_engine.market_data.live_repository import (
        EARLY_TF_MIN_BARS,
        _parse_tf_min_bars,
    )

    tf_min_bars = {}
    if args.tf_min_bars:
        tf_min_bars = _parse_tf_min_bars(args.tf_min_bars)
    elif args.early_mode:
        tf_min_bars = dict(EARLY_TF_MIN_BARS)

    cfg_kwargs = {}
    if tf_min_bars:
        cfg_kwargs["tf_min_bars"] = tf_min_bars
    if args.early_mode or args.no_tf_skip:
        cfg_kwargs["tf_skip_on_insufficient_data"] = False
    # HTF confirmation is ON by default (A1): on trending days it vetoes the
    # counter-trend entries that get stopped out on bounces. --no-htf-confirm
    # restores the unconfirmed flow.
    cfg_kwargs["require_htf_alignment"] = not args.no_htf_confirm
    if args.htf_confirm2:
        cfg_kwargs["require_htf2_alignment"] = True
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date=(replay_date - timedelta(days=10)).isoformat(),
        end_date=args.date,
        data_mode="HISTORICAL",
        replay_date=args.date,
        replay_speed=args.speed,
        replay_start_time=args.start,
        replay_end_time=args.end,
        replay_ticks_file=ticks_path,
        replay_warmup_file=warmup_path,
        live_feed_trigger_tf=args.trigger,
        live_feed_recompute_on="bar_close",
        live_feed_run_until="market_close",
        live_feed_warmup_days=10,
        run_all_presets=run_all,
        run_plan="single" if not run_all else "gradual",
        preset_key=preset_key,
        preset_label=label,
        live_mode=True,
        **cfg_kwargs,
    )

    print(f"[REPLAY] date={args.date} start={args.start} end={args.end or 'close'} "
          f"speed={args.speed:g}x trigger={args.trigger} "
          f"presets={'ALL' if run_all else preset_key} offline={args.offline} "
          f"early_mode={args.early_mode} no_tf_skip={args.no_tf_skip} "
          f"htf_confirm={not args.no_htf_confirm} htf_confirm2={args.htf_confirm2}")
    if tf_min_bars:
        print(f"[REPLAY] tf_min_bars={tf_min_bars}")
    print(f"[REPLAY] ticks={ticks_path}")
    print(f"[REPLAY] warmup={warmup_path or '(Dhan REST, live path)'}")
    print(f"[REPLAY] outputs -> exports/replay_{date_str}/")

    if args.dry_run:
        print("[REPLAY] dry-run: skipping the replay session.")
        return 0

    Application().run_live_feed_backtest(cfg, _validated=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
