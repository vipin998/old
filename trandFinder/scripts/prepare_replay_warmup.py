"""Prepare the warm-up CSV for a HISTORICAL replay (no recorded file needed).

DATA_MODE=HISTORICAL replays the live pipeline with recorded ticks. Exactly
like a live session, the strategy needs indicator warm-up before the replay
window; without it every timeframe reports ``insufficient_data`` and signals
do not match the live day (see ``docs/liveBacktest.md``).

This script rebuilds that warm-up, in priority order:

1. ``--source``          an existing recorded CSV (e.g. a previous day's
                         ``exports/live_feed_*/warmup_1m.csv``);
2. otherwise the NEWEST  ``exports/live_feed_*/warmup_1m.csv`` is reused;
3. otherwise Dhan REST  intraday history is fetched directly from the live
   market (same credentials/env a live session uses).

The frame is then trimmed so that NO bar at/after the replay start remains
(lookahead prevention). Bars BEFORE the start on the replay day are KEPT:
that is exactly what a live session starting at that time already has in its
REST warm-up (e.g. a 09:30 live session holds the 09:15-09:29 bars).

Usage (from the project root)::

    # Morning replay (09:30), warm-up rebuilt from the live market (REST)
    python scripts/prepare_replay_warmup.py --date 2026-12-24 --start 09:30

    # Reuse a recorded live day's warm-up
    python scripts/prepare_replay_warmup.py --date 2026-12-25 --start 09:15 `
        --source exports/live_feed_20261224/warmup_1m.csv

    # Then replay with it
    python scripts/run_replay.py --date 2026-12-24 --start 09:30 `
        --warmup exports/warmup_replay_20261224.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime, timedelta

import pandas as pd

from trading_engine.candles.schema import LIVE_BAR_COLUMNS
from trading_engine.utils.timezone import IST

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_args():
    p = argparse.ArgumentParser(
        description="Build the warm-up CSV for a HISTORICAL replay session."
    )
    p.add_argument("--date", required=True,
                   help="Replay date, YYYY-MM-DD")
    p.add_argument("--start", default="09:15",
                   help="Replay start time HH:MM (bars from this time onward "
                        "are excluded from the warm-up; default 09:15)")
    p.add_argument("--days", type=int, default=10,
                   help="Warm-up window in calendar days (default 10)")
    p.add_argument("--source", default="",
                   help="Optional existing warm-up/bars CSV to reuse")
    p.add_argument("--out", default="",
                   help="Output CSV (default exports/warmup_replay_<date>.csv)")
    p.add_argument("--no-rest", action="store_true",
                   help="Never fetch from Dhan REST (offline mode)")
    return p.parse_args()


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "datetime" not in out.columns:
        raise ValueError("source CSV has no 'datetime' column")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    if out["datetime"].dt.tz is None:
        out["datetime"] = out["datetime"].dt.tz_localize(IST)
    else:
        out["datetime"] = out["datetime"].dt.tz_convert(IST)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "volume_quality" not in out.columns:
        out["volume_quality"] = 1.0
    out = out[LIVE_BAR_COLUMNS].dropna(subset=["datetime"])
    return (out
            .drop_duplicates(subset=["datetime"], keep="first")
            .sort_values("datetime", kind="mergesort")
            .reset_index(drop=True))


def _newest_recorded_warmup() -> str:
    candidates = sorted(
        glob.glob(os.path.join(_PROJECT_ROOT, "exports", "live_feed_*",
                               "warmup_1m.csv")),
        key=os.path.getmtime,
        reverse=True,
    )
    return candidates[0] if candidates else ""


def _fetch_from_market(start_iso: str, end_iso: str) -> pd.DataFrame:
    from trading_engine.market_data.dhan_rest import DhanRepository

    print(f"  [WARMUP] fetching Dhan intraday 1m {start_iso} -> {end_iso}")
    repo = DhanRepository()
    df = repo.fetch_intraday(start_iso, end_iso, 1)
    if df is None or df.empty:
        raise RuntimeError(
            "Dhan REST returned no intraday data for "
            f"{start_iso} -> {end_iso}. Check DHAN_* credentials / env, or "
            "pass --source with a recorded warm-up CSV."
        )
    return df


def build_warmup(replay_date, start_time: str, days: int = 10,
                 source: str = "", out: str = "", no_rest: bool = False) -> str:
    """Prepare the warm-up CSV for a replay and return its path.

    Priority: ``source`` -> newest recorded ``live_feed_*/warmup_1m.csv`` ->
    Dhan REST intraday fetch (unless ``no_rest``). The frame is trimmed to
    bars strictly before the replay start (lookahead prevention); pre-start
    bars of the replay day are kept (a live session at that time already
    holds them via REST).
    """
    start_t = datetime.strptime(start_time, "%H:%M").time()
    start_ts = pd.Timestamp(datetime.combine(replay_date, start_t), tz=IST)
    from_date = replay_date - timedelta(days=max(0, days))
    out_path = out or os.path.join(
        _PROJECT_ROOT, "exports", f"warmup_replay_{replay_date:%Y%m%d}.csv"
    )

    chosen = source or _newest_recorded_warmup()
    if chosen:
        print(f"  [WARMUP] reusing recorded frame: {chosen}")
        frame = _normalize(pd.read_csv(chosen, comment="#"))
    elif no_rest:
        raise RuntimeError(
            "no recorded warm-up found and --no-rest given; cannot build "
            "warm-up"
        )
    else:
        frame = _normalize(_fetch_from_market(
            from_date.isoformat(), replay_date.isoformat()
        ))

    trimmed = frame[(frame["datetime"] >= pd.Timestamp(from_date, tz=IST))
                    & (frame["datetime"] < start_ts)]
    if trimmed.empty:
        raise RuntimeError(
            f"nothing left after trimming to < {start_ts} (source range "
            f"{frame['datetime'].min()} .. {frame['datetime'].max()})"
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    trimmed.to_csv(out_path, index=False)

    print(f"  [WARMUP] wrote {out_path}")
    print(f"           bars={len(trimmed)} | "
          f"range={trimmed['datetime'].min()} -> {trimmed['datetime'].max()}")
    last = trimmed["datetime"].max()
    gap_days = (pd.Timestamp(replay_date, tz=IST).normalize()
                - last.normalize()).days
    if gap_days > 2:
        print(f"  [WARMUP] WARNING: last warm-up bar is {gap_days} days "
              f"before the replay date - indicators will be stale.")
    return out_path


def main() -> int:
    args = _parse_args()
    replay_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    try:
        path = build_warmup(
            replay_date,
            args.start,
            days=args.days,
            source=args.source,
            out=args.out,
            no_rest=args.no_rest,
        )
    except RuntimeError as exc:
        print(f"  [WARMUP] ERROR: {exc}", file=sys.stderr)
        return 2
    print("  [WARMUP] next: python scripts/run_replay.py "
          f"--date {args.date} --start {args.start} --warmup {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
