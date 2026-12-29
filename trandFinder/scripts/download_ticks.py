"""Download a day's 1-minute bars from Dhan REST and turn them into a
replayable ticks CSV (a full tick stream is not available from Dhan history).

DATA_MODE=HISTORICAL replays recorded ticks; for a day that was never
recorded by a live session, this script rebuilds the tick stream:

1. ``DhanRepository.fetch_intraday(date, date, 1)`` downloads the official
   1-minute bars for the session (needs valid DHAN_* credentials in .env);
2. each bar is expanded into 4 ticks at +5/+20/+35/+50s with prices
   open -> high -> low -> close, and volume distributed cumulatively - the
   bar builder then reconstructs the EXACT downloaded OHLCV.

So the replayed bars equal the live market's official 1-minute bars; only
tick-level intra-minute timing is synthetic (same convention as
``scripts/make_replay_ticks.py``).

Usage (from the project root)::

    python scripts/download_ticks.py --date 2026-12-24
    python scripts/download_ticks.py --date 2026-12-24 --start 09:15 --end 15:30

    # then replay the whole day from the open:
    python scripts/run_replay.py --date 2026-12-24 --start 09:15 --trigger 1min `
        --ticks exports/ticks_20261224.csv

Output default: ``exports/ticks_<date>.csv`` (never overwrites a recorded
``live_feed_*/ticks_<date>.csv``).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

from trading_engine.utils.timezone import IST, SESSION_CLOSE, SESSION_OPEN

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_args():
    p = argparse.ArgumentParser(
        description="Download Dhan REST 1m bars and synthesize a replayable "
                    "ticks CSV."
    )
    p.add_argument("--date", required=True, help="Session date YYYY-MM-DD")
    p.add_argument("--start", default="09:15", help="Session start HH:MM")
    p.add_argument("--end", default="15:30", help="Session end HH:MM")
    p.add_argument("--out", default="",
                   help="Output CSV (default exports/ticks_<date>.csv)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    replay_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    date_str = replay_date.strftime("%Y%m%d")
    out_path = args.out or os.path.join(
        _PROJECT_ROOT, "exports", f"ticks_{date_str}.csv"
    )

    from trading_engine.market_data.dhan_rest import DhanRepository

    print(f"  [TICKS] downloading Dhan intraday 1m for {args.date}")
    try:
        repo = DhanRepository()
        bars = repo.fetch_intraday(args.date, args.date, 1)
    except Exception as exc:
        print(
            f"  [TICKS] ERROR: download failed: {exc}\n"
            "           Check DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN in the "
            "project .env\n"
            "           (Dhan rejects expired tokens with DH-901).",
            file=sys.stderr,
        )
        return 2

    if bars is None or bars.empty or "datetime" not in bars.columns:
        print(f"  [TICKS] ERROR: no 1m bars returned for {args.date} "
              f"(holiday? future date?)", file=sys.stderr)
        return 2

    bars = bars.copy()
    bars["datetime"] = pd.to_datetime(bars["datetime"], errors="coerce")
    if bars["datetime"].dt.tz is None:
        bars["datetime"] = bars["datetime"].dt.tz_localize(IST)
    bars = bars.dropna(subset=["datetime"]).sort_values("datetime")
    print(f"  [TICKS] downloaded {len(bars)} bar(s) "
          f"[{bars['datetime'].iloc[0]} -> {bars['datetime'].iloc[-1]}]")

    start_t = datetime.strptime(args.start, "%H:%M").time()
    end_t = datetime.strptime(args.end, "%H:%M").time()
    day = pd.Timestamp(replay_date).tz_localize(IST).normalize()
    start_ts = day + pd.Timedelta(hours=start_t.hour, minutes=start_t.minute)
    end_ts = day + pd.Timedelta(hours=end_t.hour, minutes=end_t.minute)
    window = bars[(bars["datetime"] >= start_ts)
                  & (bars["datetime"] < end_ts)]
    if window.empty:
        print(f"  [TICKS] ERROR: no bars inside {args.start}-{args.end} "
              f"(day covers {bars['datetime'].iloc[0]:%H:%M} -> "
              f"{bars['datetime'].iloc[-1]:%H:%M})", file=sys.stderr)
        return 2

    # Synthesize ticks from the downloaded bars (exact OHLC reconstruction).
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                     encoding="utf-8") as handle:
        temp_bars = handle.name
    window.reset_index(drop=True).to_csv(temp_bars, index=False)

    from make_replay_ticks import make_ticks  # scripts/ sibling
    ticks = make_ticks(temp_bars)
    try:
        os.remove(temp_bars)
    except OSError:
        pass

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ticks.to_csv(out_path, index=False)
    print(f"  [TICKS] wrote {len(ticks)} tick(s) "
          f"[{ticks['exchange_ts'].iloc[0]} -> "
          f"{ticks['exchange_ts'].iloc[-1]}] to {out_path}")
    print("  [TICKS] next:")
    print(f"    python scripts/run_replay.py --date {args.date} "
          f"--start {args.start} --trigger 1min --ticks {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
