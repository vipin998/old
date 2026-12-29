"""Build a FULL-day ticks file for a replay whose recording started late.

Example: the recorded 2026-12-24 session's ticks begin at 12:36:19 (the live
feed connected after lunch), so a ``--start 09:15`` replay would have no
morning data at all. This script fills the gap:

* morning part (session open -> first recorded tick): synthesized from the
  recorded live day's morning 1m bars (``warmup_1m.csv``) - 4 ticks per bar
  (open/high/low/close) so the bar builder rebuilds the EXACT recorded OHLCV;
* remainder: the real recorded ticks, untouched.

The merged file can then be replayed from the market open:

    python scripts/build_full_day_ticks.py --date 2026-12-24
    python scripts/run_replay.py --date 2026-12-24 --start 09:15 --trigger 1min `
        --ticks exports/live_feed_20261224/ticks_20261224_full.csv

Known limits (documented in docs/liveBacktest.md): the synthesized morning
is the live day's official REST bars (exact OHLC, recorded volumes); the
afternoon keeps the real ticks whose ``volume_cum`` is 0, so afternoon
tick-built volumes differ from the live session's (the same known
divergence as any recorded-ticks replay).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

from trading_engine.utils.timezone import IST

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_args():
    p = argparse.ArgumentParser(
        description="Merge synthetic morning ticks with a recorded ticks CSV "
                    "into one full-day ticks file."
    )
    p.add_argument("--date", required=True, help="Replay date YYYY-MM-DD")
    p.add_argument("--bars", default="",
                   help="Morning bars CSV (default exports/live_feed_<date>/"
                        "warmup_1m.csv)")
    p.add_argument("--ticks", default="",
                   help="Recorded ticks CSV (default exports/live_feed_<date>/"
                        "ticks_<date>.csv)")
    p.add_argument("--out", default="",
                   help="Output CSV (default exports/live_feed_<date>/"
                        "ticks_<date>_full.csv)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    replay_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    date_str = replay_date.strftime("%Y%m%d")
    live_dir = os.path.join(_PROJECT_ROOT, "exports", f"live_feed_{date_str}")

    bars_path = args.bars or os.path.join(live_dir, "warmup_1m.csv")
    ticks_path = args.ticks or os.path.join(live_dir, f"ticks_{date_str}.csv")
    out_path = args.out or os.path.join(
        live_dir, f"ticks_{date_str}_full.csv"
    )
    for label, path in (("bars", bars_path), ("ticks", ticks_path)):
        if not os.path.isfile(path):
            print(f"ERROR: {label} file not found: {path}", file=sys.stderr)
            return 2

    from make_replay_ticks import make_ticks  # scripts/ sibling

    recorded = pd.read_csv(ticks_path)
    recorded["exchange_ts"] = pd.to_datetime(
        recorded["exchange_ts"], errors="coerce"
    )
    if recorded["exchange_ts"].dt.tz is None:
        recorded["exchange_ts"] = recorded["exchange_ts"].dt.tz_localize(IST)
    recorded = recorded.dropna(subset=["exchange_ts"]).sort_values("exchange_ts")
    first_rec = recorded["exchange_ts"].iloc[0]
    first_minute = first_rec.floor("1min")
    print(f"  [TICKS] recorded ticks: {len(recorded)} | first={first_rec}")

    bars = pd.read_csv(bars_path, comment="#")
    bars["datetime"] = pd.to_datetime(bars["datetime"], errors="coerce")
    if bars["datetime"].dt.tz is None:
        bars["datetime"] = bars["datetime"].dt.tz_localize(IST)
    day_rows = bars[bars["datetime"].dt.date == replay_date]
    morning = day_rows[day_rows["datetime"] < first_minute]
    print(f"  [TICKS] replay-day bars in {os.path.basename(bars_path)}: "
          f"{len(day_rows)} | morning (before {first_minute:%H:%M}): "
          f"{len(morning)}")

    if morning.empty:
        print(f"  [TICKS] recording already starts at/after the session open "
              f"({first_rec}); copying it unchanged to {out_path}")
        recorded.to_csv(out_path, index=False)
        return 0

    # Synthesize ticks for the morning bars (exact OHLC reconstruction).
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                     encoding="utf-8") as handle:
        temp_bars = handle.name
    morning.reset_index(drop=True).to_csv(temp_bars, index=False)
    synthetic = make_ticks(temp_bars)
    try:
        os.remove(temp_bars)
    except OSError:
        pass

    merged = pd.concat(
        [synthetic, recorded[list(synthetic.columns)]], ignore_index=True
    )
    merged = merged.sort_values("exchange_ts", kind="mergesort")
    merged = merged.drop_duplicates(subset=["exchange_ts", "ltp"], keep="first")
    merged = merged.reset_index(drop=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"  [TICKS] wrote {len(merged)} tick(s) "
          f"[{merged['exchange_ts'].iloc[0]} -> {merged['exchange_ts'].iloc[-1]}]"
          f" to {out_path}")
    print("  [TICKS] next:")
    print(f"    python scripts/run_replay.py --date {args.date} "
          f"--start 09:15 --trigger 1min --ticks {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
