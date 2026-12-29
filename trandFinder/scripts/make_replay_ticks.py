"""Generate a synthetic ``ticks_YYYYMMDD.csv`` from recorded 1-minute bars.

DATA_MODE=HISTORICAL replay replaces the Dhan WebSocket with
``HistoricalTickSource``, which reads a recorded ticks CSV. No live session
has recorded ticks yet, so this script synthesizes them from the recorded
2026-12-21 NIFTY session bars (``tests/fixtures/bars_1m.csv``).

Synthesis per 1-minute bar: 4 ticks at +5/+20/+35/+50 seconds with prices
open -> high -> low -> close, so the bar builder reconstructs the exact
recorded OHLC; bar volume is distributed cumulatively so each rebuilt bar
carries the recorded volume. ``packet_type`` is "Quote Data" (NIFTY index
segment: ``full`` degrades to ``quote``).

Usage (from the project root)::

    python scripts/make_replay_ticks.py
    python scripts/make_replay_ticks.py tests/fixtures/bars_1m.csv OUT.csv

Default output: ``exports/live_feed_<date>/ticks_<date>.csv`` - the path
``_run_historical_session`` checks first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

TICK_COLUMNS = ["recv_ts_ist", "exchange_ts", "ltp", "volume_cum", "packet_type"]
TICK_OFFSETS = (("open", 5), ("high", 20), ("low", 35), ("close", 50))


def make_ticks(bars_path: Path) -> pd.DataFrame:
    bars = pd.read_csv(bars_path, comment="#")
    if "datetime" not in bars.columns:
        raise ValueError(f"{bars_path} has no 'datetime' column")
    bars["datetime"] = pd.to_datetime(bars["datetime"], errors="coerce")
    bars = bars.dropna(subset=["datetime"]).sort_values("datetime")

    rows = []
    cum_vol = 0.0
    for _, bar in bars.iterrows():
        base = bar["datetime"]
        vol = float(bar.get("volume", 0.0) or 0.0)
        for col, offset_sec in TICK_OFFSETS:
            ts = base + pd.Timedelta(seconds=offset_sec)
            cum_vol += vol / len(TICK_OFFSETS)
            rows.append(
                {
                    "recv_ts_ist": ts,
                    "exchange_ts": ts,
                    "ltp": float(bar[col]),
                    "volume_cum": round(cum_vol, 6),
                    "packet_type": "Quote Data",
                }
            )
    return pd.DataFrame(rows, columns=TICK_COLUMNS)


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[1]

    bars_arg = argv[1] if len(argv) > 1 else "tests/fixtures/bars_1m.csv"
    bars_path = Path(bars_arg)
    if not bars_path.is_absolute():
        bars_path = root / bars_path
    if not bars_path.is_file():
        print(f"bars file not found: {bars_path}")
        return 1

    ticks = make_ticks(bars_path)
    if ticks.empty:
        print(f"no ticks generated from {bars_path}")
        return 1

    session_date = pd.to_datetime(ticks["exchange_ts"].iloc[0]).strftime("%Y%m%d")
    if len(argv) > 2:
        out_path = Path(argv[2])
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
    else:
        out_path = (
            root / "exports" / f"live_feed_{session_date}" / f"ticks_{session_date}.csv"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ticks.to_csv(out_path, index=False)

    first = ticks["exchange_ts"].iloc[0]
    last = ticks["exchange_ts"].iloc[-1]
    print(f"wrote {len(ticks)} tick(s) [{first} -> {last}] to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
