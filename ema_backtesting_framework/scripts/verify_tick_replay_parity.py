"""One-off parity check: replay 2026-11-27 bars against the live session.

Path 1 (exact): use the bars the live session itself persisted.
Path 2 (fallback): rebuild bars from the recorded tick feed.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from src.models import BacktestConfig
from src.repositories.replay_feed_client import HistoricalReplayFeed


def base_config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-22",
        end_date="2026-11-27",
        replay_enabled=True,
        replay_date="2026-11-27",
        replay_mode="ticks",
        replay_ticks_path="exports/live_feed_20261127/ticks_20261127.csv",
        replay_skip_reconcile=True,
    )
    values.update(overrides)
    return BacktestConfig(**values)


def compare(feed, label):
    if feed.fatal_error:
        print(f"[{label}] FATAL: {feed.fatal_error}")
        return
    replay_bars = feed.all_bars_df().copy()
    replay_bars["key"] = pd.to_datetime(replay_bars["datetime"]).astype(str)
    live_bars = pd.read_csv("exports/live_feed_20261127/bars_1m.csv", comment="#")
    live_bars["key"] = pd.to_datetime(live_bars["datetime"]).astype(str)
    merged = replay_bars.merge(live_bars, on="key", suffixes=("_replay", "_live"))
    n_diff = 0
    for col in ("open", "high", "low", "close"):
        d = (merged[f"{col}_replay"] - merged[f"{col}_live"]).abs()
        n_diff = max(n_diff, int((d > 0).sum()))
        print(f"[{label}] {col}: matched {len(merged)}, max diff {d.max():.4f}, "
              f"minutes differing {int((d > 0).sum())}")
    print(f"[{label}] bars with any OHLC diff: {n_diff} / {len(merged)}")


exact = HistoricalReplayFeed(
    base_config(replay_bars_file="exports/live_feed_20261127/bars_1m.csv"),
    historical_repo=None,
)
exact.start()
compare(exact, "recorded-bars")

fallback = HistoricalReplayFeed(
    base_config(replay_bars_file="/nonexistent/bars.csv"),
    historical_repo=None,
)
fallback.start()
compare(fallback, "tick-rebuild")
