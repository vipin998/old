"""CSV persistence adapters for live candles and ticks.

Design pattern: **ports & adapters** (hexagonal style). The in-memory
:class:`~trading_engine.candles.repository.BarMemoryStore` knows nothing
about files; these adapter classes implement the "write it to CSV" output
port. Persistence failures are logged and swallowed here because they must
never break the live feed - only the warm-up dump is allowed to raise
(it is a one-shot setup step, not a hot path).
"""

from __future__ import annotations

import os
from typing import Dict

import pandas as pd

from trading_engine.candles.schema import LIVE_BAR_COLUMNS, LIVE_TICK_COLUMNS


class BarCsvWriter:
    """Append-only ``bars_1m.csv`` writer; writes the header exactly once.

    The header is only written when the file did not already contain data,
    so restarts against an existing session file never duplicate it.
    """

    def __init__(self, bars_path: str, logger=None) -> None:
        self._path = bars_path
        self._log = logger
        self._header_written = (
            os.path.isfile(bars_path) and os.path.getsize(bars_path) > 0
        )

    def append(self, row: Dict) -> None:
        try:
            out = pd.DataFrame([row], columns=LIVE_BAR_COLUMNS)
            out["datetime"] = pd.to_datetime(out["datetime"]).astype(str)
            out.to_csv(
                self._path,
                mode="a",
                header=not self._header_written,
                index=False,
            )
            self._header_written = True
        except Exception as exc:  # persistence must never break the feed
            self._log(f"bars_1m.csv write failed: {exc}")


class TickCsvWriter:
    """Streaming ``ticks_YYYYMMDD.csv`` writer with periodic flushing.

    Opens in append mode on construction (writing the header into an empty
    file) and flushes every 100 ticks so a crash loses at most one flush
    batch. Call :meth:`close` on shutdown.
    """

    def __init__(self, ticks_path: str, logger=None) -> None:
        self._log = logger
        self._written = 0
        self._fh = open(ticks_path, "a", encoding="utf-8", newline="")
        if os.path.getsize(ticks_path) == 0:
            self._fh.write(",".join(LIVE_TICK_COLUMNS) + "\n")
            self._fh.flush()

    def write(self, tick) -> None:
        self._written += 1
        try:
            self._fh.write(
                "%s,%s,%s,%s,%s\n" % (
                    getattr(tick, "recv_ts_ist", ""),
                    getattr(tick, "exchange_ts", ""),
                    getattr(tick, "ltp", ""),
                    getattr(tick, "volume_cum", ""),
                    getattr(tick, "packet_type", ""),
                )
            )
            if self._written % 100 == 0:
                self._fh.flush()
        except Exception as exc:
            self._log(f"tick CSV write failed: {exc}")

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            finally:
                self._fh = None


def write_warmup_csv(df: pd.DataFrame, warmup_path: str) -> None:
    """One-shot full rewrite of ``warmup_1m.csv`` (setup path, may raise)."""
    out = df.copy()
    if "datetime" in out.columns:
        out["datetime"] = pd.to_datetime(out["datetime"]).astype(str)
    out.to_csv(warmup_path, index=False)
