"""Thread-safe store for live ticks and finalized 1-minute bars.

The backtest engine only ever sees *finalized* bars. The forming 1-minute bar
lives inside :class:`~trading_engine.candles.builder.LiveBarBuilder` and is never
appended here until it closes.

Architecture
------------
:class:`LiveBarStore` is a thin **facade** combining the **repository**
pattern with **ports & adapters** persistence:

* :class:`~trading_engine.candles.repository.BarMemoryStore` - in-memory
  warm-up + live bars and the memory-cap trim policy.
* :class:`~trading_engine.candles.persistence.BarCsvWriter` /
  :class:`~trading_engine.candles.persistence.TickCsvWriter` - CSV output
  adapters that never let a write failure break the feed.

The facade owns the lock and the session paths; every component access is
serialized through it. The column constants are re-exported below so
existing ``from trading_engine.candles.store import ...`` imports keep
working unchanged.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional

import pandas as pd

from trading_engine.candles.persistence import BarCsvWriter, TickCsvWriter, write_warmup_csv
from trading_engine.candles.repository import BarMemoryStore
from trading_engine.candles.schema import LIVE_BAR_COLUMNS, LIVE_TICK_COLUMNS

_store_log = logging.getLogger(__name__)

__all__ = [
    "LiveBarStore",
    "LIVE_BAR_COLUMNS",
    "LIVE_TICK_COLUMNS",
]


class LiveBarStore:
    """Append-only store for finalized live bars plus the REST warm-up frame."""

    def __init__(self, session_dir: str, config=None, logger=None):
        self.session_dir = session_dir
        os.makedirs(session_dir, exist_ok=True)
        self._config = config
        self._logger = logger
        self._lock = threading.RLock()

        self._persist_ticks = bool(getattr(config, "live_feed_persist_ticks", True))
        self._persist_bars = bool(getattr(config, "live_feed_persist_bars", True))
        max_memory_bars = int(getattr(config, "live_feed_max_memory_bars", 20000) or 20000)

        self._repo = BarMemoryStore(max_bars=max_memory_bars, logger=self._log)

        self.bars_path = os.path.join(session_dir, "bars_1m.csv")
        # DATA_MODE=HISTORICAL: name the persisted tick file after the replay
        # date (parity with the live day's ticks_YYYYMMDD.csv). LIVE uses the
        # wall-clock date as before.
        replay_day = str(getattr(config, "replay_date", "") or "").replace("-", "")
        tick_day = replay_day or pd.Timestamp.now().strftime("%Y%m%d")
        self.ticks_path = os.path.join(session_dir, "ticks_%s.csv" % tick_day)
        self.warmup_path = os.path.join(session_dir, "warmup_1m.csv")

        self._bars_writer = BarCsvWriter(self.bars_path, logger=self._log)
        self._tick_writer = (
            TickCsvWriter(self.ticks_path, logger=self._log)
            if self._persist_ticks else None
        )
        self._tick_count = 0
        # Data revision counter: bumped whenever warm-up or live bars change.
        # A monotonically increasing per-process counter is enough to detect
        # "data changed since the last snapshot" (the per-scan snapshot also
        # pins bar counts / last bar timestamp / content hash).
        self._revision = 0

    # ------------------------------------------------------------------
    # revision tracking (scan snapshots)
    # ------------------------------------------------------------------
    def _bump_revision(self) -> int:
        with self._lock:
            self._revision += 1
            return self._revision

    def revision(self) -> int:
        with self._lock:
            return self._revision

    def revision_snapshot(self) -> Dict:
        """Consistent (revision, warmup/live counts, last bar, tick count)."""
        with self._lock:
            last = self._repo.last()
            return {
                "revision": self._revision,
                "warmup_bars": self._repo.warmup_count(),
                "live_bars": self._repo.live_count(),
                "tick_count": self._tick_count,
                "last_live_bar_dt": str(last.get("datetime")) if last else "",
            }

    # ------------------------------------------------------------------
    # warm-up (REST history)
    # ------------------------------------------------------------------
    def set_warmup_bars(self, df: Optional[pd.DataFrame], persist: bool = True) -> None:
        if df is None:
            df = pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        df = df.copy()
        for col in LIVE_BAR_COLUMNS:
            if col not in df.columns:
                df[col] = 1.0 if col == "volume_quality" else 0
        df = df[LIVE_BAR_COLUMNS]
        with self._lock:
            self._repo.set_warmup(df)
            self._revision += 1
        _store_log.debug("[store] warmup set | bars=%d persist=%s", len(df), persist)
        if persist and not df.empty:
            write_warmup_csv(df, self.warmup_path)

    def warmup_bar_count(self) -> int:
        with self._lock:
            return self._repo.warmup_count()

    # ------------------------------------------------------------------
    # live bars
    # ------------------------------------------------------------------
    def append_bar(self, bar: Dict) -> None:
        row = dict(bar)
        row.setdefault("volume_quality", 1.0)
        # Normalise to the canonical column order; ignore extra audit fields.
        row = {col: row.get(col) for col in LIVE_BAR_COLUMNS}
        with self._lock:
            self._repo.append(row)
            self._revision += 1
            if self._persist_bars:
                self._bars_writer.append(row)
        _store_log.debug("[store] bar appended | %s | live_bars=%d",
                         row.get("datetime"), self._repo.live_count())

    def live_bar_count(self) -> int:
        with self._lock:
            return self._repo.live_count()

    def last_live_bar(self) -> Optional[Dict]:
        with self._lock:
            return self._repo.last()

    def live_bars_since(self, start_index: int) -> List[Dict]:
        with self._lock:
            return self._repo.since(start_index)

    def live_bars_df(self) -> pd.DataFrame:
        with self._lock:
            return self._repo.live_df()

    def bars_1m_df(self, include_warmup: bool = True) -> pd.DataFrame:
        with self._lock:
            return self._repo.merged_df(include_warmup=include_warmup)

    # ------------------------------------------------------------------
    # raw ticks (persistence only)
    # ------------------------------------------------------------------
    def append_tick(self, tick) -> None:
        with self._lock:
            self._tick_count += 1
            count = self._tick_count
        if count == 1 or count % 1000 == 0:
            _store_log.debug("[store] ticks persisted=%d", count)
        with self._lock:
            if self._tick_writer is None:
                return
            self._tick_writer.write(tick)

    def tick_count(self) -> int:
        with self._lock:
            return self._tick_count

    def _log(self, message: str) -> None:
        if self._logger is not None:
            try:
                self._logger(message)
                return
            except Exception:
                pass
        print(f"  [LIVE-FEED] {message}")

    def close(self) -> None:
        with self._lock:
            if self._tick_writer is not None:
                self._tick_writer.close()
                self._tick_writer = None
