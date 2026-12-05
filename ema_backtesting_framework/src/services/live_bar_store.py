"""Thread-safe in-memory store for live ticks and finalized 1-minute bars.

The backtest engine only ever sees *finalized* bars. The forming 1-minute bar
lives inside :class:`~src.services.live_bar_builder.LiveBarBuilder` and is never
appended here until it closes.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional

import pandas as pd

LIVE_BAR_COLUMNS = ["datetime", "open", "high", "low", "close", "volume", "volume_quality"]
LIVE_TICK_COLUMNS = ["recv_ts_ist", "exchange_ts", "ltp", "volume_cum", "packet_type"]


class LiveBarStore:
    """Append-only store for finalized live bars plus the REST warm-up frame."""

    def __init__(self, session_dir: str, config=None, logger=None):
        self.session_dir = session_dir
        os.makedirs(session_dir, exist_ok=True)
        self._config = config
        self._logger = logger
        self._lock = threading.RLock()

        self._warmup_df = pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        self._live_bars: List[Dict] = []
        self._tick_count = 0
        self._persist_ticks = bool(getattr(config, "live_feed_persist_ticks", True))
        self._persist_bars = bool(getattr(config, "live_feed_persist_bars", True))
        self._max_memory_bars = int(getattr(config, "live_feed_max_memory_bars", 20000) or 20000)
        self._trim_warning_emitted = False

        self.bars_path = os.path.join(session_dir, "bars_1m.csv")
        tick_day = pd.Timestamp.now().strftime("%Y%m%d")
        replay_day = str(getattr(config, "replay_date", "") or "").strip() if config is not None else ""
        if replay_day:
            tick_day = replay_day.replace("-", "")
        self.ticks_path = os.path.join(session_dir, "ticks_%s.csv" % tick_day)
        self.warmup_path = os.path.join(session_dir, "warmup_1m.csv")

        self._bars_header_written = os.path.isfile(self.bars_path) and os.path.getsize(self.bars_path) > 0
        self._tick_fh = None
        if self._persist_ticks:
            self._tick_fh = open(self.ticks_path, "a", encoding="utf-8", newline="")
            if os.path.getsize(self.ticks_path) == 0:
                self._tick_fh.write(",".join(LIVE_TICK_COLUMNS) + "\n")
                self._tick_fh.flush()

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
            self._warmup_df = df.reset_index(drop=True)
            self._trim_locked()
        if persist and not df.empty:
            out = df.copy()
            if "datetime" in out.columns:
                out["datetime"] = pd.to_datetime(out["datetime"]).astype(str)
            out.to_csv(self.warmup_path, index=False)

    def warmup_bar_count(self) -> int:
        with self._lock:
            return int(len(self._warmup_df))

    # ------------------------------------------------------------------
    # live bars
    # ------------------------------------------------------------------
    def append_bar(self, bar: Dict) -> None:
        row = dict(bar)
        row.setdefault("volume_quality", 1.0)
        # Normalise to the canonical column order; ignore extra audit fields.
        row = {col: row.get(col) for col in LIVE_BAR_COLUMNS}
        with self._lock:
            self._live_bars.append(row)
            if self._persist_bars:
                self._append_bar_csv_locked(row)
            self._trim_locked()

    def _append_bar_csv_locked(self, row: Dict) -> None:
        try:
            out = pd.DataFrame([row], columns=LIVE_BAR_COLUMNS)
            out["datetime"] = pd.to_datetime(out["datetime"]).astype(str)
            out.to_csv(
                self.bars_path,
                mode="a",
                header=not self._bars_header_written,
                index=False,
            )
            self._bars_header_written = True
        except Exception as exc:  # persistence must never break the feed
            self._log(f"bars_1m.csv write failed: {exc}")

    def live_bar_count(self) -> int:
        with self._lock:
            return len(self._live_bars)

    def last_live_bar(self) -> Optional[Dict]:
        with self._lock:
            return dict(self._live_bars[-1]) if self._live_bars else None

    def live_bars_since(self, start_index: int) -> List[Dict]:
        with self._lock:
            start = max(0, int(start_index))
            return [dict(row) for row in self._live_bars[start:]]

    def live_bars_df(self) -> pd.DataFrame:
        with self._lock:
            if not self._live_bars:
                return pd.DataFrame(columns=LIVE_BAR_COLUMNS)
            return pd.DataFrame(self._live_bars, columns=LIVE_BAR_COLUMNS).reset_index(drop=True)

    def bars_1m_df(self, include_warmup: bool = True) -> pd.DataFrame:
        with self._lock:
            frames = []
            if include_warmup and not self._warmup_df.empty:
                frames.append(self._warmup_df.copy())
            if self._live_bars:
                frames.append(pd.DataFrame(self._live_bars, columns=LIVE_BAR_COLUMNS))
            if not frames:
                return pd.DataFrame(columns=LIVE_BAR_COLUMNS)
            df = pd.concat(frames, ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"])
        # Stable sort: warm-up rows are concatenated first, so equal-key rows
        # keep warm-up-before-live order and downstream keep="first" dedup
        # deterministically prefers the REST warm-up bar over a tick-built bar
        # for the same minute (quicksort scrambles equal keys).
        return df.sort_values("datetime", kind="mergesort").reset_index(drop=True)

    # ------------------------------------------------------------------
    # raw ticks (persistence only)
    # ------------------------------------------------------------------
    def append_tick(self, tick) -> None:
        with self._lock:
            self._tick_count += 1
            if self._tick_fh is None:
                return
            try:
                self._tick_fh.write(
                    "%s,%s,%s,%s,%s\n" % (
                        getattr(tick, "recv_ts_ist", ""),
                        getattr(tick, "exchange_ts", ""),
                        getattr(tick, "ltp", ""),
                        getattr(tick, "volume_cum", ""),
                        getattr(tick, "packet_type", ""),
                    )
                )
                if self._tick_count % 100 == 0:
                    self._tick_fh.flush()
            except Exception as exc:
                self._log(f"tick CSV write failed: {exc}")

    def tick_count(self) -> int:
        with self._lock:
            return self._tick_count

    # ------------------------------------------------------------------
    # memory management
    # ------------------------------------------------------------------
    def _trim_locked(self) -> None:
        total = len(self._warmup_df) + len(self._live_bars)
        if total <= self._max_memory_bars:
            return
        drop = total - self._max_memory_bars
        warm = len(self._warmup_df)
        if drop <= warm:
            self._warmup_df = self._warmup_df.iloc[drop:].reset_index(drop=True)
            self._log(
                f"memory cap {self._max_memory_bars} reached; dropped {drop} oldest warm-up bar(s)"
            )
            return
        # Never drop today's session bars. If they alone exceed the cap, warn.
        if warm:
            self._warmup_df = self._warmup_df.iloc[0:0]
        if not self._trim_warning_emitted:
            self._trim_warning_emitted = True
            self._log(
                f"memory cap {self._max_memory_bars} exceeded by live bars "
                f"({len(self._live_bars)}); keeping all session bars"
            )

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
            if self._tick_fh is not None:
                try:
                    self._tick_fh.flush()
                    self._tick_fh.close()
                finally:
                    self._tick_fh = None
