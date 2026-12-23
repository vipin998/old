"""In-memory repository for warm-up and live bars.

Design pattern: **repository**. This class is the single owner of the
warm-up frame and the session's finalized live bars plus the memory-cap
trimming policy; persistence is an orthogonal concern handled by the
adapters in :mod:`trading_engine.candles.persistence`. It is not
thread-safe on its own - the :class:`~trading_engine.candles.store.
LiveBarStore` facade serializes every call under its lock.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from trading_engine.candles.schema import LIVE_BAR_COLUMNS


class BarMemoryStore:
    """Owns warm-up + live bars in memory and enforces the bar cap.

    Trim policy: the oldest warm-up bars are dropped first; today's live
    session bars are never dropped (a one-time warning is logged if they
    alone exceed the cap).
    """

    def __init__(self, max_bars: int = 20000, logger=None) -> None:
        self._log = logger
        self._max_bars = max(0, int(max_bars))
        self._warmup = pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        self._bars: List[Dict] = []
        self._trim_warning_emitted = False

    # ------------------------------------------------------------- warm-up
    def set_warmup(self, df: pd.DataFrame) -> None:
        self._warmup = df.reset_index(drop=True)
        self._trim()

    def warmup_count(self) -> int:
        return int(len(self._warmup))

    # ------------------------------------------------------------ live bars
    def append(self, row: Dict) -> None:
        self._bars.append(row)
        self._trim()

    def live_count(self) -> int:
        return len(self._bars)

    def last(self) -> Optional[Dict]:
        return dict(self._bars[-1]) if self._bars else None

    def since(self, start_index: int) -> List[Dict]:
        start = max(0, int(start_index))
        return [dict(row) for row in self._bars[start:]]

    def live_df(self) -> pd.DataFrame:
        if not self._bars:
            return pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        return pd.DataFrame(self._bars, columns=LIVE_BAR_COLUMNS).reset_index(drop=True)

    def merged_df(self, include_warmup: bool = True) -> pd.DataFrame:
        """Warm-up frame followed by live bars, sorted stably by datetime.

        Stable sort (mergesort): warm-up rows are concatenated first, so
        equal-key rows keep warm-up-before-live order and downstream
        ``keep="first"`` dedup deterministically prefers the REST warm-up
        bar over a tick-built bar for the same minute.
        """
        frames = []
        if include_warmup and not self._warmup.empty:
            frames.append(self._warmup.copy())
        if self._bars:
            frames.append(pd.DataFrame(self._bars, columns=LIVE_BAR_COLUMNS))
        if not frames:
            return pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        df = pd.concat(frames, ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df.sort_values("datetime", kind="mergesort").reset_index(drop=True)

    # ----------------------------------------------------------- memory cap
    def _trim(self) -> None:
        total = len(self._warmup) + len(self._bars)
        if total <= self._max_bars:
            return
        drop = total - self._max_bars
        warm = len(self._warmup)
        if drop <= warm:
            self._warmup = self._warmup.iloc[drop:].reset_index(drop=True)
            self._log(
                f"memory cap {self._max_bars} reached; dropped {drop} oldest warm-up bar(s)"
            )
            return
        # Never drop today's session bars. If they alone exceed the cap, warn.
        if warm:
            self._warmup = self._warmup.iloc[0:0]
        if not self._trim_warning_emitted:
            self._trim_warning_emitted = True
            self._log(
                f"memory cap {self._max_bars} exceeded by live bars "
                f"({len(self._bars)}); keeping all session bars"
            )
