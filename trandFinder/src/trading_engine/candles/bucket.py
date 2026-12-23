"""Forming-bar aggregation: the pure state machines behind the bar builder.

Design patterns
---------------
* **State pattern** - :class:`BucketAccumulator` is the IDLE/FORMING state
  machine that folds ticks into a 1-minute OHLCV bucket and finalizes it.
  Callers drive the transitions explicitly (``begin`` -> ``update`` ->
  ``finalize``) and never touch its fields directly.
* **Strategy pattern** - per-bar volume is derived by a replaceable
  :class:`VolumeDeltaTracker` strategy, so the two supported volume
  semantics (cumulative-volume deltas vs. last-traded-quantity fallback)
  live in one swappable object instead of inline branches.

Both classes are deliberately lock-free and side-effect free: locking and
IO are owned by the :class:`~trading_engine.candles.builder.LiveBarBuilder`
facade that composes them.
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


class VolumeDeltaTracker:
    """Derives per-bar volume from a cumulative-volume tick series.

    Handles the three messy cases of live feeds:
    * missing cumulative values (``None``/unparseable/NaN) are ignored,
    * a drop in the cumulative value counts the new value once and is
      recorded in :attr:`resets` (session reset / feed glitch),
    * when no cumulative baseline exists yet, the first tick's last-traded
      quantity (``ltq``) seeds the bar instead.
    """

    def __init__(self) -> None:
        self._last_cum: Optional[float] = None
        self._volume = 0.0
        self.resets = 0

    @property
    def value(self) -> float:
        """Volume accumulated for the current bar."""
        return self._volume

    def begin(self, first_cum, first_ltq=None) -> None:
        """Start a new bar: reset the accumulator and fold in the first tick."""
        self._volume = 0.0
        # First tick ever: no previous cumulative value, so use the
        # last-traded quantity for this bar's initial volume.
        if self._last_cum is None and first_ltq is not None:
            try:
                self._volume = max(0.0, float(first_ltq))
            except (TypeError, ValueError):
                self._volume = 0.0
        self.apply(first_cum)

    def apply(self, volume_cum) -> None:
        """Fold one cumulative-volume reading into the current bar."""
        if volume_cum is None:
            return
        try:
            vol = float(volume_cum)
        except (TypeError, ValueError):
            return
        if vol != vol:  # NaN
            return

        if self._last_cum is None:
            self._last_cum = vol
            return

        delta = vol - self._last_cum
        if delta < 0:
            # Session reset / feed glitch: count the cumulative value once.
            self.resets += 1
            self._volume += max(0.0, vol)
        else:
            self._volume += delta
        self._last_cum = vol

    def reset_day(self) -> None:
        """Drop the cumulative baseline on a trading-day rollover."""
        self._last_cum = None


class BucketAccumulator:
    """OHLCV state machine for the currently forming 1-minute bucket.

    Only finalized bars leave this object; the forming bucket is never
    exposed to downstream consumers. State transitions:

    * ``begin``  - IDLE -> FORMING, seed OHLC and volume from the first tick,
    * ``update`` - FORMING -> FORMING, fold a later tick into the bucket
      (chronological ticks set high/low/close; out-of-order ticks may only
      widen the open/high/low),
    * ``finalize``- FORMING -> IDLE, return the finished bar dict.
    """

    def __init__(self, volume: Optional[VolumeDeltaTracker] = None) -> None:
        self.volume = volume or VolumeDeltaTracker()
        self.start: Optional[pd.Timestamp] = None
        self.first_ts: Optional[pd.Timestamp] = None
        self.last_ts: Optional[pd.Timestamp] = None
        self.last_finalized_start: Optional[pd.Timestamp] = None
        self._open = self._high = self._low = self._close = None

    @property
    def forming(self) -> bool:
        return self.start is not None

    def begin(self, bucket: pd.Timestamp, ts: pd.Timestamp, ltp: float,
              volume_cum, ltq=None) -> None:
        self.start = bucket
        self.first_ts = ts
        self.last_ts = ts
        self._open = self._high = self._low = self._close = float(ltp)
        self.volume.begin(volume_cum, ltq)

    def update(self, ts: pd.Timestamp, ltp: float, volume_cum) -> None:
        chronological = self.last_ts is None or ts >= self.last_ts
        if self.first_ts is None or ts < self.first_ts:
            self._open = float(ltp)
            self.first_ts = ts
        if chronological or ltp > self._high:
            self._high = max(float(self._high), float(ltp))
        if chronological or ltp < self._low:
            self._low = min(float(self._low), float(ltp))
        if chronological:
            self._close = float(ltp)
            self.last_ts = ts
            self.volume.apply(volume_cum)

    def finalize(self) -> Dict:
        bar = {
            "datetime": self.start,
            "open": float(self._open),
            "high": float(self._high),
            "low": float(self._low),
            "close": float(self._close),
            "volume": float(self.volume.value),
            "volume_quality": 1.0,
        }
        self.last_finalized_start = self.start
        self.start = None
        self.first_ts = None
        self.last_ts = None
        self._open = self._high = self._low = self._close = None
        return bar
