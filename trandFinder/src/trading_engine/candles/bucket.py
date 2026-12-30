"""Forming-bar aggregation: the pure state machine behind the bar builder.

Design pattern
--------------
* **State pattern** - :class:`BucketAccumulator` is the IDLE/FORMING state
  machine that folds ticks into a 1-minute OHLC bucket and finalizes it.
  Callers drive the transitions explicitly (``begin`` -> ``update`` ->
  ``finalize``) and never touch its fields directly.

The class is deliberately lock-free and side-effect free: locking and IO are
owned by the :class:`~trading_engine.candles.builder.LiveBarBuilder` facade
that composes it.
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


class BucketAccumulator:
    """OHLC state machine for the currently forming 1-minute bucket.

    Only finalized bars leave this object; the forming bucket is never
    exposed to downstream consumers. State transitions:

    * ``begin``  - IDLE -> FORMING, seed OHLC from the first tick,
    * ``update`` - FORMING -> FORMING, fold a later tick into the bucket
      (chronological ticks set high/low/close; out-of-order ticks may only
      widen the open/high/low),
    * ``finalize``- FORMING -> IDLE, return the finished bar dict.
    """

    def __init__(self) -> None:
        self.start: Optional[pd.Timestamp] = None
        self.first_ts: Optional[pd.Timestamp] = None
        self.last_ts: Optional[pd.Timestamp] = None
        self.last_finalized_start: Optional[pd.Timestamp] = None
        self._open = self._high = self._low = self._close = None

    @property
    def forming(self) -> bool:
        return self.start is not None

    def begin(self, bucket: pd.Timestamp, ts: pd.Timestamp, ltp: float) -> None:
        self.start = bucket
        self.first_ts = ts
        self.last_ts = ts
        self._open = self._high = self._low = self._close = float(ltp)

    def update(self, ts: pd.Timestamp, ltp: float) -> None:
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

    def finalize(self) -> Dict:
        bar = {
            "datetime": self.start,
            "open": float(self._open),
            "high": float(self._high),
            "low": float(self._low),
            "close": float(self._close),
        }
        self.last_finalized_start = self.start
        self.start = None
        self.first_ts = None
        self.last_ts = None
        self._open = self._high = self._low = self._close = None
        return bar
