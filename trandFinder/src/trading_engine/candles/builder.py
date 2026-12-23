"""Convert live ticks into finalized 1-minute OHLCV bars.

Parity notes:
- Bars are timestamped at the bucket *start* (09:15:00 for the first minute),
  matching Dhan REST 1-minute data. Resampling later uses the same
  ``closed="right", label="right"`` rule as the historical path.
- Only finalized bars are handed to the store / backtest. The currently forming
  bar is never exposed.

Architecture
------------
:class:`LiveBarBuilder` is a thin **facade** over small single-responsibility
components, glued by a **template method** emission pipeline:

    validate (tick plumbing)
      -> dedup   (:class:`~trading_engine.candles.dedup.TickDedupRing`)
      -> order checks
      -> accumulate (:class:`~trading_engine.candles.bucket.BucketAccumulator`,
                     state pattern, volume via the VolumeDeltaTracker strategy)
      -> emit    (reconcile hook -> log -> store append -> counter)

Locking lives only here, in the facade; the composed components are pure.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Dict, List, Optional

import pandas as pd

from ..utils.timezone import IST, ist_now
from trading_engine.candles.bucket import BucketAccumulator
from trading_engine.candles.dedup import TickDedupRing

_builder_log = logging.getLogger(__name__)


def _to_ist_timestamp(value) -> pd.Timestamp:
    ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
    if ts.tz is None:
        return ts.tz_localize(IST)
    return ts.tz_convert(IST)


class LiveBarBuilder:
    """State machine facade that builds finalized 1-minute bars from ticks."""

    def __init__(
        self,
        config,
        store,
        reconcile_fn: Optional[Callable] = None,
        logger: Optional[Callable] = None,
    ):
        self._config = config
        self._store = store
        self._reconcile_fn = reconcile_fn
        self._logger = logger
        self._lock = threading.RLock()

        self._dedup = TickDedupRing()
        self._bucket = BucketAccumulator()
        self._last_seen_ts: Optional[pd.Timestamp] = None

        self.finalized_bars = 0
        self.duplicate_ticks = 0
        self.out_of_order_ticks = 0

    @property
    def volume_resets(self) -> int:
        """Feed glitches detected by the volume-delta strategy."""
        return self._bucket.volume.resets

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def on_tick(self, tick) -> None:
        if tick is None:
            return
        ltp = getattr(tick, "ltp", None)
        if ltp is None or ltp != ltp:  # None or NaN
            return

        ts = _to_ist_timestamp(getattr(tick, "exchange_ts", None))
        volume_cum = getattr(tick, "volume_cum", None)
        ltq = getattr(tick, "ltq", None)
        key = (ts.value, float(ltp), volume_cum)

        finalized: List[Dict] = []
        with self._lock:
            if not self._dedup.add(key):
                self.duplicate_ticks += 1
                return

            bucket = ts.floor("1min")
            if self._bucket.forming and bucket < self._bucket.start:
                self.out_of_order_ticks += 1
                return
            if (self._bucket.last_finalized_start is not None
                    and bucket <= self._bucket.last_finalized_start):
                self.out_of_order_ticks += 1
                return

            if self._last_seen_ts is not None and ts.date() != self._last_seen_ts.date():
                self._bucket.volume.reset_day()

            if self._bucket.forming and bucket > self._bucket.start:
                finalized.append(self._bucket.finalize())
                self._bucket.begin(bucket, ts, ltp, volume_cum, ltq)
            elif not self._bucket.forming:
                self._bucket.begin(bucket, ts, ltp, volume_cum, ltq)
            else:
                self._bucket.update(ts, ltp, volume_cum)

            if self._last_seen_ts is None or ts > self._last_seen_ts:
                self._last_seen_ts = ts

        for bar in finalized:
            self._emit(bar)

    def flush_expired(self, now=None) -> int:
        """Finalize the forming bar when wall-clock time has passed its end."""
        now_ts = _to_ist_timestamp(now) if now is not None else _to_ist_timestamp(ist_now())
        finalized = None
        with self._lock:
            if not self._bucket.forming:
                return 0
            if now_ts >= self._bucket.start + pd.Timedelta(minutes=1):
                finalized = self._bucket.finalize()
        if finalized is not None:
            self._emit(finalized)
            return 1
        return 0

    def stats(self) -> Dict:
        with self._lock:
            return {
                "finalized_bars": self.finalized_bars,
                "duplicate_ticks": self.duplicate_ticks,
                "out_of_order_ticks": self.out_of_order_ticks,
                "volume_resets": self.volume_resets,
                "forming_bucket": str(self._bucket.start) if self._bucket.forming else "",
            }

    # ------------------------------------------------------------------
    # emission pipeline (template method: reconcile hook, then persist)
    # ------------------------------------------------------------------
    def _emit(self, bar: Dict) -> None:
        if self._reconcile_fn is not None:
            try:
                replacement = self._reconcile_fn(bar, self._config)
                if replacement:
                    bar = replacement
            except Exception as exc:
                self._log(f"reconciliation skipped for {bar.get('datetime')}: {exc}")
        _builder_log.debug(
            "[bar] finalized %s | o=%.2f h=%.2f l=%.2f c=%.2f v=%.0f",
            bar.get("datetime"),
            bar.get("open"), bar.get("high"), bar.get("low"),
            bar.get("close"), bar.get("volume", 0.0),
        )
        try:
            self._store.append_bar(bar)
        except Exception as exc:
            self._log(f"bar store append failed: {exc}")
            return
        self.finalized_bars += 1

    def _log(self, message: str) -> None:
        if self._logger is not None:
            try:
                self._logger(message)
                return
            except Exception:
                pass
        print(f"  [LIVE-FEED] {message}")
