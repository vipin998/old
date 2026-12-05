"""Convert live ticks into finalized 1-minute OHLCV bars.

Parity notes:
- Bars are timestamped at the bucket *start* (09:15:00 for the first minute),
  matching Dhan REST 1-minute data. Resampling later uses the same
  ``closed="right", label="right"`` rule as the historical path.
- Only finalized bars are handed to the store / backtest. The currently forming
  bar is never exposed.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

import pandas as pd

from .ist_timezone import IST, ist_now


def _to_ist_timestamp(value) -> pd.Timestamp:
    ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
    if ts.tz is None:
        return ts.tz_localize(IST)
    return ts.tz_convert(IST)


class LiveBarBuilder:
    """State machine that builds finalized 1-minute bars from ticks."""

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

        self._bucket_start: Optional[pd.Timestamp] = None
        self._bucket_first_ts: Optional[pd.Timestamp] = None
        self._bucket_last_ts: Optional[pd.Timestamp] = None
        self._last_finalized_start: Optional[pd.Timestamp] = None
        self._open = self._high = self._low = self._close = None
        self._volume = 0.0
        self._last_volume_cum: Optional[float] = None

        self._recent_keys: Deque = deque(maxlen=2048)
        self._recent_key_set = set()
        self._last_seen_ts: Optional[pd.Timestamp] = None

        self.finalized_bars = 0
        self.duplicate_ticks = 0
        self.out_of_order_ticks = 0
        self.volume_resets = 0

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
            if key in self._recent_key_set:
                self.duplicate_ticks += 1
                return
            self._remember_key(key)

            bucket = ts.floor("1min")
            if self._bucket_start is not None and bucket < self._bucket_start:
                self.out_of_order_ticks += 1
                return
            if self._last_finalized_start is not None and bucket <= self._last_finalized_start:
                self.out_of_order_ticks += 1
                return

            if self._last_seen_ts is not None and ts.date() != self._last_seen_ts.date():
                self._last_volume_cum = None

            if self._bucket_start is not None and bucket > self._bucket_start:
                finalized.append(self._close_current_locked())
                self._start_bucket_locked(bucket, ts, ltp, volume_cum, ltq)
            elif self._bucket_start is None:
                self._start_bucket_locked(bucket, ts, ltp, volume_cum, ltq)
            else:
                self._update_current_locked(ts, ltp, volume_cum)

            self._last_seen_ts = ts if self._last_seen_ts is None or ts > self._last_seen_ts else self._last_seen_ts

        for bar in finalized:
            self._emit(bar)

    def flush_expired(self, now=None) -> int:
        """Finalize the forming bar when wall-clock time has passed its end."""
        now_ts = _to_ist_timestamp(now) if now is not None else _to_ist_timestamp(ist_now())
        finalized = None
        with self._lock:
            if self._bucket_start is None:
                return 0
            if now_ts >= self._bucket_start + pd.Timedelta(minutes=1):
                finalized = self._close_current_locked()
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
                "forming_bucket": str(self._bucket_start) if self._bucket_start is not None else "",
            }

    # ------------------------------------------------------------------
    # bucket state
    # ------------------------------------------------------------------
    def _start_bucket_locked(self, bucket: pd.Timestamp, ts: pd.Timestamp,
                             ltp: float, volume_cum, ltq=None) -> None:
        self._bucket_start = bucket
        self._bucket_first_ts = ts
        self._bucket_last_ts = ts
        self._open = self._high = self._low = self._close = float(ltp)
        self._volume = 0.0

        # First tick ever: no previous cumulative value, so use the last-traded
        # quantity for this bar's initial volume.
        if self._last_volume_cum is None and ltq is not None:
            try:
                self._volume = max(0.0, float(ltq))
            except (TypeError, ValueError):
                self._volume = 0.0
        self._apply_volume_locked(volume_cum, ts)

    def _update_current_locked(self, ts: pd.Timestamp, ltp: float, volume_cum) -> None:
        chronological = self._bucket_last_ts is None or ts >= self._bucket_last_ts
        if self._bucket_first_ts is None or ts < self._bucket_first_ts:
            self._open = float(ltp)
            self._bucket_first_ts = ts
        if chronological or ltp > self._high:
            self._high = max(float(self._high), float(ltp))
        if chronological or ltp < self._low:
            self._low = min(float(self._low), float(ltp))
        if chronological:
            self._close = float(ltp)
            self._bucket_last_ts = ts
            self._apply_volume_locked(volume_cum, ts)

    def _apply_volume_locked(self, volume_cum, ts: pd.Timestamp) -> None:
        if volume_cum is None:
            return
        try:
            vol = float(volume_cum)
        except (TypeError, ValueError):
            return
        if vol != vol:  # NaN
            return

        if self._last_volume_cum is None:
            self._last_volume_cum = vol
            return

        delta = vol - self._last_volume_cum
        if delta < 0:
            # Session reset / feed glitch: count the cumulative value once.
            self.volume_resets += 1
            self._volume += max(0.0, vol)
        else:
            self._volume += delta
        self._last_volume_cum = vol

    def _close_current_locked(self) -> Dict:
        bar = {
            "datetime": self._bucket_start,
            "open": float(self._open),
            "high": float(self._high),
            "low": float(self._low),
            "close": float(self._close),
            "volume": float(self._volume),
            "volume_quality": 1.0,
        }
        self._last_finalized_start = self._bucket_start
        self._bucket_start = None
        self._bucket_first_ts = None
        self._bucket_last_ts = None
        self._open = self._high = self._low = self._close = None
        self._volume = 0.0
        return bar

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _remember_key(self, key) -> None:
        if len(self._recent_keys) == self._recent_keys.maxlen:
            old = self._recent_keys.popleft()
            self._recent_key_set.discard(old)
        self._recent_keys.append(key)
        self._recent_key_set.add(key)

    def _emit(self, bar: Dict) -> None:
        if self._reconcile_fn is not None:
            try:
                replacement = self._reconcile_fn(bar, self._config)
                if replacement:
                    bar = replacement
            except Exception as exc:
                self._log(f"reconciliation skipped for {bar.get('datetime')}: {exc}")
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
