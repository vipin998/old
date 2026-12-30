"""Scan-scoped shared feature cache (75Seconds.md §4.3, P1).

A ``FeatureCache`` is owned by one scan iteration and shared across every
preset and every gradual stage of that scan. Entries are immutable copies;
hit paths copy into the caller's frame so a preset can never mutate values
seen by another preset. Bounded LRU (entry cap) keeps memory flat across a
full live session. When a scan ends the cache is simply dropped, so no
stale result can survive into the next trigger.

The cache is reached through a contextvar (:func:`feature_cache_scope` /
:func:`current_feature_cache`) so ``IndicatorEngine`` and the strategy
pipeline need no signature changes. Direct calls without an active scope
fall back to the legacy ``LIVE_INDICATOR_CACHE=1`` behavior untouched.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import threading
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)

_current_cache: ContextVar[Optional["FeatureCache"]] = ContextVar(
    "feature_cache", default=None
)

# Bump when the cached value layout or key derivation changes.
_CACHE_VERSION = "v1"

_INDICATOR_COLUMNS_CLASSIC = (
    "ema_fast",
    "ema_slow",
    "ema_fast_slope_deg",
    "ema_slow_slope_deg",
    "atr",
)


def current_feature_cache() -> Optional["FeatureCache"]:
    return _current_cache.get()


@contextlib.contextmanager
def feature_cache_scope(cache: Optional["FeatureCache"]) -> Iterator[
    Optional["FeatureCache"]
]:
    token = _current_cache.set(cache)
    try:
        yield cache
    finally:
        _current_cache.reset(token)


def _frame_token(df: pd.DataFrame) -> str:
    """Compact identity of the OHLCV payload (same spirit as the legacy
    ``LIVE_INDICATOR_CACHE`` md5 key, extended to the full OHLCV set)."""
    payload = []
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            payload.append(df[col].to_numpy(dtype="float64").tobytes())
    digest = hashlib.md5(b"".join(payload)).hexdigest()  # noqa: S324 (identity only)
    return f"{len(df)}|{digest}"


def indicator_cache_key(
    frame: pd.DataFrame,
    tf_name: str,
    fast: int,
    slow: int,
    atr_period: int,
    config,
    *,
    snapshot_token: str = "",
) -> Tuple:
    """Complete cache key for the indicator stage.

    Every configuration value the indicator path reads is part of the key;
    changing any of them (or the input frame identity / snapshot revision)
    forces a recompute. ``snapshot_token`` is the scan's revision id when a
    snapshot is active ("" otherwise - the frame token then carries the
    identity).
    """
    dag = bool(getattr(config, "indicator_dag_mode", False))
    key = (
        _CACHE_VERSION,
        "indicators",
        snapshot_token or _frame_token(frame),
        str(tf_name),
        int(fast),
        int(slow),
        int(atr_period),
        bool(getattr(config, "ema_adjust_true", False)),
        bool(getattr(config, "ema_seed_first_valid", True)),
        bool(dag),
        bool(getattr(config, "indicator_dependency_validation", True)),
        bool(getattr(config, "indicator_freshness_check", True)),
        bool(getattr(config, "nan_guard_enabled", True)),
        int(getattr(config, "nan_guard_ffill_limit", 5) or 0),
        getattr(config, "atr_period_override", None),
        bool(getattr(config, "atr_use_time_window", True)),
        int(getattr(config, "atr_time_window_minutes", 60) or 60),
        str(getattr(getattr(config, "timeframe", None), "value", "") or ""),
        # Candle-angle derived columns are cached alongside the indicators;
        # every configuration value their computation reads must be part of
        # the key or a cached payload could serve a different configuration.
        bool(getattr(config, "candle_angle_enabled", True)),
        float(getattr(config, "candle_angle_min_atr", 0.0) or 0.0),
        float(getattr(config, "candle_angle_min_body_atr", 0.0) or 0.0),
        float(getattr(config, "candle_angle_atr_outlier_mult", 0.0) or 0.0),
    )
    return key


class FeatureCache:
    """Bounded, scan-scoped cache of immutable feature results."""

    def __init__(self, max_entries: int = 256, enabled: bool = True):
        self.enabled = bool(enabled)
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._store: Dict[Any, Dict[str, np.ndarray]] = {}
        self.hits = 0
        self.misses = 0
        self.rows_served = 0
        self.bytes_served = 0

    # ------------------------------------------------------------------
    # core
    # ------------------------------------------------------------------
    def get(self, key) -> Optional[Dict[str, np.ndarray]]:
        if not self.enabled:
            return None
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            # Copy on read: callers can never mutate cached storage.
            out = {}
            for col, arr in entry.items():
                copy = np.array(arr, copy=True)
                out[col] = copy
                self.rows_served += int(copy.shape[0] if copy.ndim else 1)
                self.bytes_served += int(copy.nbytes)
            # LRU touch: move to the end.
            del self._store[key]
            self._store[key] = entry
            return out

    def set(self, key, columns: Dict[str, np.ndarray]) -> None:
        if not self.enabled:
            return
        with self._lock:
            stored = {}
            for col, arr in columns.items():
                stored[col] = np.array(arr, copy=True)
            self._store[key] = stored
            while len(self._store) > self.max_entries:
                oldest = next(iter(self._store))
                self._store.pop(oldest, None)

    def get_or_compute(self, key, compute_fn):
        """Hit path returns cached columns; miss path runs ``compute_fn()``
        (returning a ``{column: array-like}`` dict), stores and returns it."""
        hit = self.get(key)
        if hit is not None:
            return hit, True
        result = compute_fn()
        columns = {
            col: np.asarray(result[col], dtype=result[col].dtype)
            if hasattr(result[col], "dtype")
            else np.asarray(result[col])
            for col in result
        }
        self.set(key, columns)
        return {
            col: np.array(arr, copy=True) for col, arr in columns.items()
        }, False

    # ------------------------------------------------------------------
    # counters
    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "rows_served": self.rows_served,
                "bytes_served": self.bytes_served,
            }

    def report_to(self, collector) -> None:
        """Push hit/miss counters into a ``SweepPerfCollector``."""
        if collector is None:
            return
        stats = self.stats()
        collector.add_counter("cache_hits", stats["hits"])
        collector.add_counter("cache_misses", stats["misses"])
        collector.add_counter("cache_rows_served", stats["rows_served"])
        collector.add_counter("cache_bytes_served", stats["bytes_served"])


def assign_indicator_columns(df: pd.DataFrame, columns: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Assign cached indicator arrays into ``df`` (fresh copies)."""
    for col in _INDICATOR_COLUMNS_CLASSIC:
        if col in columns:
            df[col] = pd.Series(columns[col], index=df.index)
    return df


def snapshot_token_for(frame: pd.DataFrame, snapshot=None) -> str:
    """Revision token for keying when a snapshot is active, else ''."""
    if snapshot is not None:
        return str(getattr(snapshot, "rev_id", "") or "")
    return ""
