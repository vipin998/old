"""Low-overhead stage-level performance profiling for the live/replay sweep.

Implements 75Seconds.md §4.1 (P0): a config/env-gated stage timer
(``SWEEP_PERF_ENABLED``) that measures the scan pipeline without touching
the hot tick path. One compact ``[PERF]`` INFO summary is emitted per scan,
plus an optional JSON/CSV report under the session directory.

Timer discipline:

* ``StageTimer`` wraps scan/iteration work only - never per-tick work.
* A disabled collector returns a no-op timer whose overhead is a single
  attribute check; ``SweepPerfCollector.disabled()`` is the shared no-op.
* Worker processes build their own collector and merge their summary dict
  into the parent's report (no shared log files, no cross-process state).

Required metric names (75Seconds.md §4.1 / §4.5.4):

``scan_duration_ms``, ``worker_startup_ms``, ``snapshot_load_ms``,
``serialization_ms``, ``preset_compute_ms``, ``result_collection_ms``,
``peak_memory_mb``, CPU utilization, ``trigger_coalesced``,
``execution_state_publish_latency_ms``.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import threading
import time
from contextvars import ContextVar
from typing import Dict, Iterator, List, Optional

_perf_log = logging.getLogger(__name__)

# Context-var access so strategies/optimizer/worker code can report
# sub-stage durations without signature changes.
_current_collector: ContextVar[Optional["SweepPerfCollector"]] = ContextVar(
    "sweep_perf_collector", default=None
)


def current_perf_collector() -> Optional["SweepPerfCollector"]:
    """The collector active in this thread/context, or None when disabled."""
    return _current_collector.get()


@contextlib.contextmanager
def perf_scope(collector: Optional["SweepPerfCollector"]) -> Iterator[
    Optional["SweepPerfCollector"]
]:
    """Run ``body`` with ``collector`` visible via :func:`current_perf_collector`."""
    token = _current_collector.set(collector)
    try:
        yield collector
    finally:
        _current_collector.reset(token)


class StageTimer:
    """Context manager measuring one stage; result stored on the collector."""

    __slots__ = ("_collector", "_name", "_start", "_done")

    def __init__(self, collector: Optional["SweepPerfCollector"], name: str):
        self._collector = collector
        self._name = name
        self._start = 0.0
        self._done = False

    def __enter__(self) -> "StageTimer":
        if self._collector is not None and self._collector.enabled:
            self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._collector is not None and self._collector.enabled and not self._done:
            self._done = True
            self._collector.add_stage(self._name, (time.perf_counter() - self._start) * 1000.0)
        return None


class _NullTimer:
    """Zero-cost stand-in when profiling is disabled."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _peak_memory_mb() -> float:
    """Best-effort peak RSS (MB) without a mandatory dependency."""
    try:
        import psutil  # type: ignore

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _cpu_utilization_pct() -> float:
    """Best-effort instantaneous CPU utilization (percent), 0 when unknown."""
    try:
        import psutil  # type: ignore

        return float(psutil.cpu_percent(interval=None))
    except Exception:
        return 0.0


class SweepPerfCollector:
    """Accumulates per-scan stage timings, counters and live metadata."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._stages: List[Dict[str, object]] = []  # {name, ms, count}
        self._counters: Dict[str, float] = {}
        self._metadata: Dict[str, object] = {}
        self.started_monotonic = time.monotonic()
        self.started_wall = time.time()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def disabled(cls) -> "SweepPerfCollector":
        return cls(enabled=False)

    # ------------------------------------------------------------------
    # timers / stages
    # ------------------------------------------------------------------
    def stage(self, name: str) -> object:
        if not self.enabled:
            return _NullTimer()
        return StageTimer(self, name)

    def add_stage(self, name: str, ms: float, count: int = 1) -> None:
        with self._lock:
            self._stages.append({"name": name, "ms": float(ms), "count": int(count)})

    def record_ms(self, name: str, ms: float) -> None:
        if self.enabled:
            self.add_stage(name, float(ms))

    # ------------------------------------------------------------------
    # counters / metadata
    # ------------------------------------------------------------------
    def add_counter(self, name: str, delta: float = 1.0) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + float(delta)

    def set_metric(self, name: str, value: object) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._metadata[name] = value

    def get_metric(self, name: str, default=None):
        with self._lock:
            return self._metadata.get(name, default)

    # ------------------------------------------------------------------
    # aggregation
    # ------------------------------------------------------------------
    def stage_totals(self) -> Dict[str, float]:
        totals: Dict[str, float] = {}
        with self._lock:
            for entry in self._stages:
                totals[entry["name"]] = totals.get(entry["name"], 0.0) + float(
                    entry["ms"]
                )
        return totals

    def preset_compute_ms(self) -> float:
        """Total preset compute time: sum of optimize stages per preset."""
        totals = self.stage_totals()
        return sum(
            ms for name, ms in totals.items()
            if name.startswith("preset:") and name.endswith(":optimize")
        )

    def scan_duration_ms(self) -> float:
        return (time.monotonic() - self.started_monotonic) * 1000.0

    def summary(self) -> Dict[str, object]:
        """Normalized summary dict with the required 75Seconds metric names."""
        totals = self.stage_totals()
        with self._lock:
            counters = dict(self._counters)
            metadata = dict(self._metadata)

        summary: Dict[str, object] = {
            "scan_duration_ms": round(self.scan_duration_ms(), 3),
            "worker_startup_ms": round(totals.get("worker_startup", 0.0), 3),
            "snapshot_load_ms": round(
                totals.get("snapshot_freeze", 0.0) + totals.get("snapshot_load", 0.0), 3
            ),
            "serialization_ms": round(
                totals.get("snapshot_serialize", 0.0)
                + totals.get("task_serialize", 0.0)
                + totals.get("result_deserialize", 0.0),
                3,
            ),
            "preset_compute_ms": round(self.preset_compute_ms(), 3),
            "result_collection_ms": round(
                totals.get("result_collection", 0.0)
                + totals.get("sweep_finalize", 0.0),
                3,
            ),
            "peak_memory_mb": round(_peak_memory_mb(), 3),
            "cpu_utilization_pct": round(_cpu_utilization_pct(), 2),
            "trigger_coalesced": bool(metadata.get("trigger_coalesced", False)),
            "trigger_interval_sec": float(metadata.get("trigger_interval_sec", 0.0)),
            "execution_state_publish_latency_ms": round(
                float(metadata.get("execution_state_publish_latency_ms", 0.0)), 3
            ),
            "stages": {name: round(ms, 3) for name, ms in sorted(totals.items())},
            "cache_hits": int(counters.get("cache_hits", 0)),
            "cache_misses": int(counters.get("cache_misses", 0)),
            "cache_rows_served": int(counters.get("cache_rows_served", 0)),
            "cache_bytes_served": int(counters.get("cache_bytes_served", 0)),
            "data_revision": str(metadata.get("data_revision", "")),
            "effective_workers": int(metadata.get("effective_workers", 1)),
            "implementation": str(
                metadata.get("implementation", "serial")
            ),
            "cold_start": bool(metadata.get("cold_start", True)),
            "export_files_written": int(counters.get("export_files_written", 0)),
            "export_bytes_written": int(counters.get("export_bytes_written", 0)),
        }
        for key, value in metadata.items():
            summary.setdefault(key, value)
        return summary

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------
    def log_summary(self, scan_tag: str = "", logger=None) -> None:
        if not self.enabled:
            return
        summary = self.summary()
        log = logger or _perf_log
        log.info(
            "[PERF] scan=%s duration_ms=%.1f preset_ms=%.1f snapshot_ms=%.1f "
            "workers=%s impl=%s coalesced=%s publish_ms=%.1f cache_hits=%d "
            "cache_misses=%d",
            scan_tag,
            summary["scan_duration_ms"],
            summary["preset_compute_ms"],
            summary["snapshot_load_ms"],
            summary["effective_workers"],
            summary["implementation"],
            summary["trigger_coalesced"],
            summary["execution_state_publish_latency_ms"],
            summary["cache_hits"],
            summary["cache_misses"],
        )

    def write_report(self, json_path: str, csv_path: Optional[str] = None) -> None:
        """Persist the summary dict as JSON (and optionally CSV)."""
        if not self.enabled:
            return
        summary = self.summary()
        parent = os.path.dirname(json_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True, default=str)
        if csv_path:
            row = {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}
            if parent:
                os.makedirs(parent, exist_ok=True)
            new_file = not os.path.isfile(csv_path)
            with open(csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=sorted(row.keys()))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)

    # ------------------------------------------------------------------
    # merging (worker -> parent)
    # ------------------------------------------------------------------
    def merge_worker(self, worker_summary: Dict[str, object]) -> None:
        if not self.enabled or not worker_summary:
            return
        for name, ms in (worker_summary.get("stages") or {}).items():
            try:
                self.add_stage(f"worker:{name}", float(ms))
            except (TypeError, ValueError):
                continue
        counters = worker_summary.get("counters") or {}
        for name, delta in counters.items():
            try:
                self.add_counter(name, float(delta))
            except (TypeError, ValueError):
                continue


def perf_enabled(config) -> bool:
    """Resolve SWEEP_PERF_ENABLED for a config (env wins)."""
    raw = os.getenv("SWEEP_PERF_ENABLED", None)
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(getattr(config, "sweep_perf_enabled", True))


def patch_scan_report(json_path: str, updates: Dict[str, object]) -> None:
    """Best-effort merge of late metadata (e.g. trigger coalescing, publish
    latency) into an already-written per-scan perf report."""
    try:
        if not os.path.isfile(json_path):
            return
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.update(updates)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, default=str)
    except Exception:
        pass
