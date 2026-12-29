"""Latency percentile collector (Section 18).

Records measured latencies (milliseconds) per pipeline stage and reports
P50/P95/P99. Values are measured from timestamps/monotonic clocks at runtime;
no latency improvement is claimed anywhere without these samples.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Deque, Dict, Iterable, List, Optional


def _percentile(sorted_values: List[float], pct: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (float(pct) / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


class LatencyMonitor:
    """Thread-safe bounded per-stage latency reservoir."""

    STAGES = (
        "tick_ingest_to_recv_ms",
        "tick_recv_to_builder_ms",
        "bar_build_ms",
        "decision_ms",
        "order_route_ms",
    )

    def __init__(self, max_samples: int = 10000):
        self._max_samples = max(100, int(max_samples or 10000))
        self._lock = threading.RLock()
        self._samples: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._max_samples)
        )
        self.totals: Dict[str, int] = defaultdict(int)

    def record(self, stage: str, value_ms: Optional[float]) -> None:
        if value_ms is None:
            return
        try:
            val = float(value_ms)
        except (TypeError, ValueError):
            return
        if val != val:  # NaN
            return
        with self._lock:
            self._samples[str(stage)].append(val)
            self.totals[str(stage)] += 1

    def add_sample(self, stage: str, value_ms: Optional[float]) -> None:
        self.record(stage, value_ms)

    @contextmanager
    def timer(self, stage: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - started) * 1000.0)

    def percentiles(self, stage: str) -> Dict[str, Optional[float]]:
        with self._lock:
            values = sorted(self._samples.get(stage, ()))
            total = self.totals.get(stage, 0)
        if not values:
            return {
                "count": total, "samples": 0, "p50": None, "p95": None,
                "p99": None, "min": None, "max": None, "mean": None,
            }
        return {
            "count": total,
            "samples": len(values),
            "p50": _percentile(values, 50),
            "p95": _percentile(values, 95),
            "p99": _percentile(values, 99),
            "min": float(values[0]),
            "max": float(values[-1]),
            "mean": float(sum(values) / len(values)),
        }

    def snapshot(self, stages: Optional[Iterable[str]] = None) -> Dict[str, Dict]:
        names = list(stages) if stages is not None else sorted(
            set(self._samples.keys()) | set(self.totals.keys())
        )
        return {name: self.percentiles(name) for name in names}

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self.totals.clear()
