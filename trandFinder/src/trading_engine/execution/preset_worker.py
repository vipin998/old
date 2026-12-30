"""Persistent Windows-spawn worker pool for parallel preset backtests.

75Seconds.md §4.5.2 / §4.5.3: worker functions are top-level importable
(Windows spawn re-imports this module), tasks carry only a small descriptor
(no DataFrames), each worker loads the frozen snapshot once per
``snapshot_revision`` and caches it locally, and results come back as a
compact DTO. Workers never open broker/feed sessions, never touch the
LiveBarStore/LiveFeedRepository, and never write execution state, the ledger,
option-bridge files or shared log files.

Fallback: any pool creation failure, worker crash or resource admission
failure falls back to serial execution in the caller (see
``PresetSweepMixin``).
"""

from __future__ import annotations

import atexit
import logging
import multiprocessing
import os
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Optional

import pandas as pd

from trading_engine.execution.feature_cache import FeatureCache, feature_cache_scope
from trading_engine.execution.preset_runner import (
    PresetComputeResult,
    build_preset_config,
    run_preset_compute,
)
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.execution.scan_snapshot import MarketDataSnapshot, SnapshotRepository
from trading_engine.monitoring.sweep_perf import SweepPerfCollector
from trading_engine.strategies.factory import StrategyFactory
from trading_engine.models.task_status import TaskStatus
from trading_engine.storage.session import ExportWriteError
from trading_engine.utils.validation import ValidationIssue, validate_config

_worker_log = logging.getLogger(__name__)


def _worker_traceback_id() -> str:
    return os.urandom(4).hex()


def _worker_error_status(exc) -> tuple:
    """Return (TaskStatus string, error_code) for a worker failure."""
    text = str(exc)
    low = text.lower()
    if isinstance(exc, ExportWriteError):
        return TaskStatus.EXPORT_FAILED.value, "EXPORT_FAILED"
    if "[nan-guard] insufficient data" in low or "insufficient data" in low:
        return TaskStatus.INSUFFICIENT_DATA.value, "INSUFFICIENT_DATA"
    if isinstance(exc, ValueError) and any(
        token in low
        for token in ("invalid preset", "config invalid", "trailing", "trail_after")
    ):
        return TaskStatus.CONFIG_INVALID.value, "CONFIG_INVALID"
    return TaskStatus.COMPUTE_FAILED.value, "COMPUTE_FAILED"

# ---------------------------------------------------------------------------
# worker-side state (per-process)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WorkerSettings:
    snapshot_cache_root: str = ""
    snapshot_cache_enabled: bool = True
    max_cached_revisions: int = 2
    export_mode: str = "full"


@dataclass(frozen=True)
class PresetTask:
    """Small task descriptor; the snapshot resolves worker-side by revision."""

    preset_key: str
    label: str
    desc: str
    p_sl: float
    p_tp: float
    p_rr: float
    p_use_atr: bool
    p_high_wr: bool
    base_config: object            # BacktestConfig (frozen, picklable)
    snapshot_path: str
    snapshot_revision: str
    export_dir: str
    live_mode: bool = False
    export_signals: bool = True
    export_trades: bool = True
    shared_cache_enabled: bool = True
    perf_enabled: bool = True

    def to_dict(self) -> dict:
        return {
            "preset_key": self.preset_key,
            "label": self.label,
            "desc": self.desc,
            "p_sl": self.p_sl,
            "p_tp": self.p_tp,
            "p_rr": self.p_rr,
            "p_use_atr": self.p_use_atr,
            "p_high_wr": self.p_high_wr,
            "base_config": self.base_config,
            "snapshot_path": self.snapshot_path,
            "snapshot_revision": self.snapshot_revision,
            "export_dir": self.export_dir,
            "live_mode": self.live_mode,
            "export_signals": self.export_signals,
            "export_trades": self.export_trades,
            "shared_cache_enabled": self.shared_cache_enabled,
            "perf_enabled": self.perf_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PresetTask":
        return cls(**data)


_WORKER_SETTINGS: WorkerSettings = WorkerSettings()
_SNAPSHOT_CACHE: Dict[str, MarketDataSnapshot] = {}
_FEATURE_CACHE: Dict[str, FeatureCache] = {}


def worker_initializer(settings: WorkerSettings) -> None:
    """ProcessPoolExecutor initializer: receive pickleable settings only."""
    global _WORKER_SETTINGS
    _WORKER_SETTINGS = settings


def _load_snapshot_for_task(task: PresetTask) -> MarketDataSnapshot:
    """Load once per revision; refuse stale revisions; evict older ones."""
    settings = _WORKER_SETTINGS
    cached = _SNAPSHOT_CACHE.get(task.snapshot_revision)
    if cached is not None:
        if cached.rev_id != task.snapshot_revision:
            raise ValueError(
                f"[snapshot] cached revision {cached.rev_id!r} != requested "
                f"{task.snapshot_revision!r} (stale worker cache)"
            )
        return cached

    if not task.snapshot_path or not os.path.isfile(task.snapshot_path):
        raise ValueError(
            f"[snapshot] snapshot file missing for revision "
            f"{task.snapshot_revision!r}: {task.snapshot_path!r}"
        )
    snapshot = MarketDataSnapshot.load_snapshot(task.snapshot_path)
    if snapshot.rev_id != task.snapshot_revision:
        raise ValueError(
            f"[snapshot] loaded revision {snapshot.rev_id!r} != requested "
            f"{task.snapshot_revision!r}"
        )
    if settings.snapshot_cache_enabled:
        _SNAPSHOT_CACHE[task.snapshot_revision] = snapshot
        max_revisions = max(1, int(settings.max_cached_revisions))
        while len(_SNAPSHOT_CACHE) > max_revisions:
            oldest = next(iter(_SNAPSHOT_CACHE))
            _SNAPSHOT_CACHE.pop(oldest, None)
            _FEATURE_CACHE.pop(oldest, None)
    return snapshot


def _feature_cache_for_task(task: PresetTask) -> FeatureCache:
    cache = _FEATURE_CACHE.get(task.snapshot_revision)
    if cache is None:
        cache = FeatureCache(max_entries=256, enabled=task.shared_cache_enabled)
        _FEATURE_CACHE[task.snapshot_revision] = cache
        while len(_FEATURE_CACHE) > max(1, int(_WORKER_SETTINGS.max_cached_revisions)):
            oldest = next(iter(_FEATURE_CACHE))
            if oldest == task.snapshot_revision:
                break
            _FEATURE_CACHE.pop(oldest, None)
    return cache


def _structural_config_errors(cfg) -> list:
    """Fallback structural config checks for the worker.

    config/schema.json is the canonical validation source, but it is loaded
    through cached_json which silently yields {} when the file cannot be
    parsed (e.g. trailing NUL padding after a partial write). Keep the worker
    honest even then: schema-violating configs must produce the
    "config validation errors" result instead of a doomed compute. Mirrors
    the ema period bounds and the fast < slow cross-parameter rule.
    """
    errors = []
    fast = int(getattr(cfg, "ema_fast_period", 0) or 0)
    slow = int(getattr(cfg, "ema_slow_period", 0) or 0)
    if fast and fast < 2:
        errors.append(ValidationIssue(
            "error", "ema_fast_period",
            f"'ema_fast_period' value {fast} is below minimum 2"))
    if slow and slow < 3:
        errors.append(ValidationIssue(
            "error", "ema_slow_period",
            f"'ema_slow_period' value {slow} is below minimum 3"))
    if fast and slow and fast >= slow:
        errors.append(ValidationIssue(
            "error", "ema_fast_lt_ema_slow",
            f"Fast EMA period ({fast}) must be less than Slow EMA period ({slow})"))
    return errors


def run_preset_worker(task_dict: dict) -> dict:
    """Top-level worker entry point (Windows-spawn importable)."""
    task = PresetTask.from_dict(task_dict)
    perf = SweepPerfCollector(enabled=bool(task.perf_enabled))

    try:
        snapshot = _load_snapshot_for_task(task)
    except Exception as exc:  # noqa: BLE001 - worker boundary
        return PresetComputeResult(
            preset_key=task.preset_key, label=task.label, error=str(exc),
            status=TaskStatus.COMPUTE_FAILED.value,
            error_code="SNAPSHOT_LOAD_FAILED",
            traceback_id=_worker_traceback_id(),
        ).to_dict()

    try:
        cfg = build_preset_config(
            task.base_config, task.preset_key, task.label, task.desc,
            task.p_sl, task.p_tp, task.p_rr, task.p_use_atr, task.p_high_wr,
            live_mode=task.live_mode,
        )
    except Exception as exc:  # noqa: BLE001 - worker boundary (invalid config)
        return PresetComputeResult(
            preset_key=task.preset_key, label=task.label, error=str(exc),
            status=TaskStatus.CONFIG_INVALID.value,
            error_code="CONFIG_INVALID",
            traceback_id=_worker_traceback_id(),
        ).to_dict()

    validation = validate_config(cfg)
    if not validation.has_errors:
        validation.errors.extend(_structural_config_errors(cfg))
    if validation.has_errors:
        details = "; ".join(
            f"[{e.param}] {e.message}" for e in validation.errors[:10]
        )
        return PresetComputeResult(
            preset_key=task.preset_key,
            label=task.label,
            error=f"config validation errors ({len(validation.errors)}): {details}",
            status=TaskStatus.CONFIG_INVALID.value,
            error_code="CONFIG_INVALID",
            traceback_id=_worker_traceback_id(),
        ).to_dict()

    optimizer = TimeframeOptimizer(SnapshotRepository(snapshot), StrategyFactory())
    feature_cache = _feature_cache_for_task(task)
    try:
        with feature_cache_scope(feature_cache):
            summary_df, top10, trades_by_tf = run_preset_compute(
                cfg,
                optimizer,
                task.export_dir,
                export_signals=task.export_signals,
                export_trades=task.export_trades,
                snapshot=snapshot,
                feature_cache=feature_cache,
                perf=perf,
                export_mode=_WORKER_SETTINGS.export_mode,
            )
    except Exception as exc:  # noqa: BLE001 - worker boundary
        status, code = _worker_error_status(exc)
        return PresetComputeResult(
            preset_key=task.preset_key, label=task.label, error=str(exc),
            status=status, error_code=code,
            traceback_id=_worker_traceback_id(),
        ).to_dict()

    timings = perf.summary()
    return PresetComputeResult(
        preset_key=task.preset_key,
        label=task.label,
        summary_df=summary_df,
        top10=top10,
        trades_by_tf=trades_by_tf,
        timings=timings,
    ).to_dict()


# ---------------------------------------------------------------------------
# persistent pool (created once per session, reused across scans)
# ---------------------------------------------------------------------------
_ACTIVE_POOLS = set()


def _close_all_pools() -> None:
    for pool in list(_ACTIVE_POOLS):
        try:
            pool.shutdown(wait=False)
        except Exception:  # noqa: BLE001
            pass
    _ACTIVE_POOLS.clear()


_atexit_registered = False


class PresetWorkerPool:
    """Windows-safe persistent ProcessPoolExecutor wrapper."""

    def __init__(
        self,
        workers: int = 2,
        initializer=worker_initializer,
        initargs: tuple = (),
        mp_context: str = "spawn",
    ):
        self.workers = max(1, int(workers))
        self.executor = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=multiprocessing.get_context(mp_context),
            initializer=initializer,
            initargs=initargs,
        )
        self._closed = False

        global _atexit_registered
        if not _atexit_registered:
            atexit.register(_close_all_pools)
            _atexit_registered = True
        _ACTIVE_POOLS.add(self)

    def submit(self, task: PresetTask) -> Future:
        return self.executor.submit(run_preset_worker, task.to_dict())

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.executor.shutdown(wait=wait, cancel_futures=cancel_futures)
        finally:
            _ACTIVE_POOLS.discard(self)

    def __enter__(self) -> "PresetWorkerPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(wait=True, cancel_futures=True)
