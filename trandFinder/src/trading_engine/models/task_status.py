"""Typed outcomes for optimizer / preset tasks.

Failed or insufficient tasks must never masquerade as valid zero-trade
results: every timeframe row and preset result carries one of these statuses
plus error metadata.
"""

from __future__ import annotations

from enum import Enum


class TaskStatus(str, Enum):
    OK = "OK"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    CONFIG_INVALID = "CONFIG_INVALID"
    EXPORT_FAILED = "EXPORT_FAILED"
    COMPUTE_FAILED = "COMPUTE_FAILED"


# Statuses that may participate in ranking / winner promotion.
RANKABLE_STATUSES = frozenset({TaskStatus.OK.value})

# Statuses that must be recorded as a failed task in the sweep manifest.
FAILED_STATUSES = frozenset({
    TaskStatus.INSUFFICIENT_DATA.value,
    TaskStatus.CONFIG_INVALID.value,
    TaskStatus.EXPORT_FAILED.value,
    TaskStatus.COMPUTE_FAILED.value,
})

# Sweep-level outcomes (not per-task).
SWEEP_STATUS_OK = "OK"
SWEEP_STATUS_PARTIAL = "PARTIAL"
SWEEP_STATUS_FAILED = "FAILED"
SWEEP_STATUS_NO_VALID_TIMEFRAME = "NO_VALID_TIMEFRAME"


def normalize_task_status(value, default: str = TaskStatus.OK.value) -> str:
    """Return a canonical status string; unknown/empty values fall back."""
    if value is None:
        return default
    raw = getattr(value, "value", value)
    text = str(raw).strip().upper()
    if not text:
        return default
    for status in TaskStatus:
        if status.value == text:
            return status.value
    if text in ("FAILED", "ERROR", "COMPUTE_ERROR"):
        return TaskStatus.COMPUTE_FAILED.value
    if text in ("SKIPPED", "INSUFFICIENT"):
        return TaskStatus.INSUFFICIENT_DATA.value
    if text in ("INVALID", "CONFIG_ERROR"):
        return TaskStatus.CONFIG_INVALID.value
    if text in ("EXPORT_ERROR",):
        return TaskStatus.EXPORT_FAILED.value
    return default


def is_rankable_status(value) -> bool:
    return normalize_task_status(value) in RANKABLE_STATUSES


def is_failed_status(value) -> bool:
    return normalize_task_status(value) in FAILED_STATUSES


def row_task_status(row, default: str = TaskStatus.OK.value) -> str:
    """Extract a typed status from a dict/Series task row.

    Comparison frames already carry a ``status`` column from the stability
    engine; those rows use ``task_status`` instead. Optimizer summary rows
    use ``status``. ``task_status`` wins when present.
    """
    if row is None:
        return normalize_task_status(default)
    try:
        getter = row.get
    except AttributeError:
        return normalize_task_status(default)
    for key in ("task_status", "status"):
        value = None
        try:
            value = getter(key)
        except Exception:
            value = None
        if value is not None:
            try:
                if value != value:  # NaN
                    continue
            except Exception:
                pass
            text = str(getattr(value, "value", value) or "").strip()
            if text:
                return normalize_task_status(value, default=default)
    return normalize_task_status(default)


def summarize_summary_statuses(summary_df) -> dict:
    """Classify an optimizer summary frame into a sweep-level outcome.

    Returns ``{"status", "ok_timeframes", "failed_timeframes",
    "insufficient_timeframes", "error_codes", "counts"}``.
    """
    result = {
        "status": SWEEP_STATUS_NO_VALID_TIMEFRAME,
        "ok_timeframes": [],
        "failed_timeframes": [],
        "insufficient_timeframes": [],
        "error_codes": [],
        "counts": {},
    }
    if summary_df is None or getattr(summary_df, "empty", True):
        return result
    counts = {s.value: 0 for s in TaskStatus}
    rows = summary_df.to_dict("records") if hasattr(summary_df, "to_dict") else list(summary_df)
    for row in rows:
        status = normalize_task_status(row.get("status") if hasattr(row, "get") else None)
        counts[status] = counts.get(status, 0) + 1
        tf = str(row.get("timeframe", "") or "") if hasattr(row, "get") else ""
        code = str(row.get("error_code", "") or "") if hasattr(row, "get") else ""
        if status == TaskStatus.OK.value:
            result["ok_timeframes"].append(tf)
        else:
            result["failed_timeframes"].append(tf)
            if status == TaskStatus.INSUFFICIENT_DATA.value:
                result["insufficient_timeframes"].append(tf)
            if code:
                result["error_codes"].append(code)
    result["counts"] = counts
    ok_n = len(result["ok_timeframes"])
    total = len(rows)
    if ok_n == 0:
        result["status"] = SWEEP_STATUS_NO_VALID_TIMEFRAME
    elif ok_n == total:
        result["status"] = SWEEP_STATUS_OK
    else:
        result["status"] = SWEEP_STATUS_PARTIAL
    return result


__all__ = [
    "TaskStatus",
    "RANKABLE_STATUSES",
    "FAILED_STATUSES",
    "SWEEP_STATUS_OK",
    "SWEEP_STATUS_PARTIAL",
    "SWEEP_STATUS_FAILED",
    "SWEEP_STATUS_NO_VALID_TIMEFRAME",
    "normalize_task_status",
    "is_rankable_status",
    "is_failed_status",
    "row_task_status",
    "summarize_summary_statuses",
]
