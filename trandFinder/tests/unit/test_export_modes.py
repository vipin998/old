"""Unit tests for export modes (75Seconds §4.4) and resource guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_engine.execution.export_policy import ExportPolicy, resolve_export_mode
from trading_engine.execution.system_resources import (
    admit_parallel,
    effective_worker_count,
)
from trading_engine.models import BacktestConfig


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-24",
        **overrides,
    )


# ---------------------------------------------------------------------------
# export policy decisions
# ---------------------------------------------------------------------------
def test_full_mode_writes_everything():
    policy = ExportPolicy("full", essential_presets={"3"})
    assert policy.wants_per_tf_csv("1") is True
    assert policy.wants_per_tf_csv(None) is True


def test_summary_mode_writes_only_essential_presets():
    policy = ExportPolicy("summary", essential_presets={"3", "7"})
    assert policy.wants_per_tf_csv("3") is True
    assert policy.wants_per_tf_csv("7") is True
    assert policy.wants_per_tf_csv("1") is False
    # single/gradual: essential filter skipped -> everything essential
    single = ExportPolicy("summary", skip_essential_filter=True)
    assert single.wants_per_tf_csv("1") is True


def test_none_mode_writes_no_per_tf_csv():
    policy = ExportPolicy("none")
    assert policy.wants_per_tf_csv("3") is False
    assert policy.wants_per_tf_csv(None) is False


def test_resolve_export_mode_summary_for_replay():
    cfg = _cfg(sweep_export_mode="summary", data_mode="HISTORICAL")
    assert resolve_export_mode(cfg, live_mode=False) == "summary"


def test_write_counter_report():
    from trading_engine.monitoring.sweep_perf import SweepPerfCollector

    collector = SweepPerfCollector(enabled=True)
    policy = ExportPolicy("full")
    policy.record_write("a.csv", 10)
    policy.record_write("b.csv", 20)
    policy.report_to(collector)
    summary = collector.summary()
    assert summary["export_files_written"] == 2


# ---------------------------------------------------------------------------
# resource guards
# ---------------------------------------------------------------------------
def test_effective_worker_count_caps():
    assert effective_worker_count(8, 4, 2, cpu_count=8) == 4
    assert effective_worker_count(2, 4, 6, cpu_count=8) == 2
    assert effective_worker_count(4, 4, 7, cpu_count=8) == 1
    assert effective_worker_count(1, 4, 2, cpu_count=8) == 1


def test_admit_parallel_serial_by_default():
    ok, effective, reason = admit_parallel(1, 4, 2, 4.0)
    assert ok is False
    assert effective == 1
    assert "serial" in reason


def test_admit_parallel_insufficient_cpu():
    from trading_engine.execution.system_resources import logical_cpu_count

    cpus = logical_cpu_count()
    ok, effective, reason = admit_parallel(4, 4, cpus + 2, 4.0)
    assert ok is False
    assert effective == 1
    assert "CPU" in reason


def test_admit_parallel_success():
    ok, effective, reason = admit_parallel(4, 4, 2, 0.0)
    assert ok is True
    assert 1 < effective <= 4
