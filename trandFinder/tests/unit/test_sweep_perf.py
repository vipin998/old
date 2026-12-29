"""Unit tests for the P0 stage timer / per-scan perf collector."""

from __future__ import annotations

import json
import time

from trading_engine.monitoring.sweep_perf import (
    SweepPerfCollector,
    current_perf_collector,
    perf_scope,
)


def test_disabled_collector_is_zero_overhead():
    collector = SweepPerfCollector(enabled=False)
    with collector.stage("anything"):
        pass
    assert collector.stage_totals() == {}
    assert collector.summary()["scan_duration_ms"] >= 0


def test_stage_timer_records_milliseconds():
    collector = SweepPerfCollector(enabled=True)
    with collector.stage("freeze"):
        time.sleep(0.01)
    totals = collector.stage_totals()
    assert totals["freeze"] > 0


def test_required_metric_names_present():
    collector = SweepPerfCollector(enabled=True)
    summary = collector.summary()
    for name in (
        "scan_duration_ms", "worker_startup_ms", "snapshot_load_ms",
        "serialization_ms", "preset_compute_ms", "result_collection_ms",
        "peak_memory_mb", "cpu_utilization_pct", "trigger_coalesced",
        "execution_state_publish_latency_ms",
    ):
        assert name in summary, name


def test_preset_compute_aggregation():
    collector = SweepPerfCollector(enabled=True)
    collector.add_stage("preset:1:optimize", 10.0)
    collector.add_stage("preset:1:postprocess", 5.0)
    collector.add_stage("preset:3:optimize", 20.0)
    assert collector.preset_compute_ms() == pytest.approx(30.0)


def test_counters_and_metadata():
    collector = SweepPerfCollector(enabled=True)
    collector.add_counter("cache_hits", 2)
    collector.add_counter("cache_misses", 3)
    collector.set_metric("trigger_coalesced", True)
    summary = collector.summary()
    assert summary["cache_hits"] == 2
    assert summary["cache_misses"] == 3
    assert summary["trigger_coalesced"] is True


def test_contextvar_scope():
    collector = SweepPerfCollector(enabled=True)
    assert current_perf_collector() is None
    with perf_scope(collector):
        assert current_perf_collector() is collector
    assert current_perf_collector() is None


def test_merge_worker_metrics():
    parent = SweepPerfCollector(enabled=True)
    parent.merge_worker({"stages": {"tf:1min:signals": 12.5}, "counters": {"cache_hits": 4}})
    summary = parent.summary()
    assert summary["cache_hits"] == 4
    assert "worker:tf:1min:signals" in summary["stages"]


def test_report_writer(tmp_path):
    collector = SweepPerfCollector(enabled=True)
    collector.add_stage("preset:1:optimize", 7.0)
    json_path = tmp_path / "perf_scan_1.json"
    csv_path = tmp_path / "perf_session.csv"
    collector.write_report(str(json_path), csv_path=str(csv_path))
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["preset_compute_ms"] == pytest.approx(7.0)
    assert csv_path.exists()


def test_disabled_report_writer_writes_nothing(tmp_path):
    collector = SweepPerfCollector(enabled=False)
    json_path = tmp_path / "nope.json"
    collector.write_report(str(json_path))
    assert not json_path.exists()


import pytest  # noqa: E402  (kept at bottom for readability)
