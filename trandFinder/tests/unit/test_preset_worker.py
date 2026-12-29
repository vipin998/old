"""Unit tests for the persistent Windows-spawn worker pool (75Seconds §4.5)."""

from __future__ import annotations

import os
from dataclasses import replace

import pandas as pd
import pytest

from tests.conftest import FakeHistoricalRepository, read_csv_no_meta

from trading_engine.candles.store import LiveBarStore
from trading_engine.execution import preset_worker as pw
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.execution.preset_runner import (
    PresetComputeResult,
    build_preset_config,
    run_preset_compute,
)
from trading_engine.execution.scan_snapshot import SnapshotManager
from trading_engine.market_data.live_repository import LiveFeedRepository
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.factory import StrategyFactory


@pytest.fixture
def worker_env(tmp_path):
    """Seeded repo + preset-10 config + frozen snapshot on disk."""
    from tests.conftest import FIXTURES

    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-12-11", end_date="2026-12-21",
        selected_timeframes=[TimeFrame.M1],
    )
    warmup = read_csv_no_meta(FIXTURES / "warmup_1m.csv")
    bars = read_csv_no_meta(FIXTURES / "bars_1m.csv")
    store = LiveBarStore(str(tmp_path), config=cfg, logger=None)
    repo = LiveFeedRepository(
        historical_repo=FakeHistoricalRepository(warmup),
        bar_store=store, config=cfg,
    )
    repo.seed_warmup(warmup, persist=False)
    for row in bars.to_dict(orient="records"):
        store.append_bar(row)

    from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides

    label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS["10"]
    preset_cfg = build_preset_config(
        cfg, "10", label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr,
        live_mode=True,
    )
    snapshot = SnapshotManager().freeze(repo, preset_cfg, live_mode=True)
    path = str(tmp_path / "snap.pkl")
    snapshot.to_pickle(path)
    return repo, preset_cfg, snapshot, path


def test_task_dict_roundtrip():
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-02")
    task = pw.PresetTask(
        preset_key="3", label="x", desc="d", p_sl=0.8, p_tp=1.2, p_rr=1.5,
        p_use_atr=True, p_high_wr=False, base_config=cfg,
        snapshot_path="s.pkl", snapshot_revision="rev-1", export_dir="e",
    )
    assert pw.PresetTask.from_dict(task.to_dict()) == task


def test_worker_loads_snapshot_once_per_revision(worker_env, tmp_path):
    _repo, cfg, snapshot, path = worker_env
    pw.worker_initializer(pw.WorkerSettings(
        snapshot_cache_enabled=True, max_cached_revisions=2,
    ))
    task = pw.PresetTask(
        preset_key="10", label="x", desc="d", p_sl=0.6, p_tp=0.9, p_rr=1.5,
        p_use_atr=True, p_high_wr=False, base_config=cfg,
        snapshot_path=path, snapshot_revision=snapshot.rev_id,
        export_dir=str(tmp_path / "exp"), live_mode=True,
    )
    first = pw._load_snapshot_for_task(task)
    second = pw._load_snapshot_for_task(task)
    assert first is second  # cached by revision
    assert snapshot.rev_id in pw._SNAPSHOT_CACHE
    pw._SNAPSHOT_CACHE.clear()
    pw._FEATURE_CACHE.clear()


def test_worker_refuses_stale_revision(worker_env, tmp_path):
    _repo, cfg, snapshot, path = worker_env
    pw.worker_initializer(pw.WorkerSettings(snapshot_cache_enabled=True))
    pw._SNAPSHOT_CACHE.clear()
    task = pw.PresetTask(
        preset_key="10", label="x", desc="d", p_sl=0.6, p_tp=0.9, p_rr=1.5,
        p_use_atr=True, p_high_wr=False, base_config=cfg,
        snapshot_path=path, snapshot_revision="stale-rev",
        export_dir=str(tmp_path / "exp"), live_mode=True,
    )
    result = pw.run_preset_worker(task.to_dict())
    assert result["error"]
    assert "revision" in result["error"]


def test_worker_snapshot_cache_eviction(worker_env, tmp_path):
    _repo, cfg, snapshot, path = worker_env
    pw.worker_initializer(pw.WorkerSettings(
        snapshot_cache_enabled=True, max_cached_revisions=1,
    ))
    # Cache two different revisions through the module directly.
    s1 = snapshot
    s2 = SnapshotManager().load_snapshot(path)  # same rev content, alias ok
    pw._SNAPSHOT_CACHE.clear()
    pw._SNAPSHOT_CACHE["rev-A"] = s1
    pw._SNAPSHOT_CACHE["rev-B"] = s2
    assert len(pw._SNAPSHOT_CACHE) == 2
    # Loading a third revision via _load_snapshot_for_task requires a real file
    task = pw.PresetTask(
        preset_key="10", label="x", desc="d", p_sl=0.6, p_tp=0.9, p_rr=1.5,
        p_use_atr=True, p_high_wr=False, base_config=cfg,
        snapshot_path=path, snapshot_revision=snapshot.rev_id,
        export_dir=str(tmp_path / "exp"), live_mode=True,
    )
    pw._SNAPSHOT_CACHE.clear()
    pw._load_snapshot_for_task(task)
    assert len(pw._SNAPSHOT_CACHE) == 1
    pw._SNAPSHOT_CACHE.clear()
    pw._FEATURE_CACHE.clear()


def test_worker_compute_matches_serial(worker_env, tmp_path):
    repo, cfg, snapshot, path = worker_env
    from trading_engine.risk.presets import RR_PRESETS

    label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS["10"]
    export_dir = str(tmp_path / "serial")
    optimizer = TimeframeOptimizer(repo, StrategyFactory())
    serial_summary, serial_top10, serial_trades = run_preset_compute(
        cfg, optimizer, export_dir, snapshot=snapshot,
    )

    pw.worker_initializer(pw.WorkerSettings(
        snapshot_cache_enabled=True, max_cached_revisions=2,
    ))
    task = pw.PresetTask(
        preset_key="10", label=label, desc=desc,
        p_sl=float(p_sl), p_tp=float(p_tp), p_rr=float(p_rr),
        p_use_atr=bool(p_use_atr), p_high_wr=bool(p_high_wr),
        base_config=cfg, snapshot_path=path, snapshot_revision=snapshot.rev_id,
        export_dir=str(tmp_path / "worker"), live_mode=True,
    )
    payload = pw.run_preset_worker(task.to_dict())
    result = PresetComputeResult.from_dict(payload)
    assert result.error == ""
    pd.testing.assert_frame_equal(result.summary_df, serial_summary, check_exact=True)
    pd.testing.assert_frame_equal(result.top10, serial_top10, check_exact=True)
    assert set(result.trades_by_tf) == set(serial_trades)
    for tf in serial_trades:
        pd.testing.assert_frame_equal(
            result.trades_by_tf[tf], serial_trades[tf], check_exact=True
        )
    pw._SNAPSHOT_CACHE.clear()
    pw._FEATURE_CACHE.clear()


def test_worker_validation_error_result(worker_env, tmp_path):
    _repo, cfg, snapshot, path = worker_env
    pw.worker_initializer(pw.WorkerSettings(snapshot_cache_enabled=False))
    bad_cfg = replace(cfg, ema_fast_period=1, ema_slow_period=1)  # schema-violating
    task = pw.PresetTask(
        preset_key="10", label="x", desc="d", p_sl=0.6, p_tp=0.9, p_rr=1.5,
        p_use_atr=True, p_high_wr=False, base_config=bad_cfg,
        snapshot_path=path, snapshot_revision=snapshot.rev_id,
        export_dir=str(tmp_path / "exp"), live_mode=True,
    )
    payload = pw.run_preset_worker(task.to_dict())
    assert "config validation errors" in payload["error"]


def test_persistent_pool_spawn_submits_task(worker_env, tmp_path):
    """Windows spawn pool: submit a small task descriptor (no DataFrames)."""
    _repo, cfg, snapshot, path = worker_env
    pool = pw.PresetWorkerPool(
        workers=1,
        initargs=(pw.WorkerSettings(
            snapshot_cache_enabled=False, max_cached_revisions=1,
        ),),
    )
    try:
        task = pw.PresetTask(
            preset_key="10", label="x", desc="d", p_sl=0.6, p_tp=0.9, p_rr=1.5,
            p_use_atr=True, p_high_wr=False, base_config=cfg,
            snapshot_path=path, snapshot_revision=snapshot.rev_id,
            export_dir=str(tmp_path / "spawn-exp"), live_mode=True,
        )
        future = pool.submit(task)
        payload = future.result(timeout=120)
        assert payload["preset_key"] == "10"
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
