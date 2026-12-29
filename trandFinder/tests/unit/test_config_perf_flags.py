"""Config surface + env plumbing for the 75Seconds performance flags."""

from __future__ import annotations

from dataclasses import replace

import pytest

from trading_engine.execution.export_policy import (
    ExportPolicyError,
    resolve_export_mode,
)
from trading_engine.market_data.live_repository import apply_live_feed_env_overrides
from trading_engine.models import BacktestConfig


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-24",
        **overrides,
    )


def test_safe_production_defaults():
    cfg = _cfg()
    assert cfg.sweep_perf_enabled is True
    assert cfg.sweep_shared_cache_enabled is True
    assert cfg.live_backtest_workers == 1
    assert cfg.parallel_preset_enabled is False
    assert cfg.parallel_worker_max == 4
    assert cfg.parallel_reserved_cpu_cores == 2
    assert cfg.parallel_reserved_ram_gb == 4.0
    assert cfg.parallel_snapshot_cache_enabled is True
    assert cfg.sweep_export_mode == "full"
    assert cfg.replay_export_mode == "full"
    assert cfg.sweep_log_profile == "verbose"


def test_env_overrides_apply(monkeypatch):
    monkeypatch.setenv("SWEEP_PERF_ENABLED", "0")
    monkeypatch.setenv("SWEEP_SHARED_CACHE_ENABLED", "0")
    monkeypatch.setenv("LIVE_BACKTEST_WORKERS", "4")
    monkeypatch.setenv("PARALLEL_PRESET_ENABLED", "1")
    monkeypatch.setenv("PARALLEL_WORKER_MAX", "6")
    monkeypatch.setenv("PARALLEL_RESERVED_CPU_CORES", "1")
    monkeypatch.setenv("PARALLEL_RESERVED_RAM_GB", "2.5")
    monkeypatch.setenv("PARALLEL_SNAPSHOT_CACHE_ENABLED", "0")
    monkeypatch.setenv("SWEEP_EXPORT_MODE", "summary")
    monkeypatch.setenv("SWEEP_LOG_PROFILE", "routine")
    cfg = apply_live_feed_env_overrides(_cfg())
    assert cfg.sweep_perf_enabled is False
    assert cfg.sweep_shared_cache_enabled is False
    assert cfg.live_backtest_workers == 4
    assert cfg.parallel_preset_enabled is True
    assert cfg.parallel_worker_max == 6
    assert cfg.parallel_reserved_cpu_cores == 1
    assert cfg.parallel_reserved_ram_gb == 2.5
    assert cfg.parallel_snapshot_cache_enabled is False
    assert cfg.sweep_export_mode == "summary"
    assert cfg.sweep_log_profile == "routine"


def test_invalid_env_values_ignored(monkeypatch):
    monkeypatch.setenv("LIVE_BACKTEST_WORKERS", "not-a-number")
    monkeypatch.setenv("PARALLEL_RESERVED_RAM_GB", "garbage")
    cfg = apply_live_feed_env_overrides(_cfg())
    assert cfg.live_backtest_workers == 1
    assert cfg.parallel_reserved_ram_gb == 4.0


def test_export_mode_resolution_order(monkeypatch):
    monkeypatch.delenv("SWEEP_EXPORT_MODE", raising=False)
    monkeypatch.delenv("REPLAY_EXPORT_MODE", raising=False)
    # config.sweep_export_mode wins over replay_export_mode
    cfg = _cfg(sweep_export_mode="summary", replay_export_mode="none")
    assert resolve_export_mode(cfg, live_mode=False) == "summary"
    # replay_export_mode used when sweep_export_mode is default full
    cfg2 = _cfg(sweep_export_mode="full", replay_export_mode="none")
    assert resolve_export_mode(cfg2, live_mode=False) == "full"
    # env wins over both
    monkeypatch.setenv("SWEEP_EXPORT_MODE", "none")
    assert resolve_export_mode(cfg, live_mode=False) == "none"


def test_none_forbidden_in_live_sessions():
    with pytest.raises(ExportPolicyError):
        resolve_export_mode(_cfg(sweep_export_mode="none"), live_mode=True)
    with pytest.raises(ExportPolicyError):
        resolve_export_mode(
            _cfg(sweep_export_mode="none", live_feed_enabled=True), live_mode=False
        )
    with pytest.raises(ExportPolicyError):
        resolve_export_mode(
            _cfg(sweep_export_mode="none", execution_mode="live_bridge"),
            live_mode=False,
        )


def test_none_allowed_offline_historical():
    cfg = _cfg(sweep_export_mode="none", data_mode="HISTORICAL", live_mode=False)
    assert resolve_export_mode(cfg, live_mode=False) == "none"


def test_unknown_mode_rejected():
    with pytest.raises(ExportPolicyError):
        resolve_export_mode(_cfg(sweep_export_mode="everything"), live_mode=False)


def test_schema_validates_perf_flags():
    from trading_engine.utils.validation import validate_config

    result = validate_config(_cfg())
    assert not result.has_errors
    bad = _cfg(sweep_export_mode="bogus")
    result = validate_config(bad)
    assert result.has_errors
    assert any(e.param == "sweep_export_mode" for e in result.errors)


def test_config_does_not_change_unrelated_defaults():
    # 75Seconds must not touch unrelated defaults.
    cfg = _cfg()
    assert cfg.stable_winner_skip_enabled is True
    assert cfg.num_workers == 4
