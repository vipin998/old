"""Unit tests for the routine logging profile (75Seconds §4.4)."""

from __future__ import annotations

import logging

from trading_engine.monitoring.logging_config import (
    apply_routine_logging_profile,
    parse_logging_config,
    sweep_log_profile_name,
)


def _config() -> "logging_config.LoggingConfig":  # type: ignore[name-defined]
    return parse_logging_config(
        {
            "enabled": True,
            "default_level": "INFO",
            "modules": {
                "trading_engine.strategies": "DEBUG",
                "trading_engine.execution": "DEBUG",
                "trading_engine.indicators": "DEBUG",
                "trading_engine.engine": "DEBUG",
                "trading_engine.market_data": "DEBUG",
                "trading_engine.utils": "DEBUG",
            },
            "outputs": {
                "console": {"enabled": True, "level": "WARNING"},
                "file": {"enabled": True, "level": "DEBUG", "path": "logs/application.log"},
            },
        }
    )


def test_verbose_is_default_unchanged(monkeypatch):
    monkeypatch.delenv("SWEEP_LOG_PROFILE", raising=False)
    monkeypatch.delenv("TRADING_ENGINE_TRACE", raising=False)
    assert sweep_log_profile_name() == "verbose"
    config = _config()
    applied = apply_routine_logging_profile(config)
    assert applied is config  # unchanged reference


def test_routine_lowers_chatty_modules_only(monkeypatch):
    monkeypatch.setenv("SWEEP_LOG_PROFILE", "routine")
    monkeypatch.delenv("TRADING_ENGINE_TRACE", raising=False)
    applied = apply_routine_logging_profile(_config())
    levels = dict(applied.modules)
    assert levels["trading_engine.strategies"].level == logging.INFO
    assert levels["trading_engine.execution"].level == logging.INFO
    assert levels["trading_engine.indicators"].level == logging.INFO
    assert levels["trading_engine.engine"].level == logging.INFO
    assert levels["trading_engine.market_data"].level == logging.INFO
    # Unrelated modules keep their DEBUG level.
    assert levels["trading_engine.utils"].level == logging.DEBUG


def test_trace_env_forces_verbose(monkeypatch):
    monkeypatch.setenv("SWEEP_LOG_PROFILE", "routine")
    monkeypatch.setenv("TRADING_ENGINE_TRACE", "1")
    config = _config()
    assert apply_routine_logging_profile(config) is config
