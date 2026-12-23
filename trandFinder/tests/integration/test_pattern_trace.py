"""Integration: per-bar pattern-decision trace ([strategy] pattern: ...)."""

from __future__ import annotations


import pandas as pd
import pytest

from tests.conftest import WARMUP_CSV, read_csv_no_meta

from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.ema import EMAStrategy


@pytest.fixture(autouse=True)
def _teardown_logging():
    import trading_engine.monitoring.logging_config as lc

    yield
    lc.shutdown_logging()


@pytest.mark.integration
def test_pattern_decisions_are_traced(tmp_path, monkeypatch) -> None:
    import trading_engine.monitoring.logging_config as lc

    monkeypatch.setenv("TRADING_ENGINE_TRACE_PATTERNS", "1")

    app_log = (tmp_path / "app.log").as_posix()
    body = f"""
logging:
  enabled: true
  default_level: "DEBUG"
  outputs:
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
  reload:
    interval_sec: 0
"""
    path = tmp_path / "logging.yaml"
    path.write_text(body, encoding="utf-8")
    lc.configure_logging_from_file(str(path), watch=False, force=True)

    data = read_csv_no_meta(WARMUP_CSV).iloc[:400].copy()
    data["datetime"] = pd.to_datetime(data["datetime"])
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-12-11",
        end_date="2026-12-21",
        timeframe=TimeFrame.M1,
        allow_crossover_entry=True,
        allow_pullback_entry=True,
        allow_breakout_entry=True,
        allow_pattern_free_entry=True,
        partial_session_handling="warn_only",
    )
    signals = EMAStrategy().generate_signals(data, cfg)
    assert (signals["signal"] != 0).sum() > 0  # fixture must produce signals

    assert lc.flush_logging()
    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "[strategy] pattern:" in content
    # Both outcomes must be observable: accepted patterns and blocked ones
    # (warmup bars and opening-bell suppression guarantee blockers exist).
    assert "-> SIGNAL" in content
    assert "-> blocked" in content
    # Every line carries the bar timestamp and the pattern label.
    assert "Pin Bar" in content or "Engulfing" in content or "Big Body" in content


@pytest.mark.integration
def test_pattern_trace_off_by_default(tmp_path, monkeypatch) -> None:
    import trading_engine.monitoring.logging_config as lc

    monkeypatch.delenv("TRADING_ENGINE_TRACE_PATTERNS", raising=False)

    app_log = (tmp_path / "app.log").as_posix()
    body = f"""
logging:
  enabled: true
  default_level: "DEBUG"
  outputs:
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
  reload:
    interval_sec: 0
"""
    path = tmp_path / "logging.yaml"
    path.write_text(body, encoding="utf-8")
    lc.configure_logging_from_file(str(path), watch=False, force=True)

    data = read_csv_no_meta(WARMUP_CSV).iloc[:400].copy()
    data["datetime"] = pd.to_datetime(data["datetime"])
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-12-11",
        end_date="2026-12-21",
        timeframe=TimeFrame.M1,
        partial_session_handling="warn_only",
    )
    EMAStrategy().generate_signals(data, cfg)

    assert lc.flush_logging()
    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "[strategy] pattern:" not in content  # explicit opt-in only
