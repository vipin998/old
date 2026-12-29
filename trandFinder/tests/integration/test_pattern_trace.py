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


def _evidence_cfg(**overrides) -> BacktestConfig:
    kwargs = dict(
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
    kwargs.update(overrides)
    return BacktestConfig(**kwargs)


@pytest.mark.integration
def test_raw_patterns_survive_clearing_and_counts_match_removed_labels() -> None:
    data = read_csv_no_meta(WARMUP_CSV).copy()
    data["datetime"] = pd.to_datetime(data["datetime"])
    signals = EMAStrategy().generate_signals(data.copy(), _evidence_cfg())

    # Both sides must exercise raw evidence, surviving labels and clearing.
    assert (signals["bullish_pattern_raw"] != "").any()
    assert (signals["bearish_pattern_raw"] != "").any()
    assert (signals["bullish_pattern"] != "").any()
    assert (signals["bearish_pattern"] != "").any()

    for prefix, side in (("bull", "bullish"), ("bear", "bearish")):
        raw = signals[f"{side}_pattern_raw"] != ""
        legacy = signals[f"{side}_pattern"] != ""
        pos = signals[f"{prefix}_position_cleared"].astype(bool)
        atr = signals[f"{prefix}_atr_cleared"].astype(bool)
        removed = raw & ~legacy

        # Clearing only removes labels; raw evidence survives and the
        # removed-label count equals the sequential clearing flags.
        assert int(removed.sum()) > 0
        assert (raw[removed]).all()
        assert not (pos & atr).any()
        assert int((pos | atr).sum()) == int(removed.sum())
        assert not legacy[pos | atr].any()

        reasons = signals[f"{side}_pattern_rejection_reason"].astype(str)
        assert (reasons[pos | atr] != "").all()
        assert (reasons[pos] == "EMA_EXTENSION").all()

        # Per-pattern detected flags exist and agree with raw labels.
        detected_cols = [
            f"{prefix}_pin_detected",
            f"{prefix}_engulfing_detected",
            f"{prefix}_big_body_detected",
        ]
        assert signals.loc[raw, detected_cols].any(axis=1).all()
        assert signals["ohlc_valid"].astype(bool).all()
        assert (
            signals[f"{side}_pattern_valid"].astype(bool) == legacy
        ).all()

        # Kept labels still have their pattern-specific detected flag.
        kept = legacy
        assert signals.loc[kept, detected_cols].any(axis=1).all()


@pytest.mark.integration
def test_multi_reason_rejections_and_sequential_flags() -> None:
    data = read_csv_no_meta(WARMUP_CSV).copy()
    data["datetime"] = pd.to_datetime(data["datetime"])
    # Floor above every fixture ATR: all patterns are below the floor, and
    # extended patterns accumulate both reasons in a single cell.
    signals = EMAStrategy().generate_signals(
        data.copy(), _evidence_cfg(min_atr_filter=100000.0)
    )
    reason_col = "bullish_pattern_rejection_reason"
    reasons = signals[reason_col].astype(str)
    multi = reasons.str.contains(
        r"EMA_EXTENSION\|ATR_BELOW_FLOOR", regex=True
    )
    assert int(multi.sum()) > 0

    multi_rows = multi[multi].index
    assert (signals.loc[multi_rows, "bullish_pattern_raw"] != "").all()
    assert (signals.loc[multi_rows, "bullish_pattern"] == "").all()
    assert signals.loc[multi_rows, "bull_position_cleared"].astype(bool).all()
    # Sequentially counted: position-cleared bars are not double-counted as
    # ATR-cleared.
    assert not signals.loc[multi_rows, "bull_atr_cleared"].astype(bool).any()

    raw = signals["bullish_pattern_raw"] != ""
    legacy = signals["bullish_pattern"] != ""
    pos = signals["bull_position_cleared"].astype(bool)
    atr = signals["bull_atr_cleared"].astype(bool)
    assert (raw & ~legacy).any()
    assert int((raw & ~legacy).sum()) == int((pos | atr).sum())
    assert not (pos & atr).any()
    assert signals.loc[atr, reason_col].astype(str).str.contains(
        "ATR_BELOW_FLOOR"
    ).all()
