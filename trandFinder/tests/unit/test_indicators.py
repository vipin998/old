"""Unit tests for indicator computation (DAG mode) and regime features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_engine.indicators.dag import (
    INDICATORS,
    validate_dependencies,
)
from trading_engine.indicators.regime import compute_regime_features
from trading_engine.models import BacktestConfig
from trading_engine.strategies.ema import EMAStrategy


def _frame(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 25000 + np.cumsum(rng.normal(0, 8, n))
    open_ = close + rng.normal(0, 2, n)
    high = np.maximum(open_, close) + rng.uniform(0, 5, n)
    low = np.minimum(open_, close) - rng.uniform(0, 5, n)
    volume = rng.uniform(1e5, 1e6, n)
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="1min", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"datetime": idx, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def _config(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31", **overrides
    )


def test_ema_values_match_reference() -> None:
    cfg = _config(indicator_dag_mode=False)
    data = _frame()
    signals = EMAStrategy().generate_signals(data, cfg)
    close = data["close"]
    expected_fast = close.ewm(span=9, adjust=False).mean()
    expected_slow = close.ewm(span=15, adjust=False).mean()
    pd.testing.assert_series_equal(
        signals["ema_fast"].reset_index(drop=True),
        expected_fast.reset_index(drop=True),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        signals["ema_slow"].reset_index(drop=True),
        expected_slow.reset_index(drop=True),
        check_names=False,
    )


def test_atr_values_match_reference() -> None:
    cfg = _config(indicator_dag_mode=False, timeframe="1min")
    data = _frame()
    signals = EMAStrategy().generate_signals(data, cfg)
    tr1 = (data["high"] - data["low"]).abs()
    tr2 = (data["high"] - data["close"].shift(1)).abs()
    tr3 = (data["low"] - data["close"].shift(1)).abs()
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    expected = tr.ewm(alpha=1 / 60, adjust=False).mean()  # 60-min window on 1m
    pd.testing.assert_series_equal(
        signals["atr"].iloc[1:].reset_index(drop=True),  # skip leading seed NaN
        expected.iloc[1:].reset_index(drop=True),
        check_names=False,
    )


def test_warmup_bars_marked() -> None:
    cfg = _config(indicator_dag_mode=False)
    signals = EMAStrategy().generate_signals(_frame(), cfg)
    warmup_bars = int(signals.attrs.get("warmup_bars", 0))
    assert warmup_bars > 0
    assert bool(signals["is_warmup"].iloc[0]) is True
    assert bool(signals["is_warmup"].iloc[-1]) is False


def test_dag_mode_matches_legacy_mode() -> None:
    cfg_legacy = _config(indicator_dag_mode=False)
    cfg_dag = _config(indicator_dag_mode=True)
    data = _frame()
    legacy = EMAStrategy().generate_signals(data.copy(), cfg_legacy)
    dag = EMAStrategy().generate_signals(data.copy(), cfg_dag)
    for col in ["ema_fast", "ema_slow", "ema_fast_slope_deg", "ema_slow_slope_deg", "atr"]:
        pd.testing.assert_series_equal(
            legacy[col].reset_index(drop=True),
            dag[col].reset_index(drop=True),
            check_names=False,
            rtol=1e-12,
        )


def test_dag_dependencies_validate() -> None:
    validate_dependencies(_frame(), INDICATORS)
    for name, spec in INDICATORS.items():
        assert spec, f"{name} indicator spec is empty"


def test_regime_features_columns() -> None:
    cfg = _config(regime_detection_enabled=True)
    data = _frame()
    out = compute_regime_features(data.copy(), cfg)
    for col in ["regime", "regime_dir", "regime_valid", "regime_adx", "regime_gap_atr"]:
        assert col in out.columns, f"missing regime column {col}"


def test_regime_detector_deterministic() -> None:
    cfg = _config(regime_detection_enabled=True)
    a = compute_regime_features(_frame(), cfg)
    b = compute_regime_features(_frame(), cfg)
    pd.testing.assert_frame_equal(a, b)
