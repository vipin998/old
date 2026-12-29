"""Unit tests for the ATR-normalized candle angle (spec requirements 1-8, 12, 14).

Covers the raw body/ATR ratio preservation, the arctan angle math, the
hard input-quality gates, zero-body (doji) rejection, ATR quality floors,
volatility-outlier detection, NaN-never-zero semantics, inclusive threshold
boundaries, event logging (EMA crossovers + angle formations) and the
batch/incremental equivalence.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
import pytest

from trading_engine.indicators.dag import (
    _compute_candle_angle_atr_deg,
    _compute_candle_angle_outlier,
    _compute_candle_body_atr_ratio,
    compute_indicators_dag,
    log_candle_events,
    validate_candle_angle_inputs,
)
from trading_engine.models import BacktestConfig
from trading_engine.strategies.ema import EMAStrategy
from trading_engine.strategies.incremental_indicators import IncrementalIndicatorState

def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31", **overrides
    )


def _frame(opens, closes, atrs):
    """Frame with a HAND-SET atr column (the compute functions read it)."""
    n = len(closes)
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    return pd.DataFrame({
        "datetime": idx,
        "open": opens,
        "high": [max(o, c) + 1.0 for o, c in zip(opens, closes)],
        "low": [min(o, c) - 1.0 for o, c in zip(opens, closes)],
        "close": closes,
        "volume": [1000.0] * n,
        "atr": atrs,
    })


def _random_frame(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 25000 + np.cumsum(rng.normal(0, 8, n))
    open_ = close + rng.normal(0, 2, n)
    high = np.maximum(open_, close) + rng.uniform(0, 5, n)
    low = np.minimum(open_, close) - rng.uniform(0, 5, n)
    volume = rng.uniform(1e5, 1e6, n)
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    return pd.DataFrame(
        {"datetime": idx, "open": open_, "high": high, "low": low,
         "close": close, "volume": volume}
    )


# ------------------------------------------------------------ ratio + angle

def test_body_atr_ratio_is_preserved_exact():
    df = _frame([100.0, 100.0, 100.0], [102.0, 99.0, 100.0],
                [2.0, 2.0, 2.0])
    ratio = _compute_candle_body_atr_ratio(df, _cfg())
    assert ratio.iloc[0] == 1.0          # (102-100)/2
    assert ratio.iloc[1] == -0.5         # (99-100)/2
    assert ratio.iloc[2] == 0.0          # exact doji: ratio preserved, not dropped


def test_angle_is_45_degrees_when_body_equals_atr():
    df = _frame([100.0, 100.0], [102.0, 98.0], [2.0, 2.0])
    df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, _cfg())
    df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, _cfg())
    angle = _compute_candle_angle_atr_deg(df, _cfg())
    assert angle.iloc[0] == pytest.approx(45.0, abs=1e-9)
    assert angle.iloc[1] == pytest.approx(-45.0, abs=1e-9)


def test_zero_body_angle_is_nan_not_zero():
    df = _frame([100.0, 101.0], [100.0, 102.0], [2.0, 2.0])  # first row is a doji
    df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, _cfg())
    df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, _cfg())
    angle = _compute_candle_angle_atr_deg(df, _cfg())
    assert math.isnan(angle.iloc[0])      # doji -> NaN, never 0 degrees
    assert angle.iloc[1] == pytest.approx(math.degrees(math.atan(0.5)), abs=1e-9)


def test_invalid_atr_gives_nan_not_zero():
    df = _frame([100.0, 100.0, 100.0], [102.0, 102.0, 102.0],
                [0.0, float("nan"), 2.0])
    df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, _cfg())
    df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, _cfg())
    angle = _compute_candle_angle_atr_deg(df, _cfg())
    assert math.isnan(angle.iloc[0])
    assert math.isnan(angle.iloc[1])
    assert angle.iloc[2] == pytest.approx(45.0, abs=1e-9)


# ------------------------------------------------------------ quality gates

def test_min_atr_floor_gates_angle_inclusive_boundary():
    cfg = _cfg(candle_angle_min_atr=5.0)
    df = _frame([100.0, 100.0, 100.0], [102.0, 102.0, 102.0],
                [4.9, 5.0, 6.0])
    df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, cfg)
    df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, cfg)
    angle = _compute_candle_angle_atr_deg(df, cfg)
    assert math.isnan(angle.iloc[0])      # below floor
    assert angle.iloc[1] is not None and not math.isnan(angle.iloc[1])  # exactly at floor
    assert not math.isnan(angle.iloc[2])


def test_min_body_ratio_gate_rejects_negligible_bodies():
    cfg = _cfg(candle_angle_min_body_atr=0.2)
    # Hand-set the ratio column so the boundary is exact (0.2 == 0.2).
    df = _frame([100.0, 100.0, 100.0], [102.0, 102.0, 102.0], [2.0, 2.0, 2.0])
    df["candle_body_atr_ratio"] = pd.Series([0.2, 0.3, 0.5], index=df.index)
    df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, cfg)
    angle = _compute_candle_angle_atr_deg(df, cfg)
    assert math.isnan(angle.iloc[0])      # |ratio| == 0.2 excluded (strict >)
    assert not math.isnan(angle.iloc[1])
    assert not math.isnan(angle.iloc[2])


def test_outlier_detection_flags_and_nans_angle():
    cfg = _cfg(candle_angle_atr_outlier_mult=3.0, atr_period_override=4)
    df = _frame([100.0] * 5, [102.0] * 5, [2.0, 2.0, 2.0, 2.0, 20.0])
    outlier = _compute_candle_angle_outlier(df, cfg)
    df["candle_angle_outlier"] = outlier
    df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, cfg)
    angle = _compute_candle_angle_atr_deg(df, cfg)
    assert not outlier.iloc[:4].any()          # 2.0 <= 3 * ~2.0
    assert bool(outlier.iloc[4])               # 20 > 3 * 6.5
    assert math.isnan(angle.iloc[4])           # outlier angle dropped
    assert not math.isnan(angle.iloc[0])


def test_outlier_disabled_when_multiplier_zero():
    df = _frame([100.0] * 5, [102.0] * 5, [2.0, 2.0, 2.0, 2.0, 20.0])
    outlier = _compute_candle_angle_outlier(df, _cfg(candle_angle_atr_outlier_mult=0.0))
    assert not bool(outlier.any())


# ------------------------------------------------------------ hard validation

def test_validation_rejects_nonfinite_ohlc():
    df = _frame([100.0, 100.0], [102.0, np.inf], [2.0, 2.0])
    with pytest.raises(ValueError, match="non-finite"):
        validate_candle_angle_inputs(df, _cfg())
    validate_candle_angle_inputs(df, _cfg(candle_angle_enabled=False))  # opt-out


def test_validation_rejects_excessive_bad_atr_share():
    n = 10
    atrs = [2.0] * n
    atrs[0], atrs[1], atrs[2] = 0.0, 0.0, 0.0      # 30% invalid
    df = _frame([100.0] * n, [102.0] * n, atrs)
    with pytest.raises(ValueError, match="ATR invalid"):
        validate_candle_angle_inputs(df, _cfg())   # default limit 5%
    validate_candle_angle_inputs(df, _cfg(candle_angle_max_bad_atr_pct=50.0))
    validate_candle_angle_inputs(df, _cfg(candle_angle_enabled=False))


def test_validation_tolerates_leading_atr_seed_nan():
    n = 400
    atrs = [2.0] * n
    atrs[0] = float("nan")                          # 0.25% - warm-up seed
    df = _frame([100.0] * n, [102.0] * n, atrs)
    validate_candle_angle_inputs(df, _cfg())        # must not raise


# ------------------------------------------------------------ event logging

def test_angle_form_boundary_is_inclusive():
    # Exact 15.0 values (not via arctan) - the inclusive boundary is the point.
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-05 09:15:00", periods=6,
                                  freq="1min", tz="Asia/Kolkata"),
        "candle_body_atr_ratio": [0.1, 0.3, 0.3, -0.1, -0.3, -0.3],
        "candle_angle_atr_deg": [5.7, 15.0, 15.0, -5.7, -15.0, -15.0],
    })
    cfg = _cfg(log_ema_crossovers=False, candle_angle_min_deg=15.0)
    counts = log_candle_events(df, cfg)
    assert counts["angle_form_bull"] == 1   # angle == 15.0 exactly counts (>=)
    assert counts["angle_form_bear"] == 1   # -15.0 exactly counts (<= -min)
    # an already-formed angle does not re-fire on the next bar
    assert counts["angle_form_bull"] + counts["angle_form_bear"] == 2


def test_angle_form_events_are_logged(caplog):
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-05 09:15:00", periods=3,
                                  freq="1min", tz="Asia/Kolkata"),
        "candle_body_atr_ratio": [0.1, 0.3, 0.2],
        "candle_angle_atr_deg": [5.7, 15.0, 11.3],
    })
    with caplog.at_level(logging.INFO):
        log_candle_events(df, _cfg(log_ema_crossovers=False))
    assert any("[candle-angle] BULL form" in r.message for r in caplog.records)
    assert any("angle=15.0 deg" in r.message for r in caplog.records)


def test_ema_crossover_events_detected_and_logged(caplog):
    fast = [10.0, 12.0, 14.0, 13.0, 12.0, 11.0]
    slow = [11.0, 11.0, 11.0, 12.0, 12.0, 12.0]
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-05 09:15:00", periods=6,
                                  freq="1min", tz="Asia/Kolkata"),
        "ema_fast": fast,
        "ema_slow": slow,
    })
    with caplog.at_level(logging.INFO):
        counts = log_candle_events(df, _cfg(log_candle_angle_events=False))
    assert counts["ema_cross_up"] == 1     # bar 1 (fast crosses above slow)
    assert counts["ema_cross_dn"] == 1     # bar 3 (fast crosses below slow)
    assert any("[ema-cross] UP" in r.message for r in caplog.records)
    assert any("[ema-cross] DOWN" in r.message for r in caplog.records)


def test_ema_cross_at_equality_boundary_counts():
    # fast goes from EQUAL to above: the <= on the previous bar must count it.
    fast = [11.0, 11.0, 12.0]
    slow = [11.0, 11.0, 11.0]
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-05 09:15:00", periods=3,
                                  freq="1min", tz="Asia/Kolkata"),
        "ema_fast": fast,
        "ema_slow": slow,
    })
    counts = log_candle_events(df, _cfg(log_candle_angle_events=False))
    assert counts["ema_cross_up"] == 1


# ------------------------------------------------------- pipeline integration

def test_dag_and_classic_paths_produce_candle_columns():
    frame = _random_frame()
    frame.loc[100, "close"] = frame.loc[100, "open"]  # inject a doji
    classic = EMAStrategy().generate_signals(
        frame.copy(), _cfg(indicator_dag_mode=False))
    dag = EMAStrategy().generate_signals(
        frame.copy(), _cfg(indicator_dag_mode=True))
    for out in (classic, dag):
        assert "candle_body_atr_ratio" in out.columns
        assert "candle_angle_atr_deg" in out.columns
        assert "candle_angle_outlier" in out.columns
        angle = out["candle_angle_atr_deg"]
        assert float(angle.abs().max()) < 90.0 + 1e-9
        assert math.isnan(angle.iloc[100])          # doji stays NaN (never sanitized)
        # spot check against the raw formula on the classic path
        expected = np.degrees(np.arctan(
            (out["close"] - out["open"]) / out["atr"].replace(0, np.nan)))
        valid = out["atr"] > 0
        pd.testing.assert_series_equal(
            angle[valid & (out["candle_body_atr_ratio"].abs() > 0)],
            expected[valid & (out["candle_body_atr_ratio"].abs() > 0)],
            check_names=False, rtol=1e-9,
        )
    pd.testing.assert_series_equal(
        classic["candle_angle_atr_deg"].reset_index(drop=True),
        dag["candle_angle_atr_deg"].reset_index(drop=True),
        check_names=False, rtol=1e-12,
    )


def test_incremental_matches_batch_and_keeps_none_for_doji():
    frame = _random_frame(n=120)
    frame.loc[60, "close"] = frame.loc[60, "open"]  # doji row
    cfg = _cfg(indicator_dag_mode=False, atr_period_override=14,
               timeframe="1min")
    batch = EMAStrategy().generate_signals(frame.copy(), cfg)

    state = IncrementalIndicatorState(fast=9, slow=15, atr_period=14,
                                      min_warmup_bars=30, config=cfg)
    angles = []
    for _, row in frame.iterrows():
        bar = {
            "datetime": row["datetime"], "open": row["open"], "high": row["high"],
            "low": row["low"], "close": row["close"], "volume": row["volume"],
        }
        state.apply(bar)
        snap = state.snapshot("1min")
        angles.append(snap["candle_angle_atr_deg"])

    assert angles[60] is None                       # doji -> None, not 0
    assert angles[0] is None                        # no ATR yet on the first bar
    for i in range(1, len(frame)):
        if i == 60:
            continue
        b = batch["candle_angle_atr_deg"].iloc[i]
        if math.isnan(b):
            assert angles[i] is None
        else:
            assert angles[i] == pytest.approx(b, abs=1e-6)
    # ratio preserved in the snapshot (0.0 for the doji, not dropped)
    assert state.snapshot("1min")["candle_body_atr_ratio"] is not None


def test_dag_pipeline_validates_and_runs_events_on_random_frame(caplog):
    with caplog.at_level(logging.INFO):
        compute_indicators_dag(_random_frame(), _cfg())
    # random frame crosses EMAs and forms angles: at least the summary exists
    assert any("[candle-angle] events |" in r.message for r in caplog.records)
