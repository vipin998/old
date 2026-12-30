"""Unit tests for the normalized EMA slope math (change plan §6).

* scale invariance: same shape, different price scale -> same slope;
* zero/NaN ATR -> NaN slope, never zero;
* k < 1 -> NaN;
* symmetrical buy/sell sign conventions;
* inclusive slope threshold boundaries.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from trading_engine.strategies.slope_math import (
    ema_slope_angle_deg,
    normalized_ema_slope,
    slope_direction_symmetric,
    slope_summary,
)


def _series(values):
    return pd.Series(values, dtype="float64")


class TestNormalizedSlope:
    def test_basic_value(self):
        ema = _series([100.0, 101.0, 102.0, 103.0])
        atr = _series([2.0] * 4)
        slope = normalized_ema_slope(ema, atr, k=1)
        # (101-100)/(1*2) = 0.5 at index 1.
        assert slope.iloc[1] == pytest.approx(0.5)

    def test_scale_invariance(self):
        # Same shape at 10x price and 10x ATR -> identical normalized slope.
        ema_a = _series([100.0, 101.0, 102.0, 103.0, 104.0])
        atr_a = _series([2.0] * 5)
        ema_b = _series([1000.0, 1010.0, 1020.0, 1030.0, 1040.0])
        atr_b = _series([20.0] * 5)
        a = normalized_ema_slope(ema_a, atr_a, k=1)
        b = normalized_ema_slope(ema_b, atr_b, k=1)
        pd.testing.assert_series_equal(a, b, check_names=False, rtol=1e-12)

    def test_zero_atr_gives_nan_not_zero(self):
        ema = _series([100.0, 101.0, 102.0])
        atr = _series([2.0, 0.0, 2.0])
        slope = normalized_ema_slope(ema, atr, k=1)
        assert math.isnan(slope.iloc[1])
        assert not math.isnan(slope.iloc[2])

    def test_nan_atr_gives_nan(self):
        ema = _series([100.0, 101.0])
        atr = _series([float("nan"), 2.0])
        slope = normalized_ema_slope(ema, atr, k=1)
        assert math.isnan(slope.iloc[0])

    def test_k_zero_or_negative_is_nan(self):
        ema = _series([100.0, 101.0])
        atr = _series([2.0, 2.0])
        assert normalized_ema_slope(ema, atr, 0).isna().all()
        assert normalized_ema_slope(ema, atr, -2).isna().all()

    def test_atr_floor_is_inclusive(self):
        ema = _series([100.0, 101.0, 102.0, 103.0])
        atr = _series([1.0, 1.9, 2.0, 2.1])
        slope = normalized_ema_slope(ema, atr, k=1, atr_floor=2.0)
        assert math.isnan(slope.iloc[1])      # 1.9 < floor
        assert not math.isnan(slope.iloc[2])  # 2.0 == floor (inclusive)
        assert not math.isnan(slope.iloc[3])

    def test_k_larger_than_series_yields_leading_nan(self):
        ema = _series([100.0, 101.0, 102.0])
        atr = _series([2.0, 2.0, 2.0])
        slope = normalized_ema_slope(ema, atr, k=2)
        assert math.isnan(slope.iloc[0])
        assert math.isnan(slope.iloc[1])
        # (102-100)/(2*2) = 0.5
        assert slope.iloc[2] == pytest.approx(0.5)


class TestDisplayAngle:
    def test_angle_is_derived_only(self):
        ema = _series([100.0, 101.0])
        atr = _series([2.0, 2.0])
        angle = ema_slope_angle_deg(ema, atr, k=1)
        # atan(0.5) degrees.
        assert angle.iloc[1] == pytest.approx(math.degrees(math.atan(0.5)))

    def test_angle_nan_where_slope_nan(self):
        ema = _series([100.0, 101.0])
        atr = _series([2.0, 0.0])
        angle = ema_slope_angle_deg(ema, atr, k=1)
        assert math.isnan(angle.iloc[1])


class TestSymmetry:
    def test_bull_bear_masks_symmetric(self):
        slope = _series([0.1, 0.5, -0.5, -0.1, float("nan"), 0.0])
        bull, bear = slope_direction_symmetric(slope, min_slope=0.3)
        assert bull.tolist() == [False, True, False, False, False, False]
        assert bear.tolist() == [False, False, True, False, False, False]

    def test_inclusive_boundary(self):
        slope = _series([0.3, -0.3])
        bull, bear = slope_direction_symmetric(slope, min_slope=0.3)
        assert bull.tolist() == [True, False]
        assert bear.tolist() == [False, True]


class TestSummary:
    def test_summary_finite_only(self):
        ema = _series([100.0, 101.0, 102.0, 103.0])
        atr = _series([2.0, 0.0, 2.0, 2.0])
        s = slope_summary(ema, atr, k=1)
        # idx1 has atr=0 (NaN slope), idx2/idx3 are finite.
        assert s["count"] == 2
        assert s["min"] == pytest.approx(0.5)
        assert s["max"] == pytest.approx(0.5)
        assert s["std"] == pytest.approx(0.0)

    def test_empty_summary(self):
        s = slope_summary(_series([]), _series([]), k=1)
        assert s["count"] == 0
        assert s["mean"] is None
