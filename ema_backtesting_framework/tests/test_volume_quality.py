"""
Unit tests for volume data-quality handling (volume=0 vs volume=NaN).

Covers:
  - NaN volume -> carry-forward fill, quality 0
  - zero volume -> median / carry-forward / skip fill, quality 0.5
  - volume_quality column semantics
  - all-NaN volume fallback
"""
import os
import pandas as pd
import pytest
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories.dhan_repository import _apply_volume_quality


def _base_df():
    return pd.DataFrame({
        "datetime": pd.date_range("2024-01-01 09:15", periods=5, freq="1min"),
        "open": [100.0, 101.0, 102.0, 103.0, 104.0],
        "high": [101.0, 102.0, 103.0, 104.0, 105.0],
        "low": [99.0, 100.0, 101.0, 102.0, 103.0],
        "close": [100.5, 101.5, 102.5, 103.5, 104.5],
        "volume": [1000.0, float("nan"), 2000.0, 0.0, 1500.0],
    })


def _cfg(**kwargs):
    return SimpleNamespace(**kwargs)


class TestVolumeQuality:

    def test_nan_volume_carry_forward_quality_zero(self):
        df = _apply_volume_quality(_base_df(), _cfg())
        assert df["volume"].iloc[1] == 1000.0
        assert df["volume_quality"].iloc[1] == 0.0

    def test_zero_volume_median_fill_quality_half(self):
        df = _apply_volume_quality(_base_df(), _cfg(volume_crosscheck_with_atr=False))
        assert df["volume"].iloc[3] == 1000.0  # median of non-zero volumes
        assert df["volume_quality"].iloc[3] == 0.5

    def test_zero_volume_carry_forward(self):
        df = _apply_volume_quality(_base_df(), _cfg(volume_zero_fill_method="carry_forward"))
        assert df["volume"].iloc[3] == 2000.0  # previous non-zero bar
        assert df["volume_quality"].iloc[3] == 0.5

    def test_zero_volume_skip(self):
        df = _apply_volume_quality(_base_df(), _cfg(volume_zero_fill_method="skip"))
        assert df["volume"].iloc[3] == 0.0
        assert df["volume_quality"].iloc[3] == 0.5

    def test_normal_bars_quality_one(self):
        df = _apply_volume_quality(_base_df(), _cfg())
        for idx in (0, 2, 4):
            assert df["volume_quality"].iloc[idx] == 1.0

    def test_all_nan_volume_defaults_to_1000(self):
        df = _base_df()
        df["volume"] = float("nan")
        out = _apply_volume_quality(df, _cfg())
        assert (out["volume"] == 1000.0).all()
        assert (out["volume_quality"] == 0.0).all()

    def test_missing_volume_column_flagged(self):
        df = _base_df().drop(columns=["volume"])
        out = _apply_volume_quality(df, _cfg())
        assert "volume" in out.columns
        assert (out["volume_quality"] == 0.0).all()

    def test_crosscheck_with_atr_scales_fill(self):
        # Zero-volume bar with an outsized range should get a higher fill
        # than the flat median when the ATR crosscheck is enabled.
        df = _base_df()
        df.loc[3, "high"] = 200.0  # huge range vs. median range of 2
        df.loc[3, "low"] = 100.0
        out = _apply_volume_quality(df, _cfg(volume_crosscheck_with_atr=True))
        assert out["volume"].iloc[3] > 1000.0
