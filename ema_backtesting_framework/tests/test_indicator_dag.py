"""
Unit tests for the declarative indicator DAG engine.

Covers: topological sort, compute functions, freshness tracking,
dependency validation, stale-column detection, and output parity
between DAG mode and the default inline computation.
"""
import numpy as np
import pandas as pd
import pytest
from dataclasses import replace

from src.models.backtest_config import BacktestConfig, TimeFrame
from src.strategies.ema_strategy import EMAStrategy
from src.strategies.indicator_dag import (
    INDICATORS,
    _topological_sort,
    _compute_pipeline_id,
    check_column_freshness,
    validate_dependencies,
    compute_indicators_dag,
)


def _make_df(n=200):
    np.random.seed(42)
    base = 22000 + np.cumsum(np.random.randn(n) * 10)
    return pd.DataFrame({
        "datetime": pd.date_range("2024-01-01 09:15", periods=n, freq="5min"),
        "open":   base - np.random.randn(n) * 3,
        "high":   np.maximum(base + np.abs(np.random.randn(n) * 20), base),
        "low":    np.minimum(base - np.abs(np.random.randn(n) * 20), base),
        "close":  base + np.random.randn(n) * 5,
        "volume": np.abs(np.random.randn(n) * 1000 + 5000).astype(int),
    })


def _make_cfg(**overrides):
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2024-01-01",
        end_date="2024-01-10",
        timeframe=TimeFrame.M5,
    )
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


# ----------------------------------------------------------------
# topological sort
# ----------------------------------------------------------------

class TestTopologicalSort:
    def test_order_correct(self):
        order = _topological_sort(INDICATORS)
        assert order.index("close_filled") < order.index("ema_fast")
        assert order.index("close_filled") < order.index("ema_slow")
        assert order.index("ema_fast") < order.index("ema_fast_slope_deg")
        assert order.index("ema_slow") < order.index("ema_slow_slope_deg")

    def test_no_orphans(self):
        order = _topological_sort(INDICATORS)
        assert set(order) == set(INDICATORS.keys())

    def test_cycle_detected(self):
        cyclic = {
            "a": {"deps": ["b"], "config_keys": []},
            "b": {"deps": ["a"], "config_keys": []},
        }
        with pytest.raises(ValueError, match="Cycle"):
            _topological_sort(cyclic)


# ----------------------------------------------------------------
# compute functions
# ----------------------------------------------------------------

class TestComputeFunctions:
    def setup_method(self):
        self.df = _make_df()
        self.cfg = _make_cfg()

    def test_close_filled_is_valid(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        assert "close_filled" in df.columns
        assert not df["close_filled"].isna().all()
        assert (df["close_filled"].iloc[0] == df["close"].iloc[0]
                or np.isclose(df["close_filled"].iloc[0], df["close"].iloc[0], rtol=1e-10))

    def test_ema_fast_valid(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        assert not df["ema_fast"].isna().all()

    def test_ema_slow_valid(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        assert not df["ema_slow"].isna().all()

    def test_ema_slope_valid(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        assert df["ema_fast_slope_deg"].abs().max() < 90
        assert df["ema_slow_slope_deg"].abs().max() < 90

    def test_atr_valid(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        assert not df["atr"].isna().all()
        atr_valid = df["atr"].dropna()
        assert len(atr_valid) > 0
        assert (atr_valid >= 0).all()

    def test_all_columns_present(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        for col in INDICATORS:
            assert col in df.columns, f"Missing {col}"

    def test_ema_uses_close_filled_not_raw_close(self):
        cfg = _make_cfg(ema_seed_first_valid=True)
        raw = _make_df(n=10)
        raw.loc[:2, "close"] = np.nan
        df = compute_indicators_dag(raw.copy(), cfg)
        assert df["close_filled"].iloc[0] == raw["close"].dropna().iloc[0]
        assert not df["ema_fast"].iloc[0:3].isna().any()

    def test_ema_seed_disabled(self):
        cfg = _make_cfg(ema_seed_first_valid=False)
        raw = _make_df(n=10)
        raw.loc[:2, "close"] = np.nan
        df = compute_indicators_dag(raw.copy(), cfg)
        assert df["close_filled"].equals(raw["close"])


# ----------------------------------------------------------------
# freshness tracking
# ----------------------------------------------------------------

class TestFreshness:
    def setup_method(self):
        self.df = _make_df()
        self.cfg = _make_cfg()

    def test_stamps_set(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        dag_meta = df.attrs["_dag_computed"]
        for col in INDICATORS:
            assert col in dag_meta

    def test_check_with_correct_id_passes(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        pid = df.attrs["_dag_computed"]["ema_fast"]
        for col in INDICATORS:
            check_column_freshness(df, col, pid)

    def test_stale_detection_raises(self):
        df = compute_indicators_dag(self.df.copy(), self.cfg)
        with pytest.raises(ValueError, match="Stale"):
            check_column_freshness(df, "ema_fast", "stale_pipeline_id")

    def test_missing_column_no_metadata(self):
        df = pd.DataFrame({"close": [100, 101]})
        df["ema_fast"] = [nan := float("nan"), nan]
        with pytest.raises(ValueError, match="no _computed_at metadata"):
            check_column_freshness(df, "ema_fast", "any_id")

    def test_pipeline_ids_unique(self):
        id1 = _compute_pipeline_id(self.cfg)
        id2 = _compute_pipeline_id(self.cfg)
        assert id1 != id2


# ----------------------------------------------------------------
# dependency validation
# ----------------------------------------------------------------

class TestDependencyValidation:
    def setup_method(self):
        self.df = _make_df()
        self.cfg = _make_cfg()

    def test_valid_df_passes(self):
        validate_dependencies(self.df, INDICATORS)

    def test_missing_close_raises(self):
        df_bad = self.df[["open", "high", "low", "datetime"]].copy()
        with pytest.raises(ValueError, match="close"):
            validate_dependencies(df_bad, INDICATORS)

    def test_missing_high_raises(self):
        df_bad = self.df[["open", "low", "close", "datetime"]].copy()
        with pytest.raises(ValueError, match="high"):
            validate_dependencies(df_bad, INDICATORS)

    def test_compute_on_bad_df_raises(self):
        df_bad = self.df[["open", "high", "low", "datetime"]].copy()
        with pytest.raises(ValueError, match="close"):
            compute_indicators_dag(df_bad, self.cfg)


# ----------------------------------------------------------------
# DAG vs default output parity
# ----------------------------------------------------------------

class TestDAGDefaultParity:
    def setup_method(self):
        self.df = _make_df()
        self.cfg = _make_cfg()
        self.strategy = EMAStrategy()

    def test_signal_counts_match(self):
        r_default = self.strategy.generate_signals(self.df.copy(), self.cfg)
        r_dag = self.strategy.generate_signals(self.df.copy(), replace(self.cfg, indicator_dag_mode=True))
        assert (r_default["signal"] != 0).sum() == (r_dag["signal"] != 0).sum()

    def test_signals_identical(self):
        r_default = self.strategy.generate_signals(self.df.copy(), self.cfg)
        r_dag = self.strategy.generate_signals(self.df.copy(), replace(self.cfg, indicator_dag_mode=True))
        assert (r_default["signal"] == r_dag["signal"]).all()
        assert (r_default["entry_price"].fillna(-1) == r_dag["entry_price"].fillna(-1)).all()
        assert (r_default["stop_loss"].fillna(-1) == r_dag["stop_loss"].fillna(-1)).all()
        assert (r_default["target"].fillna(-1) == r_dag["target"].fillna(-1)).all()

    def test_ema_values_identical(self):
        r_default = self.strategy.generate_signals(self.df.copy(), self.cfg)
        r_dag = self.strategy.generate_signals(self.df.copy(), replace(self.cfg, indicator_dag_mode=True))
        assert (r_default["ema_fast"] - r_dag["ema_fast"]).abs().max() == 0.0
        assert (r_default["ema_slow"] - r_dag["ema_slow"]).abs().max() == 0.0
        assert (r_default["atr"] - r_dag["atr"]).abs().max() == 0.0

    def test_dag_metadata_present(self):
        r_dag = self.strategy.generate_signals(self.df.copy(), replace(self.cfg, indicator_dag_mode=True))
        assert "_dag_computed" in r_dag.attrs

    def test_default_produces_valid_output(self):
        r_default = self.strategy.generate_signals(self.df.copy(), self.cfg)
        assert "signal" in r_default.columns
        assert "ema_fast" in r_default.columns
        assert "ema_slow" in r_default.columns
        assert "atr" in r_default.columns
        assert (r_default["signal"].isin([-1, 0, 1])).all()


# ----------------------------------------------------------------
# edge cases
# ----------------------------------------------------------------

class TestEdgeCases:
    def test_minimal_data(self):
        n = 60
        np.random.seed(1)
        base = 22000 + np.cumsum(np.random.randn(n) * 10)
        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01 09:15", periods=n, freq="5min"),
            "open":   base - np.random.randn(n) * 3,
            "high":   np.maximum(base + np.abs(np.random.randn(n) * 20), base),
            "low":    np.minimum(base - np.abs(np.random.randn(n) * 20), base),
            "close":  base + np.random.randn(n) * 5,
        })
        cfg = _make_cfg()
        df = compute_indicators_dag(df, cfg)
        for col in INDICATORS:
            assert col in df.columns

    def test_all_close_same_value(self):
        df = _make_df(n=100)
        df["close"] = 22000.0
        cfg = _make_cfg()
        df = compute_indicators_dag(df, cfg)
        assert (df["ema_fast"] == 22000.0).all()

    def test_tiny_data_raises_in_generate_signals(self):
        df = _make_df(n=5)
        strategy = EMAStrategy()
        with pytest.raises(ValueError, match="Insufficient data"):
            strategy.generate_signals(df, replace(_make_cfg(), indicator_dag_mode=True))
