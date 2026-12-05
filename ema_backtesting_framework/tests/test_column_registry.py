"""
Unit tests for the column-name registry / collision guard.

Covers:
  - normalize_column_name (case/underscore-insensitive)
  - add_column collision detection
  - find_column_collisions / validate_no_column_collisions
  - namespaced_name / strip_component_prefix round-trip
  - strip_component_prefixes CSV-export helper
  - full-backtest audit: no duplicate columns after normalization
"""
import numpy as np
import os
import pandas as pd
import pytest
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services.column_registry import (
    COLUMN_REGISTRY,
    add_column,
    register_column,
    reset_column_registry,
    normalize_column_name,
    namespaced_name,
    strip_component_prefix,
    strip_component_prefixes,
    find_column_collisions,
    validate_no_column_collisions,
)
from src.strategies.ema_strategy import EMAStrategy
from src.models.backtest_config import BacktestConfig, TimeFrame

TZ = "Asia/Kolkata"


@pytest.fixture(autouse=True)
def _reset():
    reset_column_registry()
    yield
    reset_column_registry()


class TestNormalize:
    def test_lowercase_and_strip(self):
        assert normalize_column_name("EMA_Signal") == normalize_column_name("ema_signal")
        assert normalize_column_name("ema-signal") == "emasignal"
        assert normalize_column_name(" ATR ") == "atr"


class TestRegistry:
    def test_add_column_same_component_ok(self):
        df = pd.DataFrame({"x": [0]})
        add_column(df, "signal", 1, component="ema_strategy")
        add_column(df, "signal", 2, component="ema_strategy")  # same owner -> allowed
        assert df["signal"].iloc[0] == 2

    def test_add_column_cross_component_raises(self):
        df = pd.DataFrame({"x": [0]})
        add_column(df, "signal", 1, component="ema_strategy")
        with pytest.raises(ValueError, match="already exists"):
            add_column(df, "signal", -1, component="backtest_service")

    def test_add_column_collision_check_disabled(self):
        df = pd.DataFrame({"x": [0]})
        add_column(df, "signal", 1, component="ema_strategy")
        add_column(df, "signal", -1, component="backtest_service", collision_check_enabled=False)
        assert df["signal"].iloc[0] == -1

    def test_namespaced_column(self):
        df = pd.DataFrame({"x": [0]})
        add_column(df, "signal", 1, component="ema_strategy", namespace_enabled=True)
        assert "ema_strategy_signal" in df.columns
        assert "signal" not in df.columns

    def test_register_column_raises_cross_owner(self):
        register_column("trend", component="strategy_a")
        with pytest.raises(ValueError, match="already registered"):
            register_column("trend", component="strategy_b")

    def test_registry_tracks_owner(self):
        register_column("atr", component="ema_strategy")
        assert COLUMN_REGISTRY.get(normalize_column_name("atr")) == "ema_strategy"


class TestCollisions:
    def test_find_collisions(self):
        cols = ["ema_signal", "EMA_Signal", "close", "ATR", "atr"]
        collisions = find_column_collisions(cols)
        norm_names = {n for n, _ in collisions}
        assert "emasignal" in norm_names
        assert "atr" in norm_names

    def test_no_collisions(self):
        assert find_column_collisions(["open", "high", "low", "close"]) == []

    def test_validate_raises(self):
        df = pd.DataFrame({"a_b": [1], "AB": [2]})
        with pytest.raises(ValueError, match="COLUMN-COLLISION"):
            validate_no_column_collisions(df)

    def test_validate_passes(self):
        df = pd.DataFrame({"open": [1], "high": [2], "low": [0], "close": [1]})
        validate_no_column_collisions(df)


class TestNamespacing:
    def test_namespaced_name(self):
        assert namespaced_name("ema_strategy", "signal") == "ema_strategy_signal"

    def test_strip_prefix(self):
        assert strip_component_prefix("ema_strategy_signal") == "signal"
        assert strip_component_prefix("bt_trade_id") == "trade_id"
        assert strip_component_prefix("pa_mfe") == "mfe"
        assert strip_component_prefix("close") == "close"

    def test_round_trip(self):
        for comp, name in [("ema_strategy", "signal"), ("bt", "entry_price"), ("pa", "mfe")]:
            assert strip_component_prefix(namespaced_name(comp, name)) == name

    def test_strip_component_prefixes(self):
        df = pd.DataFrame({"ema_strategy_signal": [1], "bt_trade_id": ["x"], "close": [1.0]})
        out = strip_component_prefixes(df)
        assert set(out.columns) == {"signal", "trade_id", "close"}

    def test_strip_does_not_introduce_collision(self):
        df = pd.DataFrame({"ema_strategy_signal": [1], "bt_signal": [2]})
        out = strip_component_prefixes(df)
        # both would strip to "signal" -> leave unchanged to avoid a new collision
        assert set(out.columns) == {"ema_strategy_signal", "bt_signal"}


# ----------------------------------------------------------------
# Full-backtest audit: no duplicate columns after normalization
# ----------------------------------------------------------------

def _make_ohlcv(n=400):
    rng = np.random.default_rng(7)
    closes = 22500 + np.cumsum(rng.normal(0, 5, n))
    times = pd.date_range("2024-01-15 09:15", periods=n, freq="1min", tz=TZ)
    return pd.DataFrame({
        "datetime": times,
        "open": closes - 1.0,
        "high": closes + 3.0,
        "low": closes - 3.0,
        "close": closes,
        "volume": np.full(n, 1000.0),
    })


class TestBacktestAudit:
    def test_strategy_output_has_no_collisions(self):
        cfg = BacktestConfig(
            symbol="NIFTY", start_date="2024-01-15", end_date="2024-01-15",
            timeframe=TimeFrame.M1, indicator_dag_mode=False,
            partial_session_handling="warn_only",
        )
        signals = EMAStrategy().generate_signals(_make_ohlcv(), cfg)
        assert find_column_collisions(list(signals.columns)) == []
        validate_no_column_collisions(signals, context="audit")

    def test_two_strategy_runs_do_not_accumulate_duplicate_columns(self):
        cfg = BacktestConfig(
            symbol="NIFTY", start_date="2024-01-15", end_date="2024-01-15",
            timeframe=TimeFrame.M1, indicator_dag_mode=False,
            partial_session_handling="warn_only",
        )
        df = _make_ohlcv()
        r1 = EMAStrategy().generate_signals(df.copy(), cfg)
        r2 = EMAStrategy().generate_signals(df.copy(), cfg)
        assert list(r1.columns) == list(r2.columns)
        assert find_column_collisions(list(r1.columns)) == []
