"""
Unit tests for multi-timeframe resample suitability.

Covers:
  - _tf_min_bars helper (defaults, config override, daily key, fallback)
  - BacktestService.run() empty-DataFrame guard
  - TimeframeOptimizer pre-flight skip of unsupported timeframes
"""
import numpy as np
import os
import pandas as pd
import pytest
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.backtest_config import BacktestConfig, TimeFrame
from src.services.backtest_service import (
    BacktestService,
    _tf_min_bars,
    _timeframe_minutes,
)
from src.services.timeframe_optimizer import TimeframeOptimizer

TZ = "Asia/Kolkata"


def _make_cfg(**overrides):
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2024-01-15",
        end_date="2024-01-15",
        timeframe=TimeFrame.M5,
    )
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def _ohlcv(times, base_price=22500.0):
    n = len(times)
    rng = np.random.default_rng(42)
    closes = base_price + np.cumsum(rng.normal(0, 3, n))
    return pd.DataFrame({
        "datetime": times,
        "open": closes - 1.0,
        "high": closes + 2.0,
        "low": closes - 2.0,
        "close": closes,
        "volume": np.full(n, 1000.0),
    })


# ----------------------------------------------------------------
# _tf_min_bars helper
# ----------------------------------------------------------------

class TestTfMinBars:
    def test_defaults_match_spec(self):
        cfg = _make_cfg()
        assert _tf_min_bars(cfg, 1) == 100
        assert _tf_min_bars(cfg, 5) == 30
        assert _tf_min_bars(cfg, 15) == 15
        assert _tf_min_bars(cfg, 60) == 5
        assert _tf_min_bars(cfg, 240) == 3
        assert _tf_min_bars(cfg, 1440) == 2

    def test_builtin_fallback_for_unlisted_tfs(self):
        cfg = _make_cfg()
        assert _tf_min_bars(cfg, 2) == 60
        assert _tf_min_bars(cfg, 3) == 45
        assert _tf_min_bars(cfg, 10) == 20
        assert _tf_min_bars(cfg, 30) == 10

    def test_config_override(self):
        cfg = _make_cfg(tf_min_bars={"240": 5})
        assert _tf_min_bars(cfg, 240) == 5
        # other TFs unaffected
        assert _tf_min_bars(cfg, 5) == 30

    def test_daily_string_key(self):
        cfg = _make_cfg(tf_min_bars={"1D": 4})
        assert _tf_min_bars(cfg, 1440) == 4

    def test_timeframe_minutes_mapping(self):
        assert _timeframe_minutes(_make_cfg(timeframe=TimeFrame.H4)) == 240
        assert _timeframe_minutes(_make_cfg(timeframe=TimeFrame.M1)) == 1


# ----------------------------------------------------------------
# BacktestService.run() empty guard
# ----------------------------------------------------------------

class _FakeStrategy:
    def generate_signals(self, data, config):
        df = data.copy()
        df["signal"] = 0
        return df


class TestEmptyDataGuard:
    def test_empty_data_raises_insufficient_data(self):
        cfg = _make_cfg()
        empty = pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
        with pytest.raises(ValueError, match="insufficient_data"):
            BacktestService(_FakeStrategy()).run(empty, cfg)

    def test_none_data_raises(self):
        cfg = _make_cfg()
        with pytest.raises(ValueError, match="insufficient_data"):
            BacktestService(_FakeStrategy()).run(None, cfg)

    def test_custom_status_token(self):
        cfg = _make_cfg(empty_df_result_status="no_data")
        empty = pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
        with pytest.raises(ValueError, match="no_data"):
            BacktestService(_FakeStrategy()).run(empty, cfg)


# ----------------------------------------------------------------
# TimeframeOptimizer pre-flight skip
# ----------------------------------------------------------------

class _FakeFactory:
    def create(self, strategy_type):
        return _FakeStrategy()


class _OneDayRepo:
    """One trading day of data: 1m (375 bars), 1h (7 bars), 1d (1 bar)."""

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        if interval == 1:
            times = pd.date_range("2024-01-15 09:15", periods=375, freq="1min", tz=TZ)
            return _ohlcv(times)
        if interval == 60:
            times = pd.date_range("2024-01-15 09:15", periods=7, freq="1h", tz=TZ)
            return _ohlcv(times)
        return None

    def fetch_daily(self, from_date, to_date, config=None):
        times = pd.DatetimeIndex([pd.Timestamp("2024-01-15", tz=TZ)])
        return _ohlcv(times)


class TestPreflightSkip:
    def _run(self, **overrides):
        cfg = _make_cfg(
            selected_timeframes=[TimeFrame.M5, TimeFrame.H1, TimeFrame.H4, TimeFrame.D1],
            evaluation_mode="signals",
            **overrides,
        )
        optimizer = TimeframeOptimizer(_OneDayRepo(), _FakeFactory())
        summary, _, _ = optimizer.optimize(cfg)
        return summary

    def test_short_range_skips_high_tfs(self):
        summary = self._run()
        by_tf = {row["timeframe"]: row for _, row in summary.iterrows()}

        # 5min and 1h have enough data for one day
        assert by_tf["5min"]["error"] == ""
        assert by_tf["1h"]["error"] == ""

        # 4h (needs 3 bars = 720 min) and 1d (needs 2 bars) are skipped
        assert "skipped" in by_tf["4h"]["error"]
        assert "insufficient data" in by_tf["4h"]["error"]
        assert "skipped" in by_tf["1d"]["error"]
        assert "insufficient data" in by_tf["1d"]["error"]

    def test_skip_disabled_runs_all(self):
        summary = self._run(tf_skip_on_insufficient_data=False)
        by_tf = {row["timeframe"]: row for _, row in summary.iterrows()}
        # With skip disabled, every TF is attempted (no "skipped" errors).
        for tf_name in ["5min", "1h", "4h", "1d"]:
            assert "skipped" not in by_tf[tf_name]["error"]

    def test_fallback_uses_lower_tf(self, capsys):
        summary = self._run(tf_fallback_enabled=True)
        by_tf = {row["timeframe"]: row for _, row in summary.iterrows()}
        # 4h falls back to 1h (runs instead of skipping); 1d has no lower frame
        # in the selected set that exists, so it is skipped.
        assert "skipped" not in by_tf["4h"]["error"]
        out = capsys.readouterr().out
        assert "using 1h instead" in out
