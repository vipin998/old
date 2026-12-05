"""
Unit tests for the EOD (end-of-day) exit fencepost fix.

Covers:
  - bar_close mode: exit at the session's last bar (date-change detection)
  - eod_exit_bars_before_end offset
  - timestamp_check legacy mode
  - bar_count mode
  - session bar-count validation helper
"""
import numpy as np
import os
import pandas as pd
import pytest
import sys
from datetime import time
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services.backtest_service import (
    _build_eod_exit_mask,
    _expected_bars_per_session,
    _timeframe_minutes,
    _validate_session_bar_counts,
    BacktestService,
)
from src.models.backtest_config import BacktestConfig

TZ = "Asia/Kolkata"


def _two_day_bars():
    day1 = [pd.Timestamp(f"2024-01-01 09:{m:02d}", tz=TZ) for m in range(15, 20)]
    day2 = [pd.Timestamp(f"2024-01-02 09:{m:02d}", tz=TZ) for m in range(15, 20)]
    return day1 + day2


class TestEodExitMask:

    def test_bar_close_exits_at_session_last_bar(self):
        dt = _two_day_bars()
        mask = _build_eod_exit_mask(dt, len(dt), "bar_close", 0, 1,
                                    "09:15", "15:30", None)
        # last bar of day 1 = index 4; last bar of day 2 = index 9
        assert list(np.where(mask)[0]) == [4, 9]

    def test_bar_close_offset_bars_before_end(self):
        dt = _two_day_bars()
        mask = _build_eod_exit_mask(dt, len(dt), "bar_close", 1, 1,
                                    "09:15", "15:30", None)
        assert list(np.where(mask)[0]) == [3, 8]

    def test_timestamp_check_legacy(self):
        dt = [pd.Timestamp("2024-01-01 15:19", tz=TZ),
              pd.Timestamp("2024-01-01 15:20", tz=TZ),
              pd.Timestamp("2024-01-01 15:21", tz=TZ)]
        mask = _build_eod_exit_mask(dt, len(dt), "timestamp_check", 0, 1,
                                    "09:15", "15:30", time(15, 20))
        assert list(np.where(mask)[0]) == [1, 2]

    def test_bar_count_mode(self):
        # 09:15-15:30 = 375 minutes -> 375 bars for 1m. Use 375 bars in one day.
        dt = [pd.Timestamp("2024-01-01 09:15", tz=TZ) + pd.Timedelta(minutes=i)
              for i in range(375)]
        mask = _build_eod_exit_mask(dt, len(dt), "bar_count", 0, 1,
                                    "09:15", "15:30", None)
        # expected = 375 bars; exit at pos == 375 - 1 - 0 = 374
        assert list(np.where(mask)[0]) == [374]

    def test_empty_mask(self):
        mask = _build_eod_exit_mask([], 0, "bar_close", 0, 1,
                                    "09:15", "15:30", None)
        assert len(mask) == 0


class TestEodHelpers:

    def test_timeframe_minutes(self):
        cfg = SimpleNamespace(timeframe="5min")
        assert _timeframe_minutes(cfg) == 5
        cfg = SimpleNamespace(timeframe="1h")
        assert _timeframe_minutes(cfg) == 60
        cfg = SimpleNamespace(timeframe=None)
        assert _timeframe_minutes(cfg) == 1

    def test_expected_bars_exact_divisor(self):
        cfg = SimpleNamespace(session_open_time="09:15", session_close_time="15:30")
        # 375 minutes / 1 = 375
        assert _expected_bars_per_session(cfg, 1) == 375
        # 375 / 5 = 75
        assert _expected_bars_per_session(cfg, 5) == 75

    def test_expected_bars_non_divisor_returns_none(self):
        cfg = SimpleNamespace(session_open_time="09:15", session_close_time="15:30")
        # 375 / 60 is not integer -> None (no reliable expected count)
        assert _expected_bars_per_session(cfg, 60) is None

    def test_validate_session_bar_counts_no_crash(self, capsys):
        dt = [pd.Timestamp(f"2024-01-01 09:{m:02d}", tz=TZ) for m in range(15, 20)]
        # expected 375 but only 5 bars -> should warn, not raise
        _validate_session_bar_counts(dt, 375)
        out = capsys.readouterr().out
        assert "bar-count validation" in out


class _StubStrategy:
    def __init__(self, signals_df):
        self._signals = signals_df

    def generate_signals(self, data, config):
        return self._signals


def _flat_signals(n_bars=375, entry_idx=100):
    times = pd.date_range("2024-01-15 09:15", periods=n_bars, freq="1min", tz=TZ)
    close = np.full(n_bars, 22500.0)
    sig = np.zeros(n_bars)
    sig[entry_idx] = 1
    entry = np.full(n_bars, np.nan)
    entry[entry_idx] = close[entry_idx]
    sl = np.full(n_bars, np.nan)
    sl[entry_idx] = close[entry_idx] - 500
    tgt = np.full(n_bars, np.nan)
    tgt[entry_idx] = close[entry_idx] + 500
    return pd.DataFrame({
        "datetime": times,
        "open": np.full(n_bars, 22500.0),
        "high": np.full(n_bars, 22500.5),
        "low": np.full(n_bars, 22499.5),
        "close": close,
        "volume": np.full(n_bars, 1000.0),
        "signal": sig,
        "entry_price": entry,
        "stop_loss": sl,
        "target": tgt,
        "pattern": [""] * n_bars,
        "signal_reason": [""] * n_bars,
        "is_warmup": [False] * n_bars,
    })


class TestEodIntegration:

    def test_bar_close_exits_at_last_bar_of_session(self):
        df = _flat_signals()
        cfg = BacktestConfig(
            symbol="NIFTY", start_date="2024-01-15", end_date="2024-01-15",
            timeframe="1min", pre_backtest_data_validation=False,
            nan_guard_enabled=False, eod_close=True,
            eod_exit_mode="bar_close", eod_exit_bars_before_end=0,
        )
        trades, _ = BacktestService(_StubStrategy(df)).run(df, cfg)
        assert len(trades) == 1
        t = trades[0]
        assert t.reason == "EOD"
        assert t.exit_time == df["datetime"].iloc[-1]
        assert t.exit_price == df["close"].iloc[-1]

    def test_bar_close_offset_exits_early(self):
        df = _flat_signals()
        cfg = BacktestConfig(
            symbol="NIFTY", start_date="2024-01-15", end_date="2024-01-15",
            timeframe="1min", pre_backtest_data_validation=False,
            nan_guard_enabled=False, eod_close=True,
            eod_exit_mode="bar_close", eod_exit_bars_before_end=2,
        )
        trades, _ = BacktestService(_StubStrategy(df)).run(df, cfg)
        t = trades[0]
        # exits 2 bars before the last bar
        assert t.exit_time == df["datetime"].iloc[-3]

    def test_eod_close_disabled_leaves_trade_open(self):
        df = _flat_signals()
        cfg = BacktestConfig(
            symbol="NIFTY", start_date="2024-01-15", end_date="2024-01-15",
            timeframe="1min", pre_backtest_data_validation=False,
            nan_guard_enabled=False, eod_close=False,
        )
        trades, _ = BacktestService(_StubStrategy(df)).run(df, cfg)
        # no EOD close and no SL/TP hit -> trade remains open (no final close)
        assert len(trades) == 1
        assert trades[0].reason != "EOD"
