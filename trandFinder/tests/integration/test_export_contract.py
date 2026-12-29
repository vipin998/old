"""Export contract: additive signal columns and the five CSV consumers.

Plan task 3.7 / §6: new exported columns are additive only; verify
``strip_component_prefixes`` handles them and the five ``signals_<tf>.csv``
consumers (output_reporting, today_filter, state_population,
live_feed_helpers, sweep_finalize) remain unaffected.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from trading_engine.engine.live_feed_helpers import LiveFeedHelpersMixin
from trading_engine.engine.output_reporting import OutputReportingMixin
from trading_engine.engine.state_population import StatePopulationMixin
from trading_engine.engine.sweep_finalize import SweepFinalizeMixin
from trading_engine.engine.today_filter import TodayFilterMixin
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.utils.columns import (
    find_column_collisions,
    strip_component_prefixes,
)

ADDITIVE_COLUMNS = [
    # raw labels + detected flags + reasons + clearing diagnostics
    "bullish_pattern_raw",
    "bearish_pattern_raw",
    "bull_pin_detected",
    "bull_engulfing_detected",
    "bull_big_body_detected",
    "bear_pin_detected",
    "bear_engulfing_detected",
    "bear_big_body_detected",
    "bullish_pattern_rejection_reason",
    "bearish_pattern_rejection_reason",
    "bull_position_cleared",
    "bear_position_cleared",
    "bull_atr_cleared",
    "bear_atr_cleared",
    "ohlc_valid",
    "bullish_pattern_valid",
    "bearish_pattern_valid",
    # ORB availability
    "orb_high_raw",
    "orb_low_raw",
    "orb_available",
    "orb_window_complete",
    # decision-engine diagnostics
    "candidate_direction",
    "signal_stage",
    "signal_executable",
    "signal_block_reason",
    "entry_method",
    "feature_available_at",
    "legacy_signal",
    "proposed_signal",
    # quality evidence columns
    "body_atr_ratio",
    "range_atr_ratio",
    "big_body_ratio",
    "close_location",
    "engulf_body_ratio",
    "upper_wick_frac",
    "lower_wick_frac",
    "above_pct_ema_fast",
    "below_pct_ema_fast",
    "above_pct_ema_slow",
    "below_pct_ema_slow",
    "close_distance_ema_atr",
    "body_low_distance_ema_atr",
    "body_high_distance_ema_atr",
]


def _snapshot_frame() -> pd.DataFrame:
    n = 3
    df = pd.DataFrame(
        {
            "datetime": [
                "2026-12-20 15:29:00+05:30",
                "2026-12-21 09:20:00+05:30",
                "2026-12-21 09:25:00+05:30",
            ],
            "open": [100.0, 101.0, 101.0],
            "high": [101.0, 102.0, 102.0],
            "low": [99.0, 100.0, 100.5],
            "close": [100.5, 101.5, 101.8],
            "volume": [1000.0, 1100.0, 1200.0],
            "ema_fast": [100.2, 101.2, 101.5],
            "ema_slow": [99.8, 100.8, 101.1],
            "ema_fast_slope_deg": [10.0, 12.0, 8.0],
            "ema_slow_slope_deg": [5.0, 6.0, 4.0],
            "atr": [2.0, 1.8, 1.7],
            "signal": [0, 1, 0],
            "entry_price": [0.0, 101.5, 0.0],
            "stop_loss": [0.0, 100.0, 0.0],
            "target": [0.0, 104.0, 0.0],
            "pattern": ["", "Bullish Pin Bar", ""],
            "bullish_pattern": ["", "Bullish Pin Bar", ""],
            "bearish_pattern": ["", "", ""],
        }
    )
    # Additive columns with representative values.
    additive = {
        "bullish_pattern_raw": ["", "Bullish Pin Bar", ""],
        "bearish_pattern_raw": ["", "", ""],
        "bull_pin_detected": [False, True, False],
        "bull_engulfing_detected": [False, False, False],
        "bull_big_body_detected": [False, False, False],
        "bear_pin_detected": [False, False, False],
        "bear_engulfing_detected": [False, False, False],
        "bear_big_body_detected": [False, False, False],
        "bullish_pattern_rejection_reason": [
            "", "", "EMA_EXTENSION|ATR_BELOW_FLOOR"
        ],
        "bearish_pattern_rejection_reason": ["", "", ""],
        "bull_position_cleared": [False, False, True],
        "bear_position_cleared": [False, False, False],
        "bull_atr_cleared": [False, False, False],
        "bear_atr_cleared": [False, False, False],
        "ohlc_valid": [True, True, True],
        "bullish_pattern_valid": [False, True, False],
        "bearish_pattern_valid": [False, False, False],
        "orb_high_raw": [102.0, 102.0, 102.0],
        "orb_low_raw": [100.0, 100.0, 100.0],
        "orb_available": [False, False, True],
        "orb_window_complete": [True, True, True],
        "candidate_direction": [0, 1, 0],
        "signal_stage": ["NO_SIGNAL", "CONFIRMED", "NO_SIGNAL"],
        "signal_executable": [False, True, False],
        "signal_block_reason": ["", "", ""],
        "entry_method": ["", "CANDLE_PATTERN", ""],
        "feature_available_at": ["", "2026-12-21 09:20:00+05:30", ""],
        "legacy_signal": [0, 1, 0],
        "proposed_signal": [0, 1, 0],
        "body_atr_ratio": [1.0, 1.0, 0.5],
        "range_atr_ratio": [1.0, 1.1, 0.9],
        "big_body_ratio": [1.0, 1.0, 1.0],
        "close_location": [0.75, 0.75, 0.8],
        "engulf_body_ratio": [1.0, 1.0, 1.0],
        "upper_wick_frac": [0.2, 0.2, 0.1],
        "lower_wick_frac": [0.6, 0.6, 0.1],
        "above_pct_ema_fast": [80.0, 80.0, 80.0],
        "below_pct_ema_fast": [0.0, 0.0, 0.0],
        "above_pct_ema_slow": [80.0, 80.0, 80.0],
        "below_pct_ema_slow": [0.0, 0.0, 0.0],
        "close_distance_ema_atr": [0.15, 0.15, 0.15],
        "body_low_distance_ema_atr": [0.1, 0.1, 0.1],
        "body_high_distance_ema_atr": [0.3, 0.3, 0.3],
    }
    assert set(additive) == set(ADDITIVE_COLUMNS)
    for col, values in additive.items():
        assert len(values) == n
        df[col] = values
    return df


def _write_snapshot(directory: Path, df: pd.DataFrame | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "signals_1min.csv"
    (df if df is not None else _snapshot_frame()).to_csv(path, index=False)
    return path


def _config() -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY",
        start_date="2026-12-21",
        end_date="2026-12-21",
        timeframe=TimeFrame.M1,
        selected_timeframes=[TimeFrame.M1],
        session_metadata_in_csv=False,
    )


def test_strip_component_prefixes_handles_additive_columns():
    snapshot = _snapshot_frame()
    stripped = strip_component_prefixes(snapshot)
    assert list(stripped.columns) == list(snapshot.columns)
    assert not find_column_collisions(list(snapshot.columns))

    # Known prefix stripping still works alongside additive columns without
    # dropping or renaming any of them.
    with_prefix = snapshot.copy()
    with_prefix["ema_strategy_custom_metric"] = 1.0
    out = strip_component_prefixes(with_prefix)
    assert "custom_metric" in out.columns
    assert "ema_strategy_custom_metric" not in out.columns
    for col in ADDITIVE_COLUMNS:
        assert col in out.columns


def test_output_reporting_build_latest_values_ignores_additive_columns(
    tmp_path,
) -> None:
    export_dir = tmp_path / "export"
    _write_snapshot(export_dir)
    mixin = OutputReportingMixin()
    latest = mixin._build_latest_values(str(export_dir), _config())
    assert len(latest) == 1
    row = latest.iloc[0]
    assert row["timeframe"] == "1min"
    assert row["close"] == pytest.approx(101.8)
    assert row["last_signal"] == "BUY"
    assert "09:20" in row["last_signal_time"]
    assert (export_dir / "latest_values.csv").exists()


class _TodayHarness(TodayFilterMixin):
    def _config_target_date(self, config, target_date=None):
        return target_date


def test_today_filter_preserves_additive_columns(tmp_path) -> None:
    export_dir = tmp_path / "export"
    _write_snapshot(export_dir)
    trades = pd.DataFrame(
        {
            "entry_time": [
                "2026-12-20 15:29:00+05:30",
                "2026-12-21 09:20:00+05:30",
            ],
            "exit_time": ["2026-12-20 15:30:00+05:30", ""],
            "pnl": [10.0, 0.0],
            "trade_type": ["BUY", "BUY"],
        }
    )
    trades_by_tf = {"1min": trades}
    harness = _TodayHarness()
    harness._filter_to_today(
        str(export_dir),
        trades_by_tf,
        target_date=date(2026, 12, 21),
        config=_config(),
    )
    assert len(trades_by_tf["1min"]) == 1
    assert trades_by_tf["1min"].iloc[0]["entry_time"].startswith("2026-12-21")

    filtered_sig = pd.read_csv(export_dir / "signals_1min.csv", comment="#")
    assert len(filtered_sig) == 2
    assert filtered_sig["datetime"].astype(str).str.startswith(
        "2026-12-21"
    ).all()
    for col in ADDITIVE_COLUMNS:
        assert col in filtered_sig.columns


def test_state_population_reads_additive_columns(tmp_path) -> None:
    export_dir = tmp_path / "export"
    _write_snapshot(export_dir)
    state = {"executed_signals": [], "signal_info": {"state": "CONFIRMED"}}
    winner = {"label": "Quick", "preset": "10", "best_tf": "1min"}
    StatePopulationMixin()._state_from_signals(
        state, winner, str(export_dir), "1min",
        allow_long=True, allow_short=True, open_age_cutoff=None,
    )
    assert len(state["executed_signals"]) == 1
    entry = state["executed_signals"][0]
    assert entry["key"] == "2026-12-21 09:20:00+05:30|1|101.5"
    assert entry["state"] == "CONFIRMED"


def test_live_feed_helpers_latest_close_with_additive_columns(tmp_path) -> None:
    export_dir = tmp_path / "export"
    _write_snapshot(export_dir)
    close = LiveFeedHelpersMixin()._latest_close_for_tf(
        str(export_dir), "1min"
    )
    assert close == pytest.approx(101.8)


class _SweepFinalizeHarness(SweepFinalizeMixin):
    def __init__(self, winner_row: dict) -> None:
        self._winner_row = winner_row

    def _safe_float(self, value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _update_preset_winner_history(
        self, state_dir, snapshot_winner_key, live_mode,
        winner_closed_trades=0,
    ):
        return {str(snapshot_winner_key): 1}

    def _apply_stability_engine_to_results(
        self, snapshot_ranked, base_dir=None, live_mode=False
    ):
        return pd.DataFrame([self._winner_row])

    def _now(self) -> datetime:
        return datetime(2026, 12, 21, 12, 0, 0)

    def _write_comparison_csv_with_boundaries(self, path, compare_df):
        pd.DataFrame(compare_df).to_csv(path, index=False)

    def _date_str(self) -> str:
        return "20261221"

    def _write_backtest_execution_state(self, base_dir, per_day_date, config):
        return None


def test_sweep_finalize_copies_signals_with_additive_columns(tmp_path) -> None:
    src_dir = tmp_path / "winner_export"
    src_path = _write_snapshot(src_dir)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    winner_row = {
        "preset": "10",
        "label": "Quick",
        "status": "OK",
        "smoothed_score": 0.5,
        "size_multiplier": 1.0,
        "best_tf": "1min",
        "total_closed_pnl": 100.0,
        "wr_20": 55.0,
        "pf_20": 1.5,
        "expectancy_20": 5.0,
        "current_dd": 10.0,
        "loss_streak": 0,
        "status_reason": "ok",
        "times_first": 1,
        "export_dir": str(src_dir),
        "profit_factor": 1.5,
        "win_rate_pct": 55.0,
        "total_pnl": 100.0,
        "total_trades": 2,
    }
    harness = _SweepFinalizeHarness(winner_row)
    harness._finalize_preset_sweep(
        results=[dict(winner_row)],
        open_positions_all=[],
        base_config=_config(),
        live_mode=False,
        per_day_date=date(2026, 12, 21),
        per_scan_side_effects=True,
        base_dir=str(base_dir),
        state_dir=str(base_dir),
    )
    dst_path = base_dir / "live_20261221" / "signals_1min.csv"
    assert dst_path.exists()
    src_df = pd.read_csv(src_path, comment="#")
    dst_df = pd.read_csv(dst_path, comment="#")
    assert list(dst_df.columns) == list(src_df.columns)
    for col in ADDITIVE_COLUMNS:
        assert col in dst_df.columns
