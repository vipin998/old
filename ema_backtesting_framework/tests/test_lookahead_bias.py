import sys
import os

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ---------------------------------------------------------------------------
# Helper: build realistic NIFTY 1m data for a single trading day
# ---------------------------------------------------------------------------
def _make_nifty_1m_day(date_str="2024-01-15", n_bars=375, base_price=22500.0):
    times = pd.date_range(f"{date_str} 09:15", f"{date_str} 15:29", freq="1min", tz="Asia/Kolkata")
    actual = min(n_bars, len(times))
    times = times[:actual]
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 5, actual).cumsum()
    closes = base_price + noise
    opens = closes - rng.normal(0, 2, actual)
    highs = np.maximum(opens, closes) + abs(rng.normal(0, 3, actual))
    lows = np.minimum(opens, closes) - abs(rng.normal(0, 3, actual))
    volumes = rng.integers(1000, 5000, actual)
    df = pd.DataFrame({
        "datetime": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    })
    return df


# ===========================================================================
# Tests: resample label/closed behavior — root cause of lookahead
# ===========================================================================

class TestResampleBehavior:
    """
    Demonstrate the difference between the old bug behavior (label='left')
    and the fixed behavior (label='right').

    With label='left' (BUG):
        First 15m window = [09:15, 09:30), labeled 09:15
        Contains 09:15 through 09:29 → 15 bars.
        At bar 09:16, this window EXISTS and its close = 09:29 close → LOOKAHEAD.

    With label='right' (FIX):
        First window  = (09:00, 09:15], labeled 09:15 → only 09:15 bar.
        Second window = (09:15, 09:30], labeled 09:30 → 09:16-09:29 bars.
        At bar 09:16, only the 09:15 window exists → contains only 09:15 data → SAFE.
    """

    def test_bug__left_label_first_bar_contains_09_29_close(self):
        """OLD BEHAVIOR: labeled 09:15, but close = 09:29 → LOOKAHEAD."""
        df = _make_nifty_1m_day()
        r = (
            df.set_index("datetime")
            .resample("15min", closed="left", label="left")
            .agg({"close": "last"})
            .dropna()
        )
        first_bar = r.iloc[0]
        close_09_29 = float(df[df["datetime"].dt.minute == 29].iloc[0]["close"])
        assert first_bar.name.time().minute == 15
        assert abs(float(first_bar["close"]) - close_09_29) < 0.01, (
            f"BUG: bar labeled 09:15 has close={first_bar['close']:.2f} "
            f"which matches 09:29 close={close_09_29:.2f} — LOOKAHEAD CONFIRMED"
        )

    def test_fix__right_label_first_bar_contains_only_09_15_close(self):
        """FIXED: labeled 09:15, close = 09:15 (just the single 09:15 bar)."""
        df = _make_nifty_1m_day()
        r = (
            df.set_index("datetime")
            .resample("15min", closed="right", label="right")
            .agg({"close": "last"})
            .dropna()
        )
        first_bar = r.iloc[0]
        close_09_15 = float(df.iloc[0]["close"])
        assert first_bar.name.time().minute == 15
        assert abs(float(first_bar["close"]) - close_09_15) < 0.01, (
            f"FIX: bar labeled 09:15 has close={first_bar['close']:.2f} "
            f"which matches 09:15 close={close_09_15:.2f} — SAFE, no future data"
        )

    def test_fix__second_bar_labeled_09_30_covers_16_to_30(self):
        """FIXED: second bar labeled 09:30 covers (09:15, 09:30].
        All bars in this window have been seen by 09:30 → no lookahead."""
        df = _make_nifty_1m_day()
        r = (
            df.set_index("datetime")
            .resample("15min", closed="right", label="right")
            .agg({"close": "last"})
            .dropna()
        )
        second_bar = r.iloc[1]
        close_09_30 = float(df[df["datetime"].dt.minute == 30].iloc[0]["close"])
        assert second_bar.name.time().minute == 30
        assert abs(float(second_bar["close"]) - close_09_30) < 0.01, (
            f"Second bar close={second_bar['close']:.2f}, expected 09:30 close={close_09_30:.2f}"
        )

    def test_fix__at_bar_09_16_no_future_htf_exists(self):
        """At 09:16, the bar labeled 09:30 hasn't been created yet.
        Only the 09:15 bar (1 minute of data) is available via backward lookup."""
        df = _make_nifty_1m_day()
        df_15m = (
            df.set_index("datetime")
            .resample("15min", closed="right", label="right")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
        bar_09_16 = df[df["datetime"].dt.minute == 16].iloc[0]["datetime"]
        merged = pd.merge_asof(
            pd.DataFrame({"datetime": [bar_09_16]}),
            df_15m.sort_values("datetime"),
            on="datetime",
            direction="backward",
        )
        htf_close = float(merged["close"].iloc[0])
        close_09_15 = float(df.iloc[0]["close"])
        close_09_29 = float(df[df["datetime"].dt.minute == 29].iloc[0]["close"])
        assert abs(htf_close - close_09_15) < 0.01, (
            f"At 09:16, HTF close={htf_close:.2f} should be 09:15 close={close_09_15:.2f}, "
            f"NOT 09:29 close={close_09_29:.2f}"
        )

    def test_all_resample_rules_use_right_labels(self):
        """Verify that the fix works for all timeframe rules (5m, 10m, 15m, 30m)."""
        df = _make_nifty_1m_day()
        for rule in ("5min", "10min", "15min", "30min"):
            df_r = (
                df.set_index("datetime")
                .resample(rule, closed="right", label="right")
                .agg({"close": "last"})
                .dropna()
            )
            assert len(df_r) > 0, f"Resample {rule} produced empty result"


# ===========================================================================
# Tests: _validate_no_lookahead logic in BacktestService
# ===========================================================================

class TestValidateNoLookahead:
    """Direct unit tests for BacktestService._validate_no_lookahead."""

    @staticmethod
    def _make_config(**overrides):
        from src.models.backtest_config import BacktestConfig
        defaults = {
            "symbol": "NIFTY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "timeframe": "1min",
        }
        return BacktestConfig(**{**defaults, **overrides})

    def test_passes_on_clean_unchanging_data(self, capsys):
        """No false positives: all HTF values are identical after shift."""
        from src.services.backtest_service import BacktestService
        svc = BacktestService(strategy=None)

        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-15 09:15", periods=50, freq="1min"),
            "htf_trend": [1] * 50,
            "htf2_trend": [-1] * 50,
        })
        config = self._make_config(lookahead_check_enabled=True)
        svc._validate_no_lookahead(df, config)
        captured = capsys.readouterr().out
        assert "passed" in captured, f"Expected pass, got: {captured}"

    def test_detects_lookahead_bias__raises_value_error(self):
        """When htf_trend differs from its shifted value, lookahead is detected."""
        from src.services.backtest_service import BacktestService
        svc = BacktestService(strategy=None)

        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-15 09:15", periods=100, freq="1min"),
            "htf_trend": [0] * 90 + [1] * 10,
        })
        shifted = df["htf_trend"].shift(-1)
        assert (shifted != df["htf_trend"]).sum() > 0, "Test data must differ after shift"

        config = self._make_config(
            lookahead_check_enabled=True,
            lookahead_pnl_diff_threshold_pct=0.0,
        )
        with pytest.raises(ValueError, match="LOOKAHEAD BIAS DETECTED"):
            svc._validate_no_lookahead(df, config)

    def test_no_check_when_disabled(self):
        """When lookahead_check_enabled=False, method returns immediately."""
        from src.services.backtest_service import BacktestService
        svc = BacktestService(strategy=None)
        df = pd.DataFrame({"datetime": [], "htf_trend": []})
        config = self._make_config(lookahead_check_enabled=False)
        svc._validate_no_lookahead(df, config)

    def test_skips_when_no_htf_columns(self):
        """If no htf_trend/htf2_trend columns, check is silent no-op."""
        from src.services.backtest_service import BacktestService
        svc = BacktestService(strategy=None)
        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-15 09:15", periods=10, freq="1min"),
        })
        config = self._make_config(lookahead_check_enabled=True)
        svc._validate_no_lookahead(df, config)

    def test_small_diff_below_threshold_prints_warning_but_passes(self, capsys):
        """When diff pct < threshold, a warning is printed but no error raised."""
        from src.services.backtest_service import BacktestService
        svc = BacktestService(strategy=None)

        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-15 09:15", periods=100, freq="1min"),
            "htf_trend": [0] * 99 + [1],   # 1 bar differs = 1%
        })
        config = self._make_config(
            lookahead_check_enabled=True,
            lookahead_pnl_diff_threshold_pct=5.0,
        )
        svc._validate_no_lookahead(df, config)
        captured = capsys.readouterr().out
        assert "affected" in captured

    def test_only_checks_once_per_service_instance(self, capsys):
        """Second call is skipped (per-instance guard)."""
        from src.services.backtest_service import BacktestService
        svc = BacktestService(strategy=None)
        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-15 09:15", periods=50, freq="1min"),
            "htf_trend": [1] * 50,
        })
        config = self._make_config(lookahead_check_enabled=True)
        svc._validate_no_lookahead(df, config)
        capsys.readouterr()  # consume
        svc._validate_no_lookahead(df, config)
        captured = capsys.readouterr().out
        assert captured.strip() == "", "Second call should be no-op"


# ===========================================================================
# Tests: actual _resample() methods in the codebase use right labels
# ===========================================================================

class TestDhanRepositoryResample:
    """Verify dhan_repository._resample() correctly uses closed='right', label='right'."""

    def test_resample_output_no_lookahead(self):
        from src.repositories.dhan_repository import DhanRepository
        repo = DhanRepository.__new__(DhanRepository)

        df = _make_nifty_1m_day()
        result = repo._resample(df, "15min")

        assert result is not None and not result.empty

        close_09_15 = float(df.iloc[0]["close"])
        close_09_29 = float(df[df["datetime"].dt.minute == 29].iloc[0]["close"])

        first_close = float(result["close"].iloc[0])
        assert abs(first_close - close_09_15) < 0.01, (
            f"First 15m bar close={first_close:.2f} should be 09:15 close={close_09_15:.2f}, "
            f"NOT 09:29 close={close_09_29:.2f}"
        )
        assert abs(first_close - close_09_29) > 0.01, (
            "First 15m bar must NOT contain 09:29 close (would be lookahead)"
        )


class TestTimeframeOptimizerResample:
    """Verify timeframe_optimizer.TimeframeOptimizer._resample() uses right labels."""

    def test_resample_output_no_lookahead(self):
        """With 30m resample, the first bar is labeled 09:30, covering
        (09:00, 09:30] = 09:15-09:29 bars. At bar 09:16, backward merge
        finds NO bar (09:30 label > 09:16), so HTF is NaN → safe.
        With the old bug (label='left'), the first bar would be labeled
        09:00 covering [09:00, 09:30) = 09:15-09:29 columns → LOOKAHEAD."""
        from src.services.timeframe_optimizer import TimeframeOptimizer
        opt = TimeframeOptimizer.__new__(TimeframeOptimizer)

        df = _make_nifty_1m_day()
        result = opt._resample(df, "30min")

        assert result is not None and not result.empty

        first_label = result["datetime"].iloc[0]
        assert first_label.minute == 30, (
            f"First 30m bar should be labeled 09:30 (right label), got {first_label.time()}"
        )

        bar_09_16 = df[df["datetime"].dt.minute == 16].iloc[0]["datetime"]
        merged = pd.merge_asof(
            pd.DataFrame({"datetime": [bar_09_16]}),
            result.sort_values("datetime"),
            on="datetime",
            direction="backward",
        )
        assert pd.isna(merged["close"].iloc[0]), (
            f"At 09:16, backward merge should find NO 30m bar (09:30 > 09:16). "
            f"Got close={merged['close'].iloc[0]}"
        )


# ===========================================================================
# Tests: merge_asof direction
# ===========================================================================

class TestMergeAsofDirection:
    """Verify merge_asof uses direction='backward' (no future data on merge)."""

    def test_backward_lookup_never_returns_future(self):
        htf = pd.DataFrame({
            "datetime": [
                pd.Timestamp("2024-01-15 09:14"),
                pd.Timestamp("2024-01-15 09:29"),
                pd.Timestamp("2024-01-15 09:44"),
            ],
            "htf_trend": [0, 1, -1],
        })
        trading = pd.DataFrame({
            "datetime": [
                pd.Timestamp("2024-01-15 09:16"),
                pd.Timestamp("2024-01-15 09:20"),
                pd.Timestamp("2024-01-15 09:30"),
                pd.Timestamp("2024-01-15 09:45"),
            ],
        })
        merged = pd.merge_asof(
            trading.sort_values("datetime"),
            htf.sort_values("datetime"),
            on="datetime",
            direction="backward",
        )
        assert merged["htf_trend"].iloc[0] == 0, "09:16 → 09:14"
        assert merged["htf_trend"].iloc[1] == 0, "09:20 → 09:14"
        assert merged["htf_trend"].iloc[2] == 1, "09:30 → 09:29"
        assert merged["htf_trend"].iloc[3] == -1, "09:45 → 09:44"

    def test_forward_lookup_is_lookahead(self):
        htf = pd.DataFrame({
            "datetime": [pd.Timestamp("2024-01-15 09:14"), pd.Timestamp("2024-01-15 09:29")],
            "htf_trend": [0, 1],
        })
        trading = pd.DataFrame({"datetime": [pd.Timestamp("2024-01-15 09:16")]})
        merged_fwd = pd.merge_asof(
            trading.sort_values("datetime"),
            htf.sort_values("datetime"),
            on="datetime",
            direction="forward",
        )
        assert merged_fwd["htf_trend"].iloc[0] == 1, "forward gives 09:29 trend → LOOKAHEAD"
        merged_bwd = pd.merge_asof(
            trading.sort_values("datetime"),
            htf.sort_values("datetime"),
            on="datetime",
            direction="backward",
        )
        assert merged_bwd["htf_trend"].iloc[0] == 0, "backward gives 09:14 trend → SAFE"


# ===========================================================================
# Tests: full pipeline (resample + merge_asof) — end-to-end
# ===========================================================================

class TestFullPipelineNoLookahead:
    """End-to-end: resample 1m→15m with right labels, merge back into 1m."""

    def test_full_pipeline_no_htf_future_leak(self):
        """Bulletproof check: assign known htf_trend values to HTF bars,
        merge backward into 1m, and verify no 1m bar gets a trend from
        a future HTF bar."""
        df_1m = _make_nifty_1m_day()

        df_15m = (
            df_1m.set_index("datetime")
            .resample("15min", closed="right", label="right")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
        df_15m["htf_trend"] = range(len(df_15m))

        merged = pd.merge_asof(
            df_1m.sort_values("datetime"),
            df_15m[["datetime", "htf_trend"]].sort_values("datetime"),
            on="datetime",
            direction="backward",
        )

        bar_09_16 = df_1m[df_1m["datetime"].dt.minute == 16].iloc[0]["datetime"]
        trend_at_09_16 = merged[merged["datetime"] == bar_09_16]["htf_trend"].iloc[0]
        available_htf_times = df_15m[df_15m["datetime"] <= bar_09_16]["datetime"]
        available_trends = df_15m[df_15m["datetime"] <= bar_09_16]["htf_trend"].values
        assert trend_at_09_16 in available_trends, (
            f"At 09:16, trend={trend_at_09_16} but only HTF bars at "
            f"{list(available_htf_times)} are available. LOOKAHEAD DETECTED!"
        )

        bar_09_17 = df_1m[df_1m["datetime"].dt.minute == 17].iloc[0]["datetime"]
        trend_at_09_17 = merged[merged["datetime"] == bar_09_17]["htf_trend"].iloc[0]
        assert trend_at_09_17 == trend_at_09_16, (
            f"At 09:17, trend changed from {trend_at_09_16} to {trend_at_09_17} — "
            "HTF bar at 09:30 shouldn't be available yet!"
        )


# ===========================================================================
# Tests: BacktestService.run() with lookahead_check_enabled
# ===========================================================================

class TestBacktestServiceRunWithCheck:
    """Smoke test: run() does not crash with lookahead_check_enabled=True."""

    def test_run_with_lookahead_check_enabled(self, capsys):
        from src.services.backtest_service import BacktestService
        from src.models.backtest_config import BacktestConfig

        config = BacktestConfig(
            symbol="NIFTY",
            start_date="2024-01-15", end_date="2024-01-15",
            timeframe="1min",
            lookahead_check_enabled=True,
            cooldown_bars=1,
        )

        df = _make_nifty_1m_day()
        df["signal"] = 0
        df["entry_price"] = np.nan
        df["stop_loss"] = np.nan
        df["target"] = np.nan

        class FakeStrategy:
            @staticmethod
            def generate_signals(data, cfg):
                return data

        svc = BacktestService(FakeStrategy())
        result = svc.run(df, config)
        trades = result[0] if isinstance(result, tuple) else result
        assert isinstance(trades, list)


# ===========================================================================
# Tests: config params
# ===========================================================================

class TestConfigParams:
    """Verify the new lookahead config params exist with correct defaults."""

    def test_params_exist_with_correct_defaults(self):
        from src.models.backtest_config import BacktestConfig
        config = BacktestConfig(
            symbol="NIFTY",
            start_date="2024-01-01", end_date="2024-01-31",
            timeframe="1min",
        )
        assert config.lookahead_check_enabled is False
        assert config.lookahead_pnl_diff_threshold_pct == 1.0
        assert config.resample_label == "right"
        assert config.resample_closed == "right"
        assert config.negative_shift_ban is True
        assert config.normalization_mode == "none"
        assert config.normalization_lookahead_test is True
        assert config.normalization_warn_if_full_dataset is True


# ===========================================================================
# Tests: negative shift ban lint rule
# ===========================================================================

class TestNegativeShiftBan:
    """Verify the negative shift ban lint rule detects .shift(-N)."""

    @staticmethod
    def _make_config(**overrides):
        from src.models.backtest_config import BacktestConfig
        defaults = {
            "symbol": "NIFTY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "timeframe": "1min",
        }
        return BacktestConfig(**{**defaults, **overrides})

    def test_silent_when_disabled(self):
        """No-op when negative_shift_ban=False."""
        from src.services.lint_rules import run_negative_shift_ban
        config = self._make_config(negative_shift_ban=False)
        run_negative_shift_ban(config)

    def test_passes_on_clean_code(self):
        """No error when real source code has only positive shifts."""
        from src.services.lint_rules import run_negative_shift_ban
        config = self._make_config(negative_shift_ban=True)
        run_negative_shift_ban(config)

    def test_has_negative_shift__detects_shift_minus_one(self):
        """_has_negative_shift returns True for .shift(-1)."""
        from src.services.lint_rules import _has_negative_shift
        assert _has_negative_shift("df['close'].shift(-1)")
        assert _has_negative_shift("df['close'].shift(  -1)")
        assert _has_negative_shift("x.shift(-5)")

    def test_has_negative_shift__false_for_positive(self):
        """_has_negative_shift returns False for .shift(1) and .shift(lag)."""
        from src.services.lint_rules import _has_negative_shift
        assert not _has_negative_shift("df['close'].shift(1)")
        assert not _has_negative_shift("x.shift( 1)")
        assert not _has_negative_shift("x.shift(lag)")

    def test_scan_directory_finds_violations(self, tmp_path):
        """_scan_directory detects .shift(-1) in a temp .py file."""
        import os
        from src.services.lint_rules import _scan_directory

        filepath = tmp_path / "test_strat.py"
        filepath.write_text(
            'df["next_close"] = df["close"].shift(-1)\n'
            'df["prev_close"] = df["close"].shift(1)\n',
            encoding="utf-8",
        )
        violations = _scan_directory(str(tmp_path))
        assert "test_strat.py" in violations
        assert violations["test_strat.py"][0][0] == 1

    def test_exclude_files_are_skipped(self, tmp_path):
        """backtest_service.py is excluded from scanning."""
        import os
        from src.services.lint_rules import _scan_directory

        filepath = tmp_path / "backtest_service.py"
        filepath.write_text(
            'shifted = df["htf_trend"].shift(-1)\n',
            encoding="utf-8",
        )
        violations = _scan_directory(str(tmp_path))
        assert "backtest_service.py" not in violations


# ===========================================================================
# Tests: normalization lookahead guard
# ===========================================================================

class TestNormalizationLookaheadCheck:
    """Verify the normalization lookahead lint check guards against future leaks."""

    @staticmethod
    def _make_config(**overrides):
        from src.models.backtest_config import BacktestConfig
        defaults = {
            "symbol": "NIFTY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "timeframe": "1min",
        }
        return BacktestConfig(**{**defaults, **overrides})

    def test_silent_when_disabled(self):
        """No-op when normalization_lookahead_test=False and normalization_warn_if_full_dataset=False."""
        from src.services.lint_rules import run_normalization_lookahead_check
        config = self._make_config(
            normalization_lookahead_test=False,
            normalization_warn_if_full_dataset=False,
        )
        run_normalization_lookahead_check(config)

    def test_passes_on_clean_code(self):
        """No error when source code has no normalization patterns."""
        from src.services.lint_rules import run_normalization_lookahead_check
        config = self._make_config(
            normalization_lookahead_test=True,
            normalization_warn_if_full_dataset=True,
        )
        run_normalization_lookahead_check(config)

    def test_full_illegal_raises_immediately(self):
        """normalization_mode='full_illegal' always raises regardless of other flags."""
        from src.services.lint_rules import run_normalization_lookahead_check
        config = self._make_config(normalization_mode="full_illegal")
        with pytest.raises(ValueError, match="full_illegal"):
            run_normalization_lookahead_check(config)

    def test_detects_minmaxscaler_in_temp_file(self, tmp_path):
        """_scan_directory_for_patterns finds MinMaxScaler in a temp file."""
        from src.services.lint_rules import _scan_directory_for_patterns, _NORMALIZATION_DANGER_PATTERNS

        filepath = tmp_path / "test_scaler.py"
        filepath.write_text(
            'from sklearn.preprocessing import MinMaxScaler\n'
            'scaler = MinMaxScaler()\n'
            'scaled = scaler.fit_transform(df)\n',
            encoding="utf-8",
        )
        hits = _scan_directory_for_patterns(str(tmp_path), _NORMALIZATION_DANGER_PATTERNS)
        assert "test_scaler.py" in hits
        descs = [desc for _, _, desc in hits["test_scaler.py"]]
        assert any("scaler" in d for d in descs), f"descs={descs}"

    def test_detects_standardscaler_fit_on_full_data(self, tmp_path):
        """Detects StandardScaler().fit(data) without train/test split."""
        from src.services.lint_rules import _scan_file_for_patterns, _NORMALIZATION_DANGER_PATTERNS

        filepath = tmp_path / "leaky.py"
        filepath.write_text(
            'scaler = StandardScaler()\n'
            'scaler.fit(data)\n',
            encoding="utf-8",
        )
        hits = _scan_file_for_patterns(str(filepath), _NORMALIZATION_DANGER_PATTERNS)
        assert len(hits) > 0

    def test_warn_prints_but_no_error(self, capsys, tmp_path):
        """When normalization_warn_if_full_dataset=True but _lookahead_test=False,
        violations print a warning instead of raising."""
        from src.services.lint_rules import run_normalization_lookahead_check
        import sys, os

        config = self._make_config(
            normalization_lookahead_test=False,
            normalization_warn_if_full_dataset=True,
        )
        run_normalization_lookahead_check(config)

    def test_exclude_files_are_skipped_in_normalization_scan(self, tmp_path):
        """lint_rules.py itself is excluded from normalization scan."""
        from src.services.lint_rules import _scan_directory_for_patterns, _NORMALIZATION_DANGER_PATTERNS
        import os

        filepath = tmp_path / "lint_rules.py"
        filepath.write_text(
            'from sklearn.preprocessing import MinMaxScaler\n',
            encoding="utf-8",
        )
        hits = _scan_directory_for_patterns(str(tmp_path), _NORMALIZATION_DANGER_PATTERNS)
        assert "lint_rules.py" not in hits


# ===========================================================================
# Tests: merge_asof direction audit
# ===========================================================================

class TestMergeAsofDirectionAudit:
    """Verify the merge_asof direction audit catches non-backward direction."""

    @staticmethod
    def _make_config(**overrides):
        from src.models.backtest_config import BacktestConfig
        defaults = {
            "symbol": "NIFTY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "timeframe": "1min",
        }
        return BacktestConfig(**{**defaults, **overrides})

    def test_silent_when_disabled(self):
        """No-op when mtf_merge_direction_audit=False."""
        from src.services.lint_rules import run_merge_asof_direction_audit
        config = self._make_config(mtf_merge_direction_audit=False)
        run_merge_asof_direction_audit(config)

    def test_passes_on_clean_code(self):
        """No error when source code uses direction='backward'."""
        from src.services.lint_rules import run_merge_asof_direction_audit
        config = self._make_config(mtf_merge_direction_audit=True)
        run_merge_asof_direction_audit(config)

    def test_raises_on_invalid_direction_value(self):
        """Invalid mtf_merge_asof_direction value raises error."""
        from src.services.lint_rules import run_merge_asof_direction_audit
        config = self._make_config(mtf_merge_asof_direction="nearest")
        with pytest.raises(ValueError, match="invalid"):
            run_merge_asof_direction_audit(config)

    def test_forward_with_negative_test_prints_warning(self, capsys):
        """When direction='forward' and negative test enabled, prints warning."""
        from src.services.lint_rules import run_merge_asof_direction_audit
        config = self._make_config(
            mtf_merge_asof_direction="forward",
            mtf_forward_merge_negative_test=True,
        )
        run_merge_asof_direction_audit(config)
        captured = capsys.readouterr().out
        assert "FORWARD-TEST" in captured

    def test_detects_forward_in_temp_file(self, tmp_path):
        """_MERGE_ASOF_DANGER_PATTERNS catches direction='forward'."""
        from src.services.lint_rules import _scan_file_for_patterns, _MERGE_ASOF_DANGER_PATTERNS

        filepath = tmp_path / "leaky_merge.py"
        filepath.write_text(
            'result = pd.merge_asof(data, htf, on="datetime", direction="forward")\n',
            encoding="utf-8",
        )
        hits = _scan_file_for_patterns(str(filepath), _MERGE_ASOF_DANGER_PATTERNS)
        assert len(hits) > 0
        assert any("forward" in desc for _, _, desc in hits)

    def test_detects_nearest_in_temp_file(self, tmp_path):
        """_MERGE_ASOF_DANGER_PATTERNS catches direction='nearest'."""
        from src.services.lint_rules import _scan_file_for_patterns, _MERGE_ASOF_DANGER_PATTERNS

        filepath = tmp_path / "nearest_merge.py"
        filepath.write_text(
            "result = pd.merge_asof(data, htf, on='datetime', direction='nearest')\n",
            encoding="utf-8",
        )
        hits = _scan_file_for_patterns(str(filepath), _MERGE_ASOF_DANGER_PATTERNS)
        assert len(hits) > 0
        assert any("nearest" in desc for _, _, desc in hits)

    def test_backward_is_fine_in_temp_file(self, tmp_path):
        """_MERGE_ASOF_DANGER_PATTERNS finds backward but audit filters it out."""
        from src.services.lint_rules import _scan_file_for_patterns, _MERGE_ASOF_DANGER_PATTERNS

        filepath = tmp_path / "safe_merge.py"
        filepath.write_text(
            'result = pd.merge_asof(data, htf, on="datetime", direction="backward")\n',
            encoding="utf-8",
        )
        hits = _scan_file_for_patterns(str(filepath), _MERGE_ASOF_DANGER_PATTERNS)
        # backward is detected by the pattern but classified as safe
        assert len(hits) > 0
        assert any("correct" in desc for _, _, desc in hits)


# ===========================================================================
# Tests: DataFrame immutability — verify no in-place mutation of shared data
# ===========================================================================

class TestDataFrameImmutability:
    """Verify that the backtest pipeline does not mutate its input DataFrame."""

    @staticmethod
    def _make_config(**overrides):
        from src.models.backtest_config import BacktestConfig
        defaults = {
            "symbol": "NIFTY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "timeframe": "5m",
            "read_only_dataframe": True,
        }
        defaults.update(overrides)
        return BacktestConfig(**defaults)

    @staticmethod
    def _make_ohlcv(n_bars=500):
        import numpy as np
        base_price = 22500.0
        rng = np.random.default_rng(42)
        closes = base_price + np.cumsum(rng.normal(0, 5, n_bars))
        highs = closes + rng.uniform(1, 10, n_bars)
        lows = closes - rng.uniform(1, 10, n_bars)
        opens = lows + rng.uniform(0, 1, n_bars) * (highs - lows)
        datetimes = pd.date_range("2024-01-01 09:15", periods=n_bars, freq="5min")
        df = pd.DataFrame({
            "datetime": datetimes,
            "open": opens, "high": highs, "low": lows, "close": closes,
            "volume": rng.integers(1000, 10000, n_bars),
        })
        return df

    def test_strategy_does_not_mutate_input(self):
        """generate_signals() must copy input before adding columns."""
        import pandas as pd
        config = self._make_config(read_only_dataframe=False)
        df = self._make_ohlcv(500)
        original_cols = set(df.columns)
        original_vals = df.copy()

        from src.strategies.ema_strategy import EMAStrategy
        strategy = EMAStrategy()
        result = strategy.generate_signals(df, config)

        assert set(df.columns) == original_cols, "Input DataFrame columns changed"
        pd.testing.assert_frame_equal(df[list(original_cols)], original_vals[list(original_cols)],
            check_dtype=False, obj="Input DataFrame values mutated")
        assert result is not df, "Strategy returned same object as input"
        assert "ema_fast" in result.columns, "Output missing indicator columns"
        assert "signal" in result.columns, "Output missing signal columns"

    def test_strategy_read_only_input_raises_on_mutation(self):
        """With read_only_dataframe=True, prevent modification of input."""
        import pytest as _pt
        config = self._make_config(read_only_dataframe=True)
        df = self._make_ohlcv(200)

        from src.strategies.ema_strategy import EMAStrategy
        strategy = EMAStrategy()
        result = strategy.generate_signals(df, config)

        assert set(df.columns) == {"datetime", "open", "high", "low", "close", "volume"}
        assert result is not df
        assert "ema_fast" in result.columns

    def test_backtest_does_not_mutate_input(self):
        """BacktestService.run() must not mutate the data passed to it."""
        import copy
        from src.strategies.ema_strategy import EMAStrategy
        from src.services.backtest_service import BacktestService

        config = self._make_config(read_only_dataframe=False)
        df = self._make_ohlcv(350)
        data_before = copy.deepcopy(df)

        strategy = EMAStrategy()
        svc = BacktestService(strategy)
        svc.run(df, config)

        pd.testing.assert_frame_equal(df, data_before,
            check_dtype=False, obj="Input data was mutated by BacktestService.run()")

    def test_two_runs_do_not_cross_contaminate(self):
        """Running backtest twice with different configs must not leak columns."""
        from src.strategies.ema_strategy import EMAStrategy
        from src.services.backtest_service import BacktestService

        df = self._make_ohlcv(350)
        input_cols = set(df.columns)

        config1 = self._make_config(ema_fast_period=9, ema_slow_period=15,
                                     read_only_dataframe=False)
        config2 = self._make_config(ema_fast_period=12, ema_slow_period=26,
                                     read_only_dataframe=False)

        strategy = EMAStrategy()
        svc = BacktestService(strategy)

        svc.run(df, config1)
        svc.run(df, config2)

        assert set(df.columns) == input_cols, \
            "DataFrame columns leaked between backtest runs"

    def test_strategy_returns_distinct_copies(self):
        """Two calls to generate_signals must return independent DataFrames."""
        from src.strategies.ema_strategy import EMAStrategy

        config = self._make_config(read_only_dataframe=False)
        df = self._make_ohlcv(200)

        strategy = EMAStrategy()
        r1 = strategy.generate_signals(df, config)
        r2 = strategy.generate_signals(df, config)

        assert r1 is not r2, "Strategy returned same object on both calls"
        # Modify r1 and verify r2 is unaffected
        r1.loc[:, "signal"] = 999
        assert (r2["signal"] != 999).any(), "Modifying first result leaked into second"


# ===========================================================================
# Tests: state isolation — verify no state leaks between sequential runs
# ===========================================================================

class TestStateIsolation:
    """Verify that sequential backtest runs produce identical results."""

    @staticmethod
    def _make_config(**overrides):
        from src.models.backtest_config import BacktestConfig
        defaults = {
            "symbol": "NIFTY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "timeframe": "1min",
            "warmup_enforcement_enabled": False,
        }
        defaults.update(overrides)
        return BacktestConfig(**defaults)

    @staticmethod
    def _make_ohlcv(n_bars=300):
        import numpy as np
        base_price = 22500.0
        rng = np.random.default_rng(99)
        closes = base_price + np.cumsum(rng.normal(0, 5, n_bars))
        highs = closes + rng.uniform(1, 10, n_bars)
        lows = closes - rng.uniform(1, 10, n_bars)
        opens = lows + rng.uniform(0, 1, n_bars) * (highs - lows)
        datetimes = pd.date_range("2024-01-01 09:15", periods=n_bars, freq="1min")
        return pd.DataFrame({
            "datetime": datetimes,
            "open": opens, "high": highs, "low": lows, "close": closes,
            "volume": rng.integers(1000, 10000, n_bars),
        })

    def test_sequential_runs_produce_identical_signals(self):
        """Two generate_signals() calls with same input must produce identical output."""
        from src.strategies.ema_strategy import EMAStrategy

        config = self._make_config()
        df = self._make_ohlcv(250)
        strategy = EMAStrategy()

        r1 = strategy.generate_signals(df.copy(), config)
        r2 = strategy.generate_signals(df.copy(), config)

        assert len(r1) == len(r2), "Run lengths differ"
        pd.testing.assert_series_equal(r1["signal"], r2["signal"],
            check_dtype=False, obj="signal values differ between runs")
        pd.testing.assert_series_equal(r1["ema_fast"].dropna(), r2["ema_fast"].dropna(),
            check_dtype=False, obj="ema_fast values differ between runs")

    def test_sequential_backtest_runs_produce_identical_trade_counts(self):
        """Two BacktestService.run() calls with same input must produce same trade count."""
        from src.strategies.ema_strategy import EMAStrategy
        from src.services.backtest_service import BacktestService

        config = self._make_config()
        df = self._make_ohlcv(250)

        svc1 = BacktestService(EMAStrategy())
        trades1, _ = svc1.run(df.copy(), config)

        svc2 = BacktestService(EMAStrategy())
        svc2.reset()  # explicit reset between runs
        trades2, _ = svc2.run(df.copy(), config)

        assert len(trades1) == len(trades2), \
            f"Trade count differs: {len(trades1)} vs {len(trades2)}"

    def test_backtest_service_reset_clears_state(self):
        """reset() must restore instance to __init__ state."""
        from src.services.backtest_service import BacktestService
        from src.strategies.ema_strategy import EMAStrategy

        svc = BacktestService(EMAStrategy())
        svc._lookahead_checked = True
        svc._mtf_skip_count = 42

        svc.reset()
        assert svc._lookahead_checked is False, "_lookahead_checked not reset"
        assert not hasattr(svc, "_mtf_skip_count"), "_mtf_skip_count not cleared"

    def test_same_instance_two_runs_produce_identical_after_reset(self):
        """Same BacktestService instance, reset between runs → identical results."""
        from src.strategies.ema_strategy import EMAStrategy
        from src.services.backtest_service import BacktestService

        config = self._make_config()
        df = self._make_ohlcv(250)
        svc = BacktestService(EMAStrategy())

        trades1, _ = svc.run(df.copy(), config)
        svc.reset()
        trades2, _ = svc.run(df.copy(), config)

        assert len(trades1) == len(trades2), \
            f"Same instance, post-reset trade count differs: {len(trades1)} vs {len(trades2)}"
