import numpy as np
import pandas as pd
import pytest

from src.services.dtype_guard import (
    validate_backtest_dtypes,
    enforce_strategy_dtypes,
    enforce_trade_df_dtypes,
    audit_dtypes_before_export,
    convert_nullable_int,
    validate_trade_count_columns,
)


class TestValidateBacktestDtypes:
    def test_passes_on_correct_dtypes(self):
        df = pd.DataFrame({
            "open": pd.array([100.0, 101.0], dtype="float32"),
            "high": pd.array([102.0, 103.0], dtype="float32"),
            "low": pd.array([99.0, 100.0], dtype="float32"),
            "close": pd.array([101.0, 102.0], dtype="float32"),
            "volume": pd.array([1000, 2000], dtype="int64"),
            "signal": pd.array([0, 1], dtype="int32"),
            "entry_price": pd.array([np.nan, 101.0], dtype="float32"),
            "entry_trigger": pd.array([np.nan, 102.0], dtype="float32"),
            "stop_loss": pd.array([np.nan, 100.0], dtype="float32"),
            "target": pd.array([np.nan, 105.0], dtype="float32"),
            "ema_fast": pd.array([100.0, 101.0], dtype="float32"),
            "ema_slow": pd.array([99.0, 100.0], dtype="float32"),
            "ema_fast_slope_deg": pd.array([10.0, 20.0], dtype="float32"),
            "ema_slow_slope_deg": pd.array([5.0, 10.0], dtype="float32"),
            "atr": pd.array([1.0, 2.0], dtype="float32"),
            "pattern": pd.array(["", "Bullish Pin Bar"], dtype=object),
            "signal_reason": pd.array(["", "BUY"], dtype=object),
            "is_warmup": pd.array([True, False], dtype=bool),
            "datetime": pd.to_datetime(["2024-01-01 09:15", "2024-01-01 09:20"]),
        })
        result = validate_backtest_dtypes(df)
        assert isinstance(result, pd.DataFrame)

    def test_fixes_float_signal_silently(self):
        df = pd.DataFrame({
            "open": pd.array([100.0], dtype="float32"),
            "high": pd.array([102.0], dtype="float32"),
            "low": pd.array([99.0], dtype="float32"),
            "close": pd.array([101.0], dtype="float32"),
            "volume": pd.array([1000], dtype="int64"),
            "signal": pd.array([0.0], dtype="float64"),
            "entry_price": pd.array([np.nan], dtype="float32"),
            "entry_trigger": pd.array([np.nan], dtype="float32"),
            "stop_loss": pd.array([np.nan], dtype="float32"),
            "target": pd.array([np.nan], dtype="float32"),
            "ema_fast": pd.array([100.0], dtype="float32"),
            "ema_slow": pd.array([99.0], dtype="float32"),
            "ema_fast_slope_deg": pd.array([10.0], dtype="float32"),
            "ema_slow_slope_deg": pd.array([5.0], dtype="float32"),
            "atr": pd.array([1.0], dtype="float32"),
            "pattern": pd.array([""], dtype=object),
            "signal_reason": pd.array([""], dtype=object),
            "is_warmup": pd.array([True], dtype=bool),
            "datetime": pd.to_datetime(["2024-01-01 09:15"]),
        })
        result = validate_backtest_dtypes(df)
        assert not pd.api.types.is_float_dtype(df["signal"].dtype)

    def test_skips_when_disabled(self):
        class FakeConfig:
            dtype_enforcement_enabled = False
        df = pd.DataFrame({
            "open": pd.array([100.0], dtype="float32"),
            "high": pd.array([102.0], dtype="float32"),
            "low": pd.array([99.0], dtype="float32"),
            "close": pd.array([101.0], dtype="float32"),
            "volume": pd.array([1000], dtype="int64"),
            "signal": pd.array([0.0], dtype="float64"),
            "entry_price": pd.array([np.nan], dtype="float32"),
            "entry_trigger": pd.array([np.nan], dtype="float32"),
            "stop_loss": pd.array([np.nan], dtype="float32"),
            "target": pd.array([np.nan], dtype="float32"),
            "ema_fast": pd.array([100.0], dtype="float32"),
            "ema_slow": pd.array([99.0], dtype="float32"),
            "ema_fast_slope_deg": pd.array([10.0], dtype="float32"),
            "ema_slow_slope_deg": pd.array([5.0], dtype="float32"),
            "atr": pd.array([1.0], dtype="float32"),
            "pattern": pd.array([""], dtype=object),
            "signal_reason": pd.array([""], dtype=object),
            "is_warmup": pd.array([True], dtype=bool),
            "datetime": pd.to_datetime(["2024-01-01 09:15"]),
        })
        result = validate_backtest_dtypes(df, config=FakeConfig)
        assert result is df


class TestEnforceStrategyDtypes:
    def test_fixes_float_signal_to_int(self):
        df = pd.DataFrame({
            "open": pd.array([100.0, 101.0], dtype="float32"),
            "high": pd.array([102.0, 103.0], dtype="float32"),
            "low": pd.array([99.0, 100.0], dtype="float32"),
            "close": pd.array([101.0, 102.0], dtype="float32"),
            "volume": pd.array([1000, 2000], dtype="int64"),
            "signal": pd.array([0.0, 1.0], dtype="float64"),
            "entry_price": pd.array([np.nan, 101.0], dtype="float32"),
            "entry_trigger": pd.array([np.nan, 102.0], dtype="float32"),
            "stop_loss": pd.array([np.nan, 100.0], dtype="float32"),
            "target": pd.array([np.nan, 105.0], dtype="float32"),
            "ema_fast": pd.array([100.0, 101.0], dtype="float32"),
            "ema_slow": pd.array([99.0, 100.0], dtype="float32"),
            "ema_fast_slope_deg": pd.array([10.0, 20.0], dtype="float32"),
            "ema_slow_slope_deg": pd.array([5.0, 10.0], dtype="float32"),
            "atr": pd.array([1.0, 2.0], dtype="float32"),
            "pattern": pd.array(["", "Bullish Pin Bar"], dtype=object),
            "signal_reason": pd.array(["", "BUY"], dtype=object),
            "is_warmup": pd.array([True, False], dtype=bool),
            "datetime": pd.to_datetime(["2024-01-01 09:15", "2024-01-01 09:20"]),
        })
        enforce_strategy_dtypes(df)
        assert pd.api.types.is_integer_dtype(df["signal"].dtype) or isinstance(df["signal"].dtype, pd.Int32Dtype)

    def test_preserves_ohlc_at_original_precision(self):
        df = pd.DataFrame({
            "open": pd.array([100.123456789, 101.987654321], dtype="float64"),
            "high": pd.array([102.0, 103.0], dtype="float64"),
            "low": pd.array([99.0, 100.0], dtype="float64"),
            "close": pd.array([101.0, 102.0], dtype="float64"),
            "volume": pd.array([1000, 2000], dtype="int64"),
            "signal": pd.array([0, 1], dtype="int32"),
            "entry_price": pd.array([np.nan, 101.987654321], dtype="float64"),
            "entry_trigger": pd.array([np.nan, 102.0], dtype="float64"),
            "stop_loss": pd.array([np.nan, 100.0], dtype="float64"),
            "target": pd.array([np.nan, 105.0], dtype="float64"),
            "ema_fast": pd.array([100.0, 101.0], dtype="float64"),
            "ema_slow": pd.array([99.0, 100.0], dtype="float64"),
            "ema_fast_slope_deg": pd.array([10.0, 20.0], dtype="float64"),
            "ema_slow_slope_deg": pd.array([5.0, 10.0], dtype="float64"),
            "atr": pd.array([1.0, 2.0], dtype="float64"),
            "pattern": pd.array(["", "BUY"], dtype=object),
            "signal_reason": pd.array(["", "BUY"], dtype=object),
            "is_warmup": pd.array([True, False], dtype=bool),
            "datetime": pd.to_datetime(["2024-01-01 09:15", "2024-01-01 09:20"]),
        })
        enforce_strategy_dtypes(df)
        assert df["close"].dtype == np.float64
        assert df["entry_price"].dtype == np.float64
        assert df["open"].dtype == np.float64

    def test_fixes_bool_to_actual_bool(self):
        df = pd.DataFrame({
            "open": pd.array([100.0], dtype="float32"),
            "high": pd.array([102.0], dtype="float32"),
            "low": pd.array([99.0], dtype="float32"),
            "close": pd.array([101.0], dtype="float32"),
            "volume": pd.array([1000], dtype="int64"),
            "signal": pd.array([0], dtype="int32"),
            "entry_price": pd.array([np.nan], dtype="float32"),
            "entry_trigger": pd.array([np.nan], dtype="float32"),
            "stop_loss": pd.array([np.nan], dtype="float32"),
            "target": pd.array([np.nan], dtype="float32"),
            "ema_fast": pd.array([100.0], dtype="float32"),
            "ema_slow": pd.array([99.0], dtype="float32"),
            "ema_fast_slope_deg": pd.array([10.0], dtype="float32"),
            "ema_slow_slope_deg": pd.array([5.0], dtype="float32"),
            "atr": pd.array([1.0], dtype="float32"),
            "pattern": pd.array([""], dtype=object),
            "signal_reason": pd.array([""], dtype=object),
            "is_warmup": pd.array([1.0], dtype="float64"),
            "datetime": pd.to_datetime(["2024-01-01 09:15"]),
        })
        enforce_strategy_dtypes(df)
        assert df["is_warmup"].dtype == bool


class TestEnforceTradeDfDtypes:
    def test_fixes_float_quantity_to_int(self):
        df = pd.DataFrame({
            "entry_time": pd.to_datetime(["2024-01-01 09:15"]),
            "entry_price": [100.0],
            "quantity": [1.0],
            "trade_type": ["BUY"],
            "exit_time": pd.to_datetime(["2024-01-01 10:00"]),
            "exit_price": [105.0],
            "pnl": [5.0],
            "pnl_pct": [5.0],
            "mfe": [3.0],
            "mae": [-1.0],
            "mfe_pct": [3.0],
            "mae_pct": [-1.0],
            "pattern": ["Bullish Pin Bar"],
            "reason": ["Target"],
            "breakeven_used": [False],
            "trailing_stop_hit": [False],
            "corrupted": [0.0],
            "is_warmup": [False],
        })
        enforce_trade_df_dtypes(df)
        assert df["quantity"].dtype == np.int32
        assert df["corrupted"].dtype == np.int32


class TestAuditDtypesBeforeExport:
    def test_recovers_float_int_columns(self):
        df = pd.DataFrame({
            "timeframe": ["5min"],
            "total_trades": [15.0],
            "winning_trades": [10.0],
            "losing_trades": [5.0],
            "total_pnl": [1000.5],
            "closed_trades": [12.0],
            "active_scans": [3.0],
        })
        result = audit_dtypes_before_export(df, label="test")
        assert result["total_trades"].dtype == np.int32
        assert result["winning_trades"].dtype == np.int32
        assert pd.api.types.is_float_dtype(result["total_pnl"].dtype)

    def test_handles_empty_df(self):
        df = pd.DataFrame()
        result = audit_dtypes_before_export(df, label="empty")
        assert result.empty

    def test_skips_when_disabled(self):
        class FakeConfig:
            dtype_audit_before_export = False
        df = pd.DataFrame({
            "total_trades": [15.0],
        })
        result = audit_dtypes_before_export(df, label="test", config=FakeConfig)
        assert result["total_trades"].dtype == np.float64


class TestValidateTradeCountColumns:
    def test_fixes_float_trade_counts_silently(self):
        df = pd.DataFrame({
            "closed_trades": [15.0, 20.0],
            "active_scans": [3.0, 5.0],
            "off_scans": [1.0, 0.0],
            "loss_streak": [2.0, 0.0],
        })
        result = validate_trade_count_columns(df)
        assert result["closed_trades"].dtype == np.int32
        assert result["active_scans"].dtype == np.int32
        assert result["off_scans"].dtype == np.int32
        assert result["loss_streak"].dtype == np.int32

    def test_passes_on_int_trade_counts(self):
        df = pd.DataFrame({
            "closed_trades": [15, 20],
            "active_scans": [3, 5],
            "loss_streak": [2, 0],
        })
        result = validate_trade_count_columns(df)
        assert isinstance(result, pd.DataFrame)

    def test_passes_on_pd_int32_dtype(self):
        df = pd.DataFrame({
            "closed_trades": pd.array([15, 20], dtype="int32"),
            "active_scans": pd.array([3, 5], dtype="int32"),
        })
        result = validate_trade_count_columns(df)
        assert isinstance(result, pd.DataFrame)


class TestConvertNullableInt:
    def test_converts_int_to_nullable(self):
        df = pd.DataFrame({
            "signal": [0, 1, 0],
            "htf_trend": [1, -1, 0],
        })
        convert_nullable_int(df, ["signal", "htf_trend"])
        assert isinstance(df["signal"].dtype, pd.Int32Dtype)
        assert isinstance(df["htf_trend"].dtype, pd.Int32Dtype)

    def test_handles_float_to_nullable(self):
        df = pd.DataFrame({
            "signal": [0.0, 1.0, np.nan],
            "htf_trend": [1.0, -1.0, np.nan],
        })
        convert_nullable_int(df, ["signal", "htf_trend"])
        assert isinstance(df["signal"].dtype, pd.Int32Dtype)
        assert pd.isna(df.loc[2, "signal"])

    def test_skips_when_disabled(self):
        class FakeConfig:
            dtype_use_nullable_int = False
        df = pd.DataFrame({
            "signal": [0, 1, 0],
        })
        convert_nullable_int(df, "signal", config=FakeConfig)
        assert df["signal"].dtype == np.int64


class TestEndToEndDtypeSilentMutation:
    @pytest.mark.parametrize("col,init_val,op_val,expected_bug", [
        ("signal", 0, np.nan, "int->float on NaN assign"),
    ])
    def test_silent_mutation_is_real(self, col, init_val, op_val, expected_bug):
        df = pd.DataFrame({"dummy": [1, 2, 3]})
        df[col] = init_val
        initial_dtype = df[col].dtype

        if not np.isnan(op_val) if isinstance(op_val, float) else False:
            df[col] = df[col] * op_val
        else:
            mask = [True, False, False]
            df.loc[mask, col] = np.nan

        after_dtype = df[col].dtype
        assert initial_dtype != after_dtype, (
            f"Silent mutation did NOT occur -- the test may no longer be needed "
            f"for '{col}' ({expected_bug})."
        )
