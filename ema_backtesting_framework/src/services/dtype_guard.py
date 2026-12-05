import numpy as np
import pandas as pd


_OHLCV_COLS = ("open", "high", "low", "close", "volume")
_SIGNAL_STR_COLS = ("pattern", "signal_reason", "bullish_pattern", "bearish_pattern")
_BOOL_COLS = ("is_warmup", "is_forming")
_HTF_TREND_COLS = ("htf_trend", "htf2_trend")


def _is_whole_number_series(s):
    """True if every non-null value in the series is effectively an integer."""
    non_null = s.dropna()
    if len(non_null) == 0:
        return False
    return non_null.apply(lambda x: x == int(x) if not pd.isna(x) else True).all()


def enforce_strategy_dtypes(df, config=None):
    """Repair silent pandas dtype mutations after strategy signal generation.

    Only touches columns that actually suffer from type mutation:
    - signal (int) stays int after NaN cooldown clears
    - volume stays numeric after float operations
    - string/pattern columns stay object
    - bool columns stay bool
    - htf_trend columns stay int

    Price/indicator columns are left at their original precision.

    Args:
        df: DataFrame to enforce dtypes on (mutated in place).
        config: BacktestConfig (optional). Checks dtype_enforcement_enabled.

    Returns:
        The same DataFrame (mutated).
    """
    if config is not None and not bool(getattr(config, "dtype_enforcement_enabled", True)):
        return df

    use_nullable = bool(getattr(config, "dtype_use_nullable_int", True) if config is not None else True)
    fixed = []

    if "signal" in df.columns and not pd.api.types.is_integer_dtype(df["signal"].dtype):
        if not isinstance(df["signal"].dtype, pd.Int32Dtype):
            if use_nullable:
                df["signal"] = df["signal"].astype(pd.Int32Dtype())
            else:
                df["signal"] = pd.to_numeric(df["signal"], errors="coerce").fillna(0).astype("int32")
            fixed.append("signal")

    if "volume" in df.columns and not pd.api.types.is_numeric_dtype(df["volume"].dtype):
        try:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
            fixed.append("volume")
        except Exception:
            pass

    for col in _SIGNAL_STR_COLS:
        if col in df.columns and df[col].dtype != object:
            df[col] = df[col].fillna("").astype(object)
            fixed.append(col)

    for col in _BOOL_COLS:
        if col in df.columns and not pd.api.types.is_bool_dtype(df[col].dtype):
            df[col] = df[col].astype(bool)
            fixed.append(col)

    for col in _HTF_TREND_COLS:
        if col in df.columns and pd.api.types.is_float_dtype(df[col].dtype):
            try:
                if use_nullable:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(pd.Int32Dtype())
                else:
                    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int32")
                fixed.append(col)
            except Exception:
                pass

    if fixed:
        print(f"  [DTYPE] Enforced: {', '.join(fixed)}")

    return df


def validate_backtest_dtypes(df, config=None, strict=False):
    """Audit and enforce correct dtypes before the backtest loop.

    Prints warnings for unexpected dtypes, then silently fixes them.
    Does not raise — enforcement is always applied.

    Args:
        df: Signals DataFrame (post-strategy), mutated in place.
        config: BacktestConfig (optional).
        strict: Ignored (kept for backward compatibility).

    Returns:
        The same DataFrame (mutated).
    """
    return enforce_strategy_dtypes(df, config)


def enforce_trade_df_dtypes(df):
    """Enforce correct dtypes on a trades DataFrame.

    Args:
        df: Trades DataFrame (mutated in place).

    Returns:
        The same DataFrame (mutated).
    """
    int_cols = ["quantity", "corrupted"]
    for col in int_cols:
        if col in df.columns and pd.api.types.is_float_dtype(df[col].dtype):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int32")

    float_cols = ["entry_price", "exit_price", "pnl", "pnl_pct", "mfe", "mae",
                  "mfe_pct", "mae_pct"]
    for col in float_cols:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col].dtype):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    bool_cols = {"breakeven_used": False, "trailing_stop_hit": False, "is_warmup": False}
    for col, default in bool_cols.items():
        if col in df.columns and not pd.api.types.is_bool_dtype(df[col].dtype):
            df[col] = df[col].fillna(default).astype(bool)

    return df


def audit_dtypes_before_export(df, label="export", config=None):
    """Audit DataFrame dtypes before writing to CSV.

    Repairs two categories of silent mutation:
    1. Numeric columns accidentally stored as object/string — recovered to numeric.
    2. Integer columns that became float64 — recovered to int32.

    String/date columns are left untouched.

    Args:
        df: DataFrame to audit.
        label: Human-readable label for log messages.
        config: BacktestConfig (optional). Checks dtype_audit_before_export.

    Returns:
        DataFrame with corrected dtypes where possible (copy).
    """
    if config is not None and not bool(getattr(config, "dtype_audit_before_export", True)):
        return df

    df_out = df.copy() if df is not None else df
    if df_out is None or df_out.empty:
        return df_out

    _STRING_COLS = {"pattern", "signal_reason", "reason", "preset", "label",
                    "status", "status_reason", "preset_key", "preset_label",
                    "best_tf", "trade_type", "bullish_pattern", "bearish_pattern"}
    _TIME_COLS = {"datetime", "entry_time", "exit_time"}

    issues = []

    for col in df_out.columns:
        if col in _TIME_COLS or col.endswith("_time") or col in _STRING_COLS:
            continue

        actual = df_out[col].dtype

        if not pd.api.types.is_numeric_dtype(actual):
            try:
                numeric = pd.to_numeric(df_out[col], errors="coerce")
                valid_ratio = numeric.notna().sum() / max(len(df_out), 1)
                if valid_ratio >= 0.9:
                    if _is_whole_number_series(numeric.dropna()):
                        df_out[col] = numeric.fillna(0).astype("int32")
                        label_text = "int32"
                    else:
                        df_out[col] = numeric
                        label_text = str(df_out[col].dtype)
                    issues.append(f"[DTYPE AUDIT] '{label}' column '{col}': recovered object -> {label_text}")
            except (ValueError, TypeError):
                pass
            continue

        if pd.api.types.is_float_dtype(actual) and _is_whole_number_series(df_out[col]):
            df_out[col] = df_out[col].fillna(0).astype("int32")
            issues.append(f"[DTYPE AUDIT] '{label}' column '{col}': recovered float->int")

    if issues:
        print("\n".join(issues))

    return df_out


def convert_nullable_int(df, cols, config=None):
    """Convert columns to pandas nullable integer (Int32) for NaN safety.

    Standard int64 cannot hold NaN — any NaN assignment forces float64 coercion.
    Nullable integer preserves int identity while allowing missing values.

    Args:
        df: DataFrame to modify.
        cols: Column name or list of column names.
        config: BacktestConfig (optional). Checks dtype_use_nullable_int.

    Returns:
        The same DataFrame (mutated).
    """
    if config is not None and not bool(getattr(config, "dtype_use_nullable_int", True)):
        return df

    if isinstance(cols, str):
        cols = [cols]

    for col in cols:
        if col not in df.columns:
            continue
        try:
            df[col] = df[col].astype(pd.Int32Dtype())
        except Exception:
            try:
                numeric = pd.to_numeric(df[col], errors="coerce")
                df[col] = numeric.astype(pd.Int32Dtype())
            except Exception:
                pass

    return df


def validate_trade_count_columns(df, config=None):
    """Silently enforce integer dtype on trade count columns.

    Repairs the silent bug where trade_count becomes float64.

    Args:
        df: DataFrame with potential trade_count / closed_trades columns.
        config: BacktestConfig (optional).

    Returns:
        The same DataFrame (mutated).
    """
    if config is not None and not bool(getattr(config, "dtype_enforcement_enabled", True)):
        return df

    for col in df.columns:
        if not pd.api.types.is_float_dtype(df[col].dtype):
            continue
        if _is_whole_number_series(df[col]):
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int32")
            except Exception:
                pass

    return df
