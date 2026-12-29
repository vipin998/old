"""Feature-table helpers: exact columns for decision/eligibility scenarios."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .calendar import resolve_row_index

FEATURE_COLUMNS = (
    "ema_fast",
    "ema_slow",
    "ema_fast_slope_deg",
    "ema_slow_slope_deg",
    "atr",
    "exec_adx",
    "exec_gap_atr",
    "htf_trend",
    "htf2_trend",
    "regime_dir",
    "regime_valid",
    "market_state",
    "chop_veto",
    "is_forming",
    "is_partial_session",
    "is_warmup",
    "risk_blocked",
    "risk_veto",
    "risk_rejected",
    "risk_ok",
    "bullish_pattern",
    "bearish_pattern",
    "bullish_pattern_raw",
    "bearish_pattern_raw",
    "signal",
    "entry_price",
    "stop_loss",
    "target",
    "volume",
)


def set_cell(df: pd.DataFrame, idx: Any, col: str, value: Any) -> None:
    """Safely set one cell, creating/casting columns without pandas dtype errors."""
    if col not in df.columns:
        df[col] = pd.Series([None] * len(df), index=df.index, dtype=object)
    try:
        df.at[idx, col] = value
    except (TypeError, ValueError):
        df[col] = df[col].astype(object)
        df.at[idx, col] = value


class FeaturePack:
    """Attach exact feature columns to a DataFrame (feature-table mode)."""

    @staticmethod
    def apply(
        df: pd.DataFrame,
        values: Mapping[str, Any],
        *,
        at: Any = None,
        at_label: Any = None,
        at_time: Any = None,
    ) -> pd.DataFrame:
        """Apply a mapping of column -> scalar/sequence values in place-safe way.

        Scalars apply to the whole frame (or to a single resolved row when
        ``at``/``at_label``/``at_time`` is supplied).  Sequences/lists apply
        positionally to all rows.
        """
        n = len(df)
        row_idx = None
        if at is not None or at_label is not None or at_time is not None:
            row_idx = resolve_row_index(
                df, at=at, at_label=at_label, at_time=at_time
            )
        for col, value in values.items():
            if row_idx is not None:
                set_cell(df, row_idx, col, value)
                continue
            if isinstance(value, pd.Series):
                df[col] = value.reindex(df.index).to_numpy()
            elif isinstance(value, (list, tuple, np.ndarray, pd.Index)):
                if len(value) != n:
                    raise ValueError(
                        f"Feature column {col!r}: length {len(value)} != rows {n}"
                    )
                df[col] = list(value)
            elif np.isscalar(value) or value is None:
                df[col] = value
            else:
                raise TypeError(f"Unsupported feature value for {col!r}: {value!r}")
        return df

    @staticmethod
    def attach(df: pd.DataFrame, values: Mapping[str, Any], **kwargs) -> pd.DataFrame:
        return FeaturePack.apply(df, values, **kwargs)


def rows_to_frame(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a feature-mode DataFrame from explicit row dicts."""
    if not rows:
        raise ValueError("rows_to_frame requires at least one row")
    records = [dict(r) for r in rows]
    df = pd.DataFrame(records)
    if "datetime" not in df.columns:
        raise ValueError("Feature rows require a 'datetime' column")
    dt = pd.to_datetime(df["datetime"])
    # Preserve mixed tz awareness if already supplied; localize naive rows.
    try:
        if dt.dt.tz is None:
            dt = dt.dt.tz_localize("Asia/Kolkata")
        else:
            dt = dt.dt.tz_convert("Asia/Kolkata")
    except Exception:
        dt = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert("Asia/Kolkata")
    df["datetime"] = dt
    return df


def ensure_pattern_columns(
    df: pd.DataFrame,
    config,
    tf_name: str = "1min",
) -> pd.DataFrame:
    """Ensure ``atr``/``ema_fast`` etc exist, computing only missing ones.

    Existing injected columns are preserved (important for ATR/EMA guard
    scenarios); missing indicator columns are computed through the production
    ``IndicatorEngine`` so raw-synthetic pattern scenarios exercise real
    indicator math.
    """
    needed = ("atr", "ema_fast", "ema_slow")
    if all(col in df.columns for col in needed):
        return df
    from trading_engine.strategies.indicator_engine import IndicatorEngine

    out = df.copy()
    fast = int(getattr(config, "ema_fast_period", 9) or 9)
    slow = int(getattr(config, "ema_slow_period", 15) or 15)
    atr_period = int(getattr(config, "atr_period", 14) or 14)
    computed = IndicatorEngine.compute(
        out.copy(), config, tf_name, fast, slow, atr_period
    )
    for col in (
        "ema_fast", "ema_slow", "ema_fast_slope_deg",
        "ema_slow_slope_deg", "atr",
    ):
        if col not in out.columns and col in computed.columns:
            out[col] = computed[col].to_numpy()
    return out
