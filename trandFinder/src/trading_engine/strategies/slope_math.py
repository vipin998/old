"""Scale-invariant EMA slope math (change plan §6).

Candle/EMA "angles" in degrees are not invariant to chart scaling: the same
price move looks steeper on a flat chart.  The normalized slope

    (EMA[t] - EMA[t-k]) / (k * ATR[t])

is dimensionless and comparable across instruments/timeframes; ``atan`` is
used only for a consistent DERIVED DISPLAY value.  The denominator and the
zero-ATR behavior are documented here (plan §6):

* zero / non-finite / missing ATR  -> NaN slope (never a silent zero);
* k < 1                            -> NaN;
* sign convention is symmetrical for buys and sells (no direction bias).

Both the raw normalized slope and the derived display angle are returned so
callers can gate on the invariant quantity and log the human-friendly one.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def normalized_ema_slope(
    ema: pd.Series,
    atr: pd.Series,
    k: int,
    *,
    atr_floor: float = 0.0,
) -> pd.Series:
    """Normalized EMA slope ``(EMA[t] - EMA[t-k]) / (k * ATR[t])``.

    Bars whose ATR is non-finite or below ``atr_floor`` (inclusive floor,
    matching the candle-angle gate) yield NaN - never a fabricated zero.
    """
    ema = pd.to_numeric(ema, errors="coerce")
    atr = pd.to_numeric(atr, errors="coerce")
    if int(k) < 1:
        return pd.Series(np.nan, index=ema.index, dtype="float64")
    k = int(k)
    denominator = k * atr
    valid_atr = np.isfinite(atr) & (atr > 0) & (atr >= float(atr_floor))
    denominator = denominator.where(valid_atr, other=np.nan)
    return ((ema - ema.shift(k)) / denominator)


def ema_slope_angle_deg(
    ema: pd.Series,
    atr: pd.Series,
    k: int,
    *,
    atr_floor: float = 0.0,
) -> pd.Series:
    """Derived DISPLAY angle: ``atan(normalized_slope)`` in degrees.

    The atan is a consistent display transform only; thresholds must be
    applied to the normalized slope, never to degrees (plan §6).
    """
    slope = normalized_ema_slope(ema, atr, k, atr_floor=atr_floor)
    return pd.Series(np.degrees(np.arctan(slope)), index=slope.index)


def slope_direction_symmetric(
    slope: pd.Series,
    min_slope: float,
) -> Tuple[pd.Series, pd.Series]:
    """Symmetrical buy/sell slope masks (same threshold, opposite signs).

    ``bull = slope >= +min_slope``, ``bear = slope <= -min_slope``; NaN
    never qualifies on either side.
    """
    s = pd.to_numeric(slope, errors="coerce")
    bull = (s >= float(min_slope)).fillna(False).astype(bool)
    bear = (s <= -float(min_slope)).fillna(False).astype(bool)
    return bull, bear


def slope_summary(
    ema: pd.Series,
    atr: pd.Series,
    k: int,
) -> dict:
    """Compact diagnostics for logging/observability (finite samples only)."""
    slope = normalized_ema_slope(ema, atr, k)
    finite = slope[np.isfinite(slope)]
    if finite.empty:
        return {"k": int(k), "count": 0, "min": None, "max": None,
                "mean": None, "std": None}
    return {
        "k": int(k),
        "count": int(finite.size),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
    }


__all__ = [
    "ema_slope_angle_deg",
    "normalized_ema_slope",
    "slope_direction_symmetric",
    "slope_summary",
]
