"""IndicatorEngine: EMA/ATR/slope computation (classic EWM or indicator DAG).

The classic path supports the opt-in cross-preset cache
(``LIVE_INDICATOR_CACHE=1``): recomputing EMA/ATR over the full history for
every preset x timeframe x sweep is the single largest CPU cost in live
mode. The cache key pins the input OHLC series (md5 of raw bytes), the
indicator parameters and the row count, so a hit can never serve stale
values. Off by default - enable deliberately.
"""

from __future__ import annotations

import hashlib
import logging
import os

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)

# Opt-in indicator cache (see LIVE_INDICATOR_CACHE env). Keyed by input
# series hash + parameters; bounded so it can never grow unboundedly.
_INDICATOR_CACHE = {}
_INDICATOR_CACHE_MAX = 64


class IndicatorEngine:
    """EMA/ATR/slope computation - classic EWM path or indicator DAG."""

    @staticmethod
    def compute(df, config, tf_name, fast, slow, atr_period):
        """Add ema_fast/ema_slow/slopes/atr columns to df (in place) and
        return df. The classic path supports the opt-in cross-preset cache
        (LIVE_INDICATOR_CACHE=1); the DAG path recomputes per call."""
        use_dag = bool(getattr(config, "indicator_dag_mode", False))
        _log.debug("[indicators] compute | tf=%s bars=%d fast=%d slow=%d atr=%d dag=%s",
                   tf_name, len(df), fast, slow, atr_period, use_dag)

        if use_dag:
            from ..indicators.dag import (
                compute_indicators_dag,
                INDICATORS,
                validate_dependencies,
            )

            if bool(getattr(config, "indicator_dependency_validation", True)):
                validate_dependencies(df, INDICATORS)

            df = compute_indicators_dag(df, config)

            from trading_engine.utils.guards import sanitize_series
            sanitize_series(df, list(INDICATORS.keys()), config)
            _log.debug("[indicators] DAG path done | %d indicator(s)", len(INDICATORS))
            return df

        # ---- Opt-in indicator cache (LIVE_INDICATOR_CACHE=1) ----
        _cache_key = None
        _cache_hit = False
        if os.getenv("LIVE_INDICATOR_CACHE", "").strip() == "1":
            try:
                _ohlc_bytes = (
                    df["close"].to_numpy(dtype="float64").tobytes()
                    + df["high"].to_numpy(dtype="float64").tobytes()
                    + df["low"].to_numpy(dtype="float64").tobytes()
                )
                _cache_key = (
                    tf_name, fast, slow, atr_period,
                    bool(getattr(config, "ema_adjust_true", False)),
                    bool(getattr(config, "ema_seed_first_valid", True)),
                    len(df), str(df["datetime"].iloc[0]), str(df["datetime"].iloc[-1]),
                    hashlib.md5(_ohlc_bytes).hexdigest(),
                )
                _cached = _INDICATOR_CACHE.get(_cache_key)
                if _cached is not None:
                    df["ema_fast"] = _cached[0]
                    df["ema_slow"] = _cached[1]
                    df["ema_fast_slope_deg"] = _cached[2]
                    df["ema_slow_slope_deg"] = _cached[3]
                    df["atr"] = _cached[4]
                    _cache_hit = True
                    _log.debug("[indicators] cache HIT | tf=%s bars=%d fast=%d slow=%d",
                               tf_name, len(df), fast, slow)
            except Exception as _cache_exc:
                _cache_key = None
                _log.debug("[indicators] cache lookup skipped (%s)", _cache_exc)

        if not _cache_hit:
            _close_filled = df["close"].copy()
            if bool(getattr(config, "ema_seed_first_valid", True)):
                _nan_mask = _close_filled.isna()
                if _nan_mask.any():
                    _first_valid_idx = _close_filled.first_valid_index()
                    if _first_valid_idx is None:
                        raise ValueError(
                            "[EMA-SEED] No valid close data — entire close column is NaN. "
                            "Check data source or date range."
                        )
                    _lead_nan = int(_nan_mask[: _first_valid_idx].sum()) if _first_valid_idx > 0 else 0
                    if _lead_nan > 0:
                        _close_filled.loc[: _first_valid_idx - 1] = _close_filled.loc[_first_valid_idx]
                        print(f"  [EMA-SEED] Filled {_lead_nan} leading NaN close values "
                              f"with first valid close={_close_filled.loc[_first_valid_idx]:.2f}")
                        _log.debug("[indicators] EMA-SEED filled %d leading NaN closes "
                                   "with %.2f", _lead_nan,
                                   _close_filled.loc[_first_valid_idx])

            _adjust = bool(getattr(config, "ema_adjust_true", False))
            df["ema_fast"] = _close_filled.ewm(span=fast, adjust=_adjust).mean()
            df["ema_slow"] = _close_filled.ewm(span=slow, adjust=_adjust).mean()
            df["ema_fast_slope_deg"] = np.degrees(np.arctan(df["ema_fast"].diff()))
            df["ema_slow_slope_deg"] = np.degrees(np.arctan(df["ema_slow"].diff()))

            from trading_engine.utils.guards import sanitize_series
            sanitize_series(df, ["ema_fast", "ema_slow", "ema_fast_slope_deg",
                                 "ema_slow_slope_deg"], config)

            tr1 = (df["high"] - df["low"]).abs()
            tr2 = (df["high"] - df["close"].shift(1)).abs()
            tr3 = (df["low"] - df["close"].shift(1)).abs()
            tr = np.maximum(tr1, np.maximum(tr2, tr3))
            df["atr"] = tr.ewm(alpha=1 / atr_period, adjust=False).mean()

            sanitize_series(df, ["atr"], config)

            if _cache_key is not None:
                _INDICATOR_CACHE[_cache_key] = (
                    df["ema_fast"], df["ema_slow"],
                    df["ema_fast_slope_deg"], df["ema_slow_slope_deg"], df["atr"],
                )
                if len(_INDICATOR_CACHE) > _INDICATOR_CACHE_MAX:
                    for _stale in list(_INDICATOR_CACHE)[:8]:
                        _INDICATOR_CACHE.pop(_stale, None)
                    _log.debug("[indicators] cache evicted 8 entries (size=%d)",
                               len(_INDICATOR_CACHE))
                _log.debug("[indicators] cache stored | tf=%s bars=%d (size=%d)",
                           tf_name, len(df), len(_INDICATOR_CACHE))
        return df
