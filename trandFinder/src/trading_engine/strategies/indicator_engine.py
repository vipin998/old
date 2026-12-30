"""IndicatorEngine: EMA/ATR/slope computation (classic EWM or indicator DAG).

The classic path supports the opt-in cross-preset cache
(``LIVE_INDICATOR_CACHE=1``): recomputing EMA/ATR over the full history for
every preset x timeframe x sweep is the single largest CPU cost in live
mode. The cache key pins the input OHLC series (md5 of raw bytes), the
indicator parameters and the row count, so a hit can never serve stale
values. Off by default - enable deliberately.

The scan-scoped shared :class:`~trading_engine.execution.feature_cache.FeatureCache`
(75Seconds §4.3) supersedes that ad-hoc cache when a sweep context is active:
it covers the classic AND the DAG path, is keyed by the frozen snapshot
revision + complete config key, stores immutable copies and is dropped at
the end of the scan so no stale value survives across triggers.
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
    def _add_candle_angle(df, config):
        """Candle-angle quality columns (batch path).

        Computed after EMA/ATR exist; the DAG path computes these inside
        ``compute_indicators_dag`` instead so this helper is only used for
        the classic path and for DAG shared-cache hits (whose cached payload
        stores indicator columns only).
        """
        if not bool(getattr(config, "candle_angle_enabled", True)):
            return df
        from ..indicators.dag import (
            _compute_candle_angle_atr_deg,
            _compute_candle_angle_outlier,
            _compute_candle_body_atr_ratio,
            log_candle_events,
            validate_candle_angle_inputs,
        )

        validate_candle_angle_inputs(df, config, ignore_first_bar=True)
        df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, config)
        df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, config)
        df["candle_angle_atr_deg"] = _compute_candle_angle_atr_deg(df, config)
        log_candle_events(df, config)
        return df

    @staticmethod
    def compute(df, config, tf_name, fast, slow, atr_period):
        """Add ema_fast/ema_slow/slopes/atr columns to df (in place) and
        return df. The classic path supports the opt-in cross-preset cache
        (LIVE_INDICATOR_CACHE=1) and the scan-scoped FeatureCache; the DAG
        path participates in the scan-scoped FeatureCache only."""
        use_dag = bool(getattr(config, "indicator_dag_mode", False))
        _log.debug("[indicators] compute | tf=%s bars=%d fast=%d slow=%d atr=%d dag=%s",
                   tf_name, len(df), fast, slow, atr_period, use_dag)

        # ---- Scan-scoped shared feature cache (75Seconds §4.3) ----
        from trading_engine.execution.feature_cache import (
            current_feature_cache,
            indicator_cache_key,
        )

        feature_cache = current_feature_cache()
        if feature_cache is not None and feature_cache.enabled and bool(
            getattr(config, "sweep_shared_cache_enabled", True)
        ):
            key = indicator_cache_key(
                df, tf_name, fast, slow, atr_period, config
            )
            cached = feature_cache.get(key)
            if cached is not None:
                if use_dag:
                    from ..indicators.dag import INDICATORS

                    for col in list(INDICATORS) + [
                        "candle_body_atr_ratio",
                        "candle_angle_outlier",
                        "candle_angle_atr_deg",
                    ]:
                        if col in cached:
                            df[col] = pd.Series(cached[col], index=df.index)
                else:
                    for col in ("ema_fast", "ema_slow", "ema_fast_slope_deg",
                                "ema_slow_slope_deg", "atr",
                                "candle_body_atr_ratio", "candle_angle_outlier",
                                "candle_angle_atr_deg"):
                        if col in cached:
                            df[col] = pd.Series(cached[col], index=df.index)
                _log.debug("[indicators] shared-cache HIT | tf=%s bars=%d", tf_name, len(df))
                return df
            # Compute and store below; store the FINAL sanitized values.
            _shared_store_key = key
        else:
            _shared_store_key = None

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

            if _shared_store_key is not None and feature_cache is not None:
                columns = {
                    col: df[col].to_numpy(dtype="float64")
                    for col in list(INDICATORS) + [
                        "candle_body_atr_ratio",
                        "candle_angle_outlier",
                        "candle_angle_atr_deg",
                    ]
                    if col in df.columns
                }
                feature_cache.set(_shared_store_key, columns)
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

            # Candle-angle quality columns derive from the RAW ATR (leading
            # warm-up NaN intact) BEFORE the nan-guard bfill fabricates a
            # first-bar ATR - parity with the DAG path, which computes them
            # inside compute_indicators_dag pre-sanitize.
            IndicatorEngine._add_candle_angle(df, config)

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

        if _shared_store_key is not None and feature_cache is not None:
            columns = {
                "ema_fast": df["ema_fast"].to_numpy(dtype="float64"),
                "ema_slow": df["ema_slow"].to_numpy(dtype="float64"),
                "ema_fast_slope_deg": df["ema_fast_slope_deg"].to_numpy(dtype="float64"),
                "ema_slow_slope_deg": df["ema_slow_slope_deg"].to_numpy(dtype="float64"),
                "atr": df["atr"].to_numpy(dtype="float64"),
            }
            if "candle_body_atr_ratio" in df.columns:
                columns["candle_body_atr_ratio"] = df["candle_body_atr_ratio"].to_numpy(dtype="float64")
            if "candle_angle_outlier" in df.columns:
                columns["candle_angle_outlier"] = df["candle_angle_outlier"].to_numpy(dtype=bool)
            if "candle_angle_atr_deg" in df.columns:
                columns["candle_angle_atr_deg"] = df["candle_angle_atr_deg"].to_numpy(dtype="float64")
            feature_cache.set(_shared_store_key, columns)
        return df
