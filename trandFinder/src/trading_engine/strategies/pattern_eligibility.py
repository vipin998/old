"""PatternEligibilityEvaluator: method-specific quality filters (Phase 4).

Runs on candidates produced by the raw extractor / SignalDecisionEngine, never
on raw pattern detection labels.  Every filter is gated by the master switch
``pattern_quality_filters_enabled`` (default False) and its own per-filter flag
(default False), so legacy output is untouched unless explicitly enabled.

Method-specific policies (see improvment2.md §8 special caution):

* Big Body historical baseline / close location / ATR body strength only apply
  to the ``CANDLE_PATTERN`` method when the raw label is a Big Body.
* Pin Bar range + wick quality only apply to Pin Bar labels.
* Engulfing body ratio / strict overshoot / same-session only apply to
  Engulfing labels.
* Body position relative to EMA 9/15 is mode-configurable and exempts
  pullback / trend-engine (reversal/resumption) candidates.
* EMA extension evidence is expressed in ATR units (close/body-low/body-high)
  and uses the positive finite ATR; it is not a binary close-only clear.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, List, Optional

import numpy as np
import pandas as pd

from trading_engine.utils.guards import (
    get_boolean,
    get_nonnegative_float,
    get_positive_float,
    get_positive_int,
)

_log = logging.getLogger(__name__)

_BODY_POSITION_EXEMPT = {"PULLBACK", "TREND_ENGINE"}
_EMA_EXTENSION_EXEMPT = {"PULLBACK", "TREND_ENGINE"}

_BODY_POSITION_COLUMNS = (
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
)


class PatternEligibilityEvaluator:
    """Apply method-specific quality rules to decision candidates."""

    @staticmethod
    def _col(df: pd.DataFrame, name: str) -> pd.Series:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype=float)

    @staticmethod
    def _unit_float(config, key: str, default: float) -> float:
        value = get_nonnegative_float(config, key, default)
        if value > 1.0:
            raise ValueError(f"{key} must be between 0 and 1 (got {value!r})")
        return value

    @staticmethod
    def _pct_float(config, key: str, default: float) -> float:
        value = get_nonnegative_float(config, key, default)
        if value > 100.0:
            raise ValueError(f"{key} must be between 0 and 100 (got {value!r})")
        return value

    @staticmethod
    def _ema_mode(config) -> str:
        raw = getattr(config, "body_position_ema_mode", "BOTH_EMAS")
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            raw = "BOTH_EMAS"
        if not isinstance(raw, str):
            raise ValueError(
                f"body_position_ema_mode must be a valid EMA mode (got {raw!r})"
            )
        mode = raw.strip().upper()
        allowed = ("FAST_ONLY", "SLOW_ONLY", "BOTH_EMAS", "EITHER_EMA")
        if mode not in allowed:
            raise ValueError(
                f"body_position_ema_mode must be one of {allowed} (got {raw!r})"
            )
        return mode

    @staticmethod
    def compute_evidence(ctx) -> pd.DataFrame:
        """Compute and attach the evidence columns used by the filters.

        Ctx-based API (SweepContext) per the implementation plan ground rules.
        """
        df = ctx.df
        config = ctx.config
        o = PatternEligibilityEvaluator._col(df, "open")
        h = PatternEligibilityEvaluator._col(df, "high")
        l = PatternEligibilityEvaluator._col(df, "low")
        c = PatternEligibilityEvaluator._col(df, "close")
        atr = PatternEligibilityEvaluator._col(df, "atr")
        atr_safe = atr.where(np.isfinite(atr) & (atr > 0))
        ema_fast = PatternEligibilityEvaluator._col(df, "ema_fast")
        ema_slow = PatternEligibilityEvaluator._col(df, "ema_slow")

        body = (c - o).abs()
        rng = h - l
        body_atr_ratio = body / atr_safe
        range_atr_ratio = rng / atr_safe

        lookback = get_positive_int(config, "big_body_lookback", 10)
        min_hist = get_positive_int(config, "big_body_min_history", 10)
        hist_mean = body.shift(1).rolling(
            lookback, min_periods=min_hist
        ).mean()
        big_body_ratio = body / hist_mean.where(hist_mean > 0)

        close_location = (c - l) / rng.where(rng > 0)
        prev_body = body.shift(1)
        engulf_body_ratio = body / prev_body.where(prev_body > 0)

        upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
        lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
        upper_wick_frac = upper_wick / rng.where(rng > 0)
        lower_wick_frac = lower_wick / rng.where(rng > 0)

        body_low = pd.concat([o, c], axis=1).min(axis=1)
        body_high = pd.concat([o, c], axis=1).max(axis=1)
        body_size = (body_high - body_low).where(body > 0)

        def _position(ema):
            above = (
                100.0 * (body_high - np.maximum(body_low, ema)).clip(lower=0)
                / body_size
            )
            below = (
                100.0 * (np.minimum(body_high, ema) - body_low).clip(lower=0)
                / body_size
            )
            return above.clip(0.0, 100.0), below.clip(0.0, 100.0)

        above_fast, below_fast = _position(ema_fast)
        above_slow, below_slow = _position(ema_slow)

        close_distance = (c - ema_fast) / atr_safe
        body_low_distance = (body_low - ema_fast) / atr_safe
        body_high_distance = (body_high - ema_fast) / atr_safe

        values = {
            "body_atr_ratio": body_atr_ratio,
            "range_atr_ratio": range_atr_ratio,
            "big_body_ratio": big_body_ratio,
            "close_location": close_location,
            "engulf_body_ratio": engulf_body_ratio,
            "upper_wick_frac": upper_wick_frac,
            "lower_wick_frac": lower_wick_frac,
            "above_pct_ema_fast": above_fast,
            "below_pct_ema_fast": below_fast,
            "above_pct_ema_slow": above_slow,
            "below_pct_ema_slow": below_slow,
            "close_distance_ema_atr": close_distance,
            "body_low_distance_ema_atr": body_low_distance,
            "body_high_distance_ema_atr": body_high_distance,
        }
        out = df.copy()
        for name, series in values.items():
            out[name] = pd.to_numeric(series, errors="coerce")
        return out

    @staticmethod
    def _row_index(df: pd.DataFrame, candidate) -> Optional[Any]:
        idx = getattr(candidate, "index", None)
        if idx is not None:
            try:
                if idx in df.index:
                    return idx
            except Exception:
                pass
        bar_end = getattr(candidate, "bar_end", None)
        if bar_end is not None and "datetime" in df.columns and len(df):
            try:
                target = pd.Timestamp(bar_end)
                dts = pd.to_datetime(df["datetime"])
                if target.tzinfo is not None and dts.dt.tz is None:
                    target = target.tz_localize(None)
                elif target.tzinfo is None and dts.dt.tz is not None:
                    target = target.tz_localize(dts.dt.tz)
                mask = dts == target
                if bool(mask.any()):
                    return df.index[mask][0]
            except Exception:
                pass
        return None

    @staticmethod
    def _as_bool(value: Any) -> bool:
        try:
            if value is None:
                return False
            if isinstance(value, float) and value != value:
                return False
            return bool(value)
        except Exception:
            return False

    @staticmethod
    def _body_position_ok(
        above_fast: float,
        below_fast: float,
        above_slow: float,
        below_slow: float,
        direction: int,
        mode: str,
        threshold: float,
    ) -> bool:
        vals_fast = above_fast if direction > 0 else below_fast
        vals_slow = above_slow if direction > 0 else below_slow
        if vals_fast != vals_fast or vals_slow != vals_slow:
            return False  # doji/undefined body position is not 100%
        if mode == "FAST_ONLY":
            return vals_fast >= threshold
        if mode == "SLOW_ONLY":
            return vals_slow >= threshold
        if mode == "EITHER_EMA":
            return max(vals_fast, vals_slow) >= threshold
        return vals_fast >= threshold and vals_slow >= threshold

    @staticmethod
    def evaluate(ctx, candidates: Iterable[Any]) -> List[Any]:
        """Annotate candidates with ``pattern_eligible`` / rejection reasons."""
        df = ctx.df
        config = ctx.config
        cand_list = list(candidates or [])
        # Always ensure the contract field exists, even when filters are off.
        for cand in cand_list:
            if not hasattr(cand, "pattern_eligible"):
                try:
                    cand.pattern_eligible = True
                except Exception:
                    pass
        if not get_boolean(config, "pattern_quality_filters_enabled", False):
            for cand in cand_list:
                try:
                    cand.pattern_eligible = True
                except Exception:
                    pass
            return cand_list

        evidence = PatternEligibilityEvaluator.compute_evidence(ctx)
        # Publish the evidence columns on ctx.df (inside the quality-filter
        # flag, so default legacy output is unchanged).
        for col in _BODY_POSITION_COLUMNS:
            df[col] = evidence[col]

        big_body_hist = get_boolean(
            config, "big_body_historical_baseline_enabled", False
        )
        big_body_loc = get_boolean(
            config, "big_body_close_location_enabled", False
        )
        pin_bar_on = get_boolean(config, "pin_bar_quality_enabled", False)
        pin_wick_on = get_boolean(
            config, "pin_bar_wick_quality_enabled", False
        )
        engulf_on = get_boolean(config, "engulfing_quality_enabled", False)
        body_pos_on = get_boolean(config, "body_position_enabled", False)
        ext_evidence_on = get_boolean(
            config, "ema_extension_evidence_enabled", False
        )

        big_body_mult = get_positive_float(
            config, "big_body_multiplier", 1.5
        )
        bull_close_min = PatternEligibilityEvaluator._unit_float(
            config, "bull_close_location_min", 0.75
        )
        bear_close_max = PatternEligibilityEvaluator._unit_float(
            config, "bear_close_location_max", 0.25
        )
        body_atr_min = get_nonnegative_float(
            config, "big_body_body_atr_min", 0.5
        )
        pin_min_range = get_nonnegative_float(
            config, "min_range_atr_mult", 0.2
        )
        engulf_min_ratio = get_positive_float(
            config, "engulf_min_body_ratio", 1.2
        )
        engulf_strict = get_boolean(config, "engulf_strict", False)
        engulf_same_session = get_boolean(
            config, "engulfing_same_session_only", True
        )
        buy_pct = PatternEligibilityEvaluator._pct_float(
            config, "buy_body_above_ema_pct", 75.0
        )
        sell_pct = PatternEligibilityEvaluator._pct_float(
            config, "sell_body_below_ema_pct", 75.0
        )
        ema_mode = PatternEligibilityEvaluator._ema_mode(config)
        ext_mult = get_nonnegative_float(
            config, "pattern_position_atr_mult", 1.5
        )

        prev_open = PatternEligibilityEvaluator._col(df, "open").shift(1)
        prev_close = PatternEligibilityEvaluator._col(df, "close").shift(1)
        o_series = PatternEligibilityEvaluator._col(df, "open")
        c_series = PatternEligibilityEvaluator._col(df, "close")

        for cand in cand_list:
            idx = PatternEligibilityEvaluator._row_index(df, cand)
            direction = int(getattr(cand, "direction", 0) or 0)
            method = str(getattr(cand, "method", "") or "").upper()
            reasons: List[str] = []
            if idx is None or direction == 0:
                cand.pattern_eligible = False
                cand.rejection_reasons = list(
                    dict.fromkeys(list(getattr(cand, "rejection_reasons", []) or [])
                                  + ["NO_ROW"])
                )
                continue

            raw_pattern = str(getattr(cand, "raw_pattern", "") or "")
            if not raw_pattern:
                if direction > 0:
                    raw_pattern = str(
                        df.at[idx, "bullish_pattern_raw"]
                        if "bullish_pattern_raw" in df.columns
                        else df.at[idx, "bullish_pattern"]
                    ) if ("bullish_pattern_raw" in df.columns or "bullish_pattern" in df.columns) else ""
                else:
                    raw_pattern = str(
                        df.at[idx, "bearish_pattern_raw"]
                        if "bearish_pattern_raw" in df.columns
                        else df.at[idx, "bearish_pattern"]
                    ) if ("bearish_pattern_raw" in df.columns or "bearish_pattern" in df.columns) else ""
            pattern_lower = raw_pattern.strip().lower()

            # ---- Candle-pattern quality (CANDLE_PATTERN method only) ----
            if method == "CANDLE_PATTERN":
                if "big body" in pattern_lower:
                    if big_body_hist:
                        ratio = df.at[idx, "big_body_ratio"]
                        if not PatternEligibilityEvaluator._as_bool(
                            pd.notna(ratio) and float(ratio) >= big_body_mult
                        ):
                            reasons.append("BIG_BODY_HISTORICAL_BASELINE")
                    if big_body_loc:
                        loc = df.at[idx, "close_location"]
                        if direction > 0:
                            ok = pd.notna(loc) and float(loc) >= bull_close_min
                        else:
                            ok = pd.notna(loc) and float(loc) <= bear_close_max
                        if not ok:
                            reasons.append("BIG_BODY_CLOSE_LOCATION")
                        if body_atr_min > 0:
                            bar = df.at[idx, "body_atr_ratio"]
                            if not (pd.notna(bar) and float(bar) >= body_atr_min):
                                reasons.append("BIG_BODY_BODY_ATR")

                if "pin bar" in pattern_lower:
                    if pin_bar_on:
                        rng_ratio = df.at[idx, "range_atr_ratio"]
                        if pin_min_range > 0:
                            if not (
                                pd.notna(rng_ratio)
                                and float(rng_ratio) >= pin_min_range
                            ):
                                reasons.append("PIN_BAR_RANGE_ATR")
                    if pin_wick_on:
                        lo_f = df.at[idx, "lower_wick_frac"]
                        up_f = df.at[idx, "upper_wick_frac"]
                        cloc = df.at[idx, "close_location"]
                        if direction > 0:
                            ok = (
                                pd.notna(lo_f) and float(lo_f) >= 0.55
                                and pd.notna(up_f) and float(up_f) <= 0.20
                                and pd.notna(cloc) and float(cloc) >= 0.70
                            )
                        else:
                            ok = (
                                pd.notna(up_f) and float(up_f) >= 0.55
                                and pd.notna(lo_f) and float(lo_f) <= 0.20
                                and pd.notna(cloc) and float(cloc) <= 0.30
                            )
                        if not ok:
                            reasons.append("PIN_BAR_WICK_QUALITY")

                if "engulfing" in pattern_lower:
                    if engulf_on:
                        ratio = df.at[idx, "engulf_body_ratio"]
                        if not (
                            pd.notna(ratio) and float(ratio) >= engulf_min_ratio
                        ):
                            reasons.append("ENGULF_BODY_RATIO")
                        if engulf_strict:
                            po = prev_open.at[idx]
                            pc = prev_close.at[idx]
                            co = o_series.at[idx]
                            cc = c_series.at[idx]
                            if not (
                                pd.notna(po) and pd.notna(pc)
                                and pd.notna(co) and pd.notna(cc)
                            ):
                                strict_ok = False
                            elif direction > 0:
                                strict_ok = (
                                    float(co) < float(pc)
                                    and float(cc) > float(po)
                                )
                            else:
                                strict_ok = (
                                    float(co) > float(pc)
                                    and float(cc) < float(po)
                                )
                            if not strict_ok:
                                reasons.append("ENGULF_STRICT")
                        if engulf_same_session and "datetime" in df.columns:
                            try:
                                days = pd.to_datetime(df["datetime"]).dt.date
                                prev_days = days.shift(1)
                                if pd.notna(prev_days.at[idx]) and (
                                    days.at[idx] != prev_days.at[idx]
                                ):
                                    reasons.append("CROSS_SESSION")
                            except Exception:
                                pass

            # ---- Body position vs EMA (method-specific, exemptions) ------
            if body_pos_on and method not in _BODY_POSITION_EXEMPT:
                threshold = buy_pct if direction > 0 else sell_pct
                ok = PatternEligibilityEvaluator._body_position_ok(
                    df.at[idx, "above_pct_ema_fast"],
                    df.at[idx, "below_pct_ema_fast"],
                    df.at[idx, "above_pct_ema_slow"],
                    df.at[idx, "below_pct_ema_slow"],
                    direction,
                    ema_mode,
                    threshold,
                )
                if not ok:
                    reasons.append("BODY_POSITION_EMA")

            # ---- EMA extension evidence (new path only) -------------------
            if (
                ext_evidence_on
                and ext_mult > 0
                and method not in _EMA_EXTENSION_EXEMPT
            ):
                if direction > 0:
                    dist = df.at[idx, "body_low_distance_ema_atr"]
                    if pd.notna(dist) and float(dist) > ext_mult:
                        reasons.append("EMA_EXTENSION_BODY")
                else:
                    dist = df.at[idx, "body_high_distance_ema_atr"]
                    if pd.notna(dist) and float(dist) < -ext_mult:
                        reasons.append("EMA_EXTENSION_BODY")

            existing = list(getattr(cand, "rejection_reasons", []) or [])
            merged = list(dict.fromkeys(existing + reasons))
            try:
                cand.rejection_reasons = merged
            except Exception:
                pass
            try:
                cand.pattern_eligible = not merged
            except Exception:
                pass

        return cand_list


__all__ = ["PatternEligibilityEvaluator"]
