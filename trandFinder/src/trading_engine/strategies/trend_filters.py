"""TrendFilters: the trend-condition chain that builds the up/down masks.

Runs every directional filter in order - slope floor, EMA alignment,
sideways-market gap, trend strength, absolute minimum slope, slope
acceleration, HTF alignment, price position and trend establishment -
snapping survivor counts into the sweep's funnel after every stage.

The slope measure is mode-aware: "angle" uses the legacy degrees-per-bar
columns; "atr" uses the ATR-normalized per-bar EMA move (comparable across
instruments and volatility regimes).
"""

from __future__ import annotations

import logging

import numpy as np

from trading_engine.utils.guards import (
    get_nonnegative_float,
    get_nonnegative_int,
    resolve_config_value,
)

_log = logging.getLogger(__name__)


class TrendFilters:
    """Build ``up``/``down`` trend masks through the full filter chain."""

    @staticmethod
    def apply(ctx):
        """Populate ctx.up/ctx.down and the threshold fields (ctx.df in place
        for the derived columns the chain needs)."""
        df = ctx.df
        config = ctx.config
        min_slope = ctx.min_slope

        # ---- Mode-aware slope measure ----
        slope_mode = str(getattr(config, "slope_mode", "angle") or "angle").strip().lower()
        if slope_mode == "atr":
            _atr_safe = df["atr"].replace(0, np.nan)
            df["ema_fast_slope_norm"] = df["ema_fast"].diff() / _atr_safe
            df["ema_slow_slope_norm"] = df["ema_slow"].diff() / _atr_safe
            _slope_f = df["ema_fast_slope_norm"]
            _slope_s = df["ema_slow_slope_norm"]
            _slope_thresh = resolve_config_value(
                config, "min_slope_atr", 0.10, get_nonnegative_float,
                float(getattr(config, "min_slope_atr", 0.10) or 0.10),
            )
            _slope_f_col, _slope_s_col = "ema_fast_slope_norm", "ema_slow_slope_norm"
        else:
            _slope_f = df["ema_fast_slope_deg"]
            _slope_s = df["ema_slow_slope_deg"]
            _slope_thresh = min_slope
            _slope_f_col, _slope_s_col = "ema_fast_slope_deg", "ema_slow_slope_deg"

        ctx.slope_mode = slope_mode
        ctx.slope_thresh = _slope_thresh
        ctx.slope_f_col = _slope_f_col
        ctx.slope_s_col = _slope_s_col
        _log.debug("[trendfilters] start | tf=%s bars=%d slope_mode=%s thresh=%.4f",
                   ctx.tf_name, len(df), slope_mode, _slope_thresh)

        # Per-stage survivor counts for one compact kill-summary line.
        _stage_counts = []

        def _snap(stage, long_mask, short_mask):
            ctx.funnel.snap(stage, long_mask, short_mask)
            _stage_counts.append((stage, int(long_mask.sum())))

        up = (_slope_f >= _slope_thresh) & (_slope_s >= _slope_thresh)
        down = (_slope_f <= -_slope_thresh) & (_slope_s <= -_slope_thresh)
        _snap("slope", up, down)

        if config.require_ema_alignment:
            up = up & (df["ema_fast"] > df["ema_slow"])
            down = down & (df["ema_fast"] < df["ema_slow"])
        _snap("align", up, down)

        if config.avoid_sideways_market:
            gap = (df["ema_fast"] - df["ema_slow"]).abs()
            min_gap = df["close"].rolling(10, min_periods=1).std().fillna(0) * 0.05
            up = up & (gap > min_gap)
            down = down & (gap > min_gap)
        _snap("sideways", up, down)

        # Trend strength filter: only enter when slope significantly exceeds minimum
        trend_strength = resolve_config_value(
            config, "trend_strength_mult", 1.0, get_nonnegative_float,
            float(getattr(config, "trend_strength_mult", 1.2) or 1.0),
        )
        if trend_strength > 1.0:
            up = up & (_slope_f >= _slope_thresh * trend_strength)
            down = down & (_slope_f <= -_slope_thresh * trend_strength)
        _snap("strength", up, down)

        # Absolute minimum slope filter: hard floor regardless of trend_strength_mult.
        # NOTE: the value is expressed in the ACTIVE slope unit - degrees in
        # angle mode, ATR-fractions in atr mode (set 0 to disable in atr mode).
        abs_min_slope = resolve_config_value(
            config, "absolute_min_slope", 0.0, get_nonnegative_float,
            float(getattr(config, "absolute_min_slope", 0.0) or 0.0),
        )
        if abs_min_slope > 0:
            up = up & (_slope_f >= abs_min_slope)
            down = down & (_slope_f <= -abs_min_slope)
        _snap("absmin", up, down)

        # Slope acceleration filter: only enter when fast EMA slope is accelerating.
        # Current bar slope must be >= average of previous N bars.
        # Avoids entries on fading trends where momentum is declining.
        slope_accel_bars = resolve_config_value(
            config, "slope_acceleration_lookback", 2, get_nonnegative_int,
            int(getattr(config, "slope_acceleration_lookback", 0) or 0),
        )
        if slope_accel_bars > 0:
            _avg_prev = _slope_f.rolling(
                slope_accel_bars, min_periods=slope_accel_bars
            ).mean().shift(1)
            _accel_long = _slope_f >= _avg_prev
            _accel_short = _slope_f <= _avg_prev
            up = up & _accel_long
            down = down & _accel_short
        _snap("accel", up, down)

        # === MARKET DIRECTION FILTERS ===

        # A1: HTF trend alignment at entry
        # Only enter when the higher timeframe trend matches the trade direction.
        if bool(getattr(config, "require_htf_alignment", False)) and "htf_trend" in df.columns:
            up = up & (df["htf_trend"] == 1)
            down = down & (df["htf_trend"] == -1)
        if bool(getattr(config, "require_htf2_alignment", False)) and "htf2_trend" in df.columns:
            up = up & (df["htf2_trend"] == 1)
            down = down & (df["htf2_trend"] == -1)
        _snap("htf", up, down)

        # A2: Price position relative to EMAs
        # For longs: price must be above both EMAs. For shorts: below both.
        if bool(getattr(config, "require_price_above_emas", False)):
            up = up & (df["close"] > df["ema_fast"]) & (df["close"] > df["ema_slow"])
        if bool(getattr(config, "require_price_below_emas", False)):
            down = down & (df["close"] < df["ema_fast"]) & (df["close"] < df["ema_slow"])
        _snap("price", up, down)

        # A3: Trend establishment - require consistent slope for N bars
        # Avoids entering at the very start of a tentative trend change.
        min_trend_bars = int(getattr(config, "min_trend_bars", 0) or 0)
        if min_trend_bars > 0:
            _up_slope = _slope_f > 0
            _down_slope = _slope_f < 0
            _trend_ok_long = _up_slope.rolling(
                min_trend_bars, min_periods=min_trend_bars
            ).sum() >= min_trend_bars
            _trend_ok_short = _down_slope.rolling(
                min_trend_bars, min_periods=min_trend_bars
            ).sum() >= min_trend_bars
            up = up & _trend_ok_long
            down = down & _trend_ok_short
        _snap("trendbars", up, down)

        # Store the results on the sweep context.
        ctx.up = up
        ctx.down = down
        ctx.trend_strength = trend_strength
        ctx.abs_min_slope = abs_min_slope
        ctx.slope_accel_bars = slope_accel_bars
        ctx.min_trend_bars = min_trend_bars

        if _log.isEnabledFor(logging.DEBUG):
            _log.debug(
                "[trendfilters] chain done | up=%d down=%d strength=%.1f absmin=%.1f "
                "accel=%d trend_bars=%d",
                int(up.sum()), int(down.sum()), trend_strength,
                abs_min_slope, slope_accel_bars, min_trend_bars,
            )
            _kills = []
            _prev_c = None
            for _st, _c in _stage_counts:
                if _prev_c is not None and _c < _prev_c:
                    _kills.append(f"{_st}={_prev_c - _c}")
                _prev_c = _c
            if _kills:
                _log.debug("[trendfilters] kills | %s", " ".join(_kills))

        # Per-timeframe config summary (kept here: it describes this chain).
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug(
                "[strategy] config | tf=%s bars=%d fast=%d slow=%d atr=%d warmup=%d "
                "slope=%s thresh=%.4f rr=%.1f big_body=%.1f | align=%s sideways=%s strength=%.1f "
                "accel=%d htf=%s htf2=%s price_pos=%s trend_bars=%d dag=%s regime=%s "
                "allow_long=%s allow_short=%s",
                ctx.tf_name, len(df), ctx.fast, ctx.slow, ctx.atr_period, ctx.warmup_bars,
                slope_mode, _slope_thresh, ctx.rr, ctx.big_body_mult,
                bool(getattr(config, "require_ema_alignment", False)),
                bool(getattr(config, "avoid_sideways_market", False)),
                trend_strength,
                slope_accel_bars,
                bool(getattr(config, "require_htf_alignment", False)),
                bool(getattr(config, "require_htf2_alignment", False)),
                bool(getattr(config, "require_price_above_emas", False))
                or bool(getattr(config, "require_price_below_emas", False)),
                min_trend_bars,
                ctx.use_dag,
                bool(getattr(config, "regime_detection_enabled", False)),
                bool(getattr(config, "allow_long", True)),
                bool(config.allow_short),
            )
        return ctx
