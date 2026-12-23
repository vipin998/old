"""ExitPlanner: SL/TP computation and every target adjustment.

Plans the exit side for the assembled signals:

1. Base SL/TP (ATR path with vol-adaptive/ swing stops, or candle-risk path)
2. NaN fallback guards (SL-GUARD / TP-GUARD warnings)
3. Trend-engine SL/TP override (wide stop, far target)
4. Max stop-loss constraint per timeframe
5. Target constraints (percentage / min / max per timeframe)
6. Conditional (pattern) target multipliers
7. Dynamic targets (ATR percentile + slope strength)
8. Regime-based target scaling (trend x1.3 / range x0.8)
9. Target-to-SL ratio validation
10. Multi-TP level columns (informational)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)


class ExitPlanner:
    """SL/TP planning, target widening/scaling and validation."""

    @staticmethod
    def apply(ctx):
        df = ctx.df
        config = ctx.config
        long_entry = ctx.long_entry
        short_entry = ctx.short_entry
        _regime_on = ctx.regime_on
        min_slope = ctx.min_slope
        rr = ctx.rr

        use_atr = bool(getattr(config, "use_atr_sl_tp", False)) or bool(getattr(config, "high_winrate_mode", False))
        atr_sl_mult = float(getattr(config, "atr_sl_mult", 1.5) or 1.5)
        atr_tp_mult = float(getattr(config, "atr_tp_mult", 0.6) or 0.6)
        sl_buffer_mult = float(getattr(config, "sl_buffer_mult", 0.0) or 0.0)
        use_swing_sl = bool(getattr(config, "use_swing_sl", False))
        swing_lookback = int(getattr(config, "swing_lookback", 5) or 5)
        vol_sl_adjust = bool(getattr(config, "volatility_sl_adjust", False))
        _log.debug("[exitplanner] start | signals=%d mode=%s sl_mult=%.2f tp_mult=%.2f "
                   "swing=%s vol_adjust=%s buffer=%.2f",
                   int((df["signal"] != 0).sum()),
                   "atr" if use_atr else "candle",
                   atr_sl_mult, atr_tp_mult, use_swing_sl, vol_sl_adjust,
                   sl_buffer_mult)

        candle_risk = (df["high"] - df["low"]).replace(0, np.nan)

        if use_atr:
            # B3: Volatility-adaptive SL multiplier
            # Widen stops during high volatility, tighten during low volatility.
            if vol_sl_adjust:
                _atr_sma = df["atr"].rolling(20, min_periods=1).mean().replace(0, float("inf"))
                _eff_sl_mult = atr_sl_mult * (df["atr"] / _atr_sma).clip(0.5, 2.0)
            else:
                _eff_sl_mult = atr_sl_mult

            _sl_dist = df["atr"] * _eff_sl_mult

            if use_swing_sl:
                # B2: Swing-based SL — place at recent swing extreme.
                # Swing low/high act as natural support/resistance levels,
                # making stops harder to hunt.
                _swing_low = df["low"].rolling(swing_lookback, min_periods=1).min()
                _swing_high = df["high"].rolling(swing_lookback, min_periods=1).max()
                df.loc[long_entry, "stop_loss"] = _swing_low - _sl_dist * sl_buffer_mult
                df.loc[short_entry, "stop_loss"] = _swing_high + _sl_dist * sl_buffer_mult
            else:
                # B1: Standard ATR SL with buffer
                # The buffer shifts the stop further from the obvious level.
                df.loc[long_entry, "stop_loss"] = df.loc[long_entry, "entry_price"] - _sl_dist * (1 + sl_buffer_mult)
                df.loc[short_entry, "stop_loss"] = df.loc[short_entry, "entry_price"] + _sl_dist * (1 + sl_buffer_mult)

            df.loc[long_entry, "target"] = df.loc[long_entry, "entry_price"] + df.loc[long_entry, "atr"] * atr_tp_mult
            df.loc[short_entry, "target"] = df.loc[short_entry, "entry_price"] - df.loc[short_entry, "atr"] * atr_tp_mult
        else:
            if use_swing_sl:
                _swing_low = df["low"].rolling(swing_lookback, min_periods=1).min()
                _swing_high = df["high"].rolling(swing_lookback, min_periods=1).max()
                df.loc[long_entry, "stop_loss"] = _swing_low - candle_risk * sl_buffer_mult * 0.5
                df.loc[short_entry, "stop_loss"] = _swing_high + candle_risk * sl_buffer_mult * 0.5
            else:
                df.loc[long_entry, "stop_loss"] = df.loc[long_entry, "low"] - candle_risk * sl_buffer_mult * 0.5
                df.loc[short_entry, "stop_loss"] = df.loc[short_entry, "high"] + candle_risk * sl_buffer_mult * 0.5
            df.loc[long_entry, "target"] = df.loc[long_entry, "high"] + candle_risk.loc[long_entry] * rr
            df.loc[short_entry, "target"] = df.loc[short_entry, "low"] - candle_risk.loc[short_entry] * rr

        # Apply NaN fallback for SL/TP on signal rows
        if bool(getattr(config, "trade_validate_sl_tp", True)):
            fallback_sl_pct = float(getattr(config, "fallback_sl_pct", 0.01) or 0.01)
            for _mask, _sign in [(long_entry, 1), (short_entry, -1)]:
                if not _mask.any():
                    continue
                _sl_nan = _mask & df["stop_loss"].isna()
                _tgt_nan = _mask & df["target"].isna()
                if _sl_nan.any():
                    _ep = df.loc[_sl_nan, "entry_price"]
                    if _sign == 1:
                        df.loc[_sl_nan, "stop_loss"] = _ep * (1 - fallback_sl_pct)
                    else:
                        df.loc[_sl_nan, "stop_loss"] = _ep * (1 + fallback_sl_pct)
                    print(f"  [SL-GUARD] {int(_sl_nan.sum())} signal(s) with NaN SL "
                          f"— applied {fallback_sl_pct*100:.1f}% fallback SL")
                    _log.warning(
                        "[exitplanner] SL-GUARD: %d signal(s) with NaN SL - applied %.1f%% "
                        "fallback (investigate NaN source; risk profile changed)",
                        int(_sl_nan.sum()), fallback_sl_pct * 100,
                    )
                if _tgt_nan.any():
                    _ep = df.loc[_tgt_nan, "entry_price"]
                    if _sign == 1:
                        df.loc[_tgt_nan, "target"] = _ep * (1 + fallback_sl_pct * 2)
                    else:
                        df.loc[_tgt_nan, "target"] = _ep * (1 - fallback_sl_pct * 2)
                    print(f"  [TP-GUARD] {int(_tgt_nan.sum())} signal(s) with NaN target "
                          f"— applied {fallback_sl_pct*200:.1f}% fallback target")
                    _log.warning(
                        "[exitplanner] TP-GUARD: %d signal(s) with NaN target - applied %.1f%% "
                        "fallback (investigate NaN source; risk profile changed)",
                        int(_tgt_nan.sum()), fallback_sl_pct * 200,
                    )

        # Trend-engine SL/TP: wider stop and far target. When ATR trailing is
        # enabled (trend_atr_trail_enabled), the trail — not the target — is
        # what actually locks in the profit.
        if _regime_on and (ctx.trend_long.any() or ctx.trend_short.any()):
            _tsl = float(getattr(config, "trend_sl_atr_mult", 1.3) or 1.3)
            _ttp = float(getattr(config, "trend_tp_atr_mult", 4.0) or 4.0)
            _sig_rows = df["signal"] != 0
            _t_long_rows = _sig_rows & ctx.trend_long
            _t_short_rows = _sig_rows & ctx.trend_short
            _atr_val = df["atr"]
            _ep = df["entry_price"]
            if _t_long_rows.any():
                df.loc[_t_long_rows, "stop_loss"] = (
                    _ep[_t_long_rows] - _atr_val[_t_long_rows] * _tsl)
                df.loc[_t_long_rows, "target"] = (
                    _ep[_t_long_rows] + _atr_val[_t_long_rows] * _ttp)
            if _t_short_rows.any():
                df.loc[_t_short_rows, "stop_loss"] = (
                    _ep[_t_short_rows] + _atr_val[_t_short_rows] * _tsl)
                df.loc[_t_short_rows, "target"] = (
                    _ep[_t_short_rows] - _atr_val[_t_short_rows] * _ttp)
            _log.debug("[exitplanner] trend-engine SL/TP | long=%d short=%d "
                       "(sl=%.1fx atr tp=%.1fx atr)",
                       int(_t_long_rows.sum()), int(_t_short_rows.sum()), _tsl, _ttp)

        # Apply max stop loss constraint per timeframe
        max_sl_per_tf = getattr(config, "max_stop_loss_per_timeframe", {})
        if max_sl_per_tf:
            tf_value = getattr(config, "timeframe", None)
            if tf_value:
                max_sl = max_sl_per_tf.get(tf_value.value if hasattr(tf_value, "value") else str(tf_value))
                if max_sl is not None and max_sl > 0:
                    # For long entries: stop_loss = entry_price - min(calculated_distance, max_sl)
                    long_mask = df["signal"] == 1
                    if long_mask.any():
                        long_entry_price = df.loc[long_mask, "entry_price"]
                        long_sl = df.loc[long_mask, "stop_loss"]
                        sl_distance = (long_entry_price - long_sl).clip(lower=0)
                        capped_distance = sl_distance.clip(upper=max_sl)
                        df.loc[long_mask, "stop_loss"] = long_entry_price - capped_distance

                    # For short entries: stop_loss = entry_price + min(calculated_distance, max_sl)
                    short_mask = df["signal"] == -1
                    if short_mask.any():
                        short_entry_price = df.loc[short_mask, "entry_price"]
                        short_sl = df.loc[short_mask, "stop_loss"]
                        sl_distance = (short_sl - short_entry_price).clip(lower=0)
                        capped_distance = sl_distance.clip(upper=max_sl)
                        df.loc[short_mask, "stop_loss"] = short_entry_price + capped_distance

        # Apply enhanced target constraints
        tf_value = getattr(config, "timeframe", None)
        tf_str = tf_value.value if hasattr(tf_value, "value") else str(tf_value) if tf_value else None

        # Get target configuration
        target_ranges = getattr(config, "target_ranges_per_timeframe", {})
        conditional_tgt = getattr(config, "conditional_targets", {})
        dyn_tgt = getattr(config, "dynamic_targets", {})
        val_rules = getattr(config, "validation_rules", {})

        # Apply min/max target constraints
        if tf_str and target_ranges:
            tf_config = target_ranges.get(tf_str, {})
            if tf_config:
                min_tgt = tf_config.get("min")
                max_tgt = tf_config.get("max")
                pct_tgt = tf_config.get("percentage")
                _log.debug("[exitplanner] target range | tf=%s min=%s max=%s pct=%s",
                           tf_str, min_tgt, max_tgt, pct_tgt)

                # Apply percentage-based targets
                if pct_tgt is not None and pct_tgt > 0:
                    long_mask = df["signal"] == 1
                    short_mask = df["signal"] == -1
                    if long_mask.any():
                        df.loc[long_mask, "target"] = df.loc[long_mask, "entry_price"] * (1 + pct_tgt)
                    if short_mask.any():
                        df.loc[short_mask, "target"] = df.loc[short_mask, "entry_price"] * (1 - pct_tgt)

                # Apply min target constraint
                if min_tgt is not None and min_tgt > 0:
                    long_mask = df["signal"] == 1
                    short_mask = df["signal"] == -1
                    if long_mask.any():
                        long_entry_price = df.loc[long_mask, "entry_price"]
                        long_tgt = df.loc[long_mask, "target"]
                        tgt_distance = (long_tgt - long_entry_price).clip(lower=0)
                        boosted_distance = tgt_distance.clip(lower=min_tgt)
                        df.loc[long_mask, "target"] = long_entry_price + boosted_distance
                    if short_mask.any():
                        short_entry_price = df.loc[short_mask, "entry_price"]
                        short_tgt = df.loc[short_mask, "target"]
                        tgt_distance = (short_entry_price - short_tgt).clip(lower=0)
                        boosted_distance = tgt_distance.clip(lower=min_tgt)
                        df.loc[short_mask, "target"] = short_entry_price - boosted_distance

                # Apply max target constraint
                if max_tgt is not None and max_tgt > 0:
                    long_mask = df["signal"] == 1
                    short_mask = df["signal"] == -1
                    if long_mask.any():
                        long_entry_price = df.loc[long_mask, "entry_price"]
                        long_tgt = df.loc[long_mask, "target"]
                        tgt_distance = (long_tgt - long_entry_price).clip(lower=0)
                        capped_distance = tgt_distance.clip(upper=max_tgt)
                        df.loc[long_mask, "target"] = long_entry_price + capped_distance
                    if short_mask.any():
                        short_entry_price = df.loc[short_mask, "entry_price"]
                        short_tgt = df.loc[short_mask, "target"]
                        tgt_distance = (short_entry_price - short_tgt).clip(lower=0)
                        capped_distance = tgt_distance.clip(upper=max_tgt)
                        df.loc[short_mask, "target"] = short_entry_price - capped_distance

        # Apply conditional targets based on pattern type
        if conditional_tgt:
            for pattern, config_data in conditional_tgt.items():
                if isinstance(config_data, dict):
                    multiplier = config_data.get("multiplier", 1.0)
                else:
                    multiplier = float(config_data) if config_data else 1.0

                if multiplier != 1.0:
                    pattern_mask = df["pattern"] == pattern
                    if pattern_mask.any():
                        current_tgt = df.loc[pattern_mask, "target"].copy()
                        entry_price = df.loc[pattern_mask, "entry_price"]

                        long_pattern_mask = pattern_mask & (df["signal"] == 1)
                        short_pattern_mask = pattern_mask & (df["signal"] == -1)

                        if long_pattern_mask.any():
                            tgt_distance = (current_tgt[long_pattern_mask] - entry_price[long_pattern_mask]).clip(lower=0)
                            adjusted_distance = tgt_distance * multiplier
                            df.loc[long_pattern_mask, "target"] = entry_price[long_pattern_mask] + adjusted_distance

                        if short_pattern_mask.any():
                            tgt_distance = (entry_price[short_pattern_mask] - current_tgt[short_pattern_mask]).clip(lower=0)
                            adjusted_distance = tgt_distance * multiplier
                            df.loc[short_pattern_mask, "target"] = entry_price[short_pattern_mask] - adjusted_distance

                        if _log.isEnabledFor(logging.DEBUG):
                            _log.debug("[exitplanner] conditional target | pattern=%s "
                                       "x%.2f rows=%d", pattern, multiplier,
                                       int(pattern_mask.sum()))

        # Apply dynamic targets based on market conditions
        if dyn_tgt and dyn_tgt.get("enabled", False):
            use_atr_mult = dyn_tgt.get("use_atr_multiplier", True)
            use_slope_adj = dyn_tgt.get("use_slope_adjustment", True)
            _log.debug("[exitplanner] dynamic targets | atr_mult=%s slope_adj=%s",
                       use_atr_mult, use_slope_adj)

            if use_atr_mult and use_atr:
                atr_range = dyn_tgt.get("atr_multiplier_range", {"min": 0.5, "max": 2.0})
                min_mult = atr_range.get("min", 0.5)
                max_mult = atr_range.get("max", 2.0)

                # Calculate ATR percentile for dynamic adjustment
                atr_percentile = df["atr"].rank(pct=True)
                atr_mult_adjustment = min_mult + (max_mult - min_mult) * atr_percentile

                long_mask = df["signal"] == 1
                short_mask = df["signal"] == -1

                if long_mask.any():
                    base_atr_tp = df.loc[long_mask, "atr"] * atr_tp_mult
                    dynamic_tp = base_atr_tp * atr_mult_adjustment[long_mask]
                    df.loc[long_mask, "target"] = df.loc[long_mask, "entry_price"] + dynamic_tp

                if short_mask.any():
                    base_atr_tp = df.loc[short_mask, "atr"] * atr_tp_mult
                    dynamic_tp = base_atr_tp * atr_mult_adjustment[short_mask]
                    df.loc[short_mask, "target"] = df.loc[short_mask, "entry_price"] - dynamic_tp

            if use_slope_adj:
                # Adjust targets based on EMA slope strength
                slope_strength = (df["ema_fast_slope_deg"].abs() / min_slope).clip(upper=3.0)
                slope_multiplier = 1.0 + (slope_strength - 1.0) * 0.3  # Up to 30% adjustment

                long_mask = df["signal"] == 1
                short_mask = df["signal"] == -1

                if long_mask.any():
                    entry_price = df.loc[long_mask, "entry_price"]
                    current_tgt = df.loc[long_mask, "target"]
                    tgt_distance = (current_tgt - entry_price).clip(lower=0)
                    adjusted_distance = tgt_distance * slope_multiplier[long_mask]
                    df.loc[long_mask, "target"] = entry_price + adjusted_distance

                if short_mask.any():
                    entry_price = df.loc[short_mask, "entry_price"]
                    current_tgt = df.loc[short_mask, "target"]
                    tgt_distance = (entry_price - current_tgt).clip(lower=0)
                    adjusted_distance = tgt_distance * slope_multiplier[short_mask]
                    df.loc[short_mask, "target"] = entry_price - adjusted_distance

        # === Regime-based target scaling (optional, exit-side regime filter) ===
        # Scale the already-widened target by the bar's market regime: bigger
        # targets when the trade aligns with the higher-timeframe trend,
        # smaller in range/chop. Counter-trend entries keep their target.
        _regime_scale = getattr(config, "regime_target_scaling", {}) or {}
        if _regime_scale.get("enabled", False) and "target" in df.columns:
            _trend_mult = float(_regime_scale.get("trend_multiplier", 1.3) or 1.0)
            _range_mult = float(_regime_scale.get("sideways_multiplier", 0.8) or 1.0)
            _has_target = df["target"].notna()
            # Alignment source: the regime engine when available, else htf_trend.
            if (bool(getattr(config, "regime_detection_enabled", False))
                    and "regime_valid" in df.columns and "regime_dir" in df.columns):
                _reg_valid = df["regime_valid"].fillna(False).astype(bool)
                _reg_dir = pd.to_numeric(df["regime_dir"], errors="coerce").fillna(0)
                _reg_name = df["regime"].fillna("").astype(str) if "regime" in df.columns else pd.Series("", index=df.index)
                _align_long = _reg_valid & (_reg_dir == 1) & (df["signal"] == 1) & _has_target
                _align_short = _reg_valid & (_reg_dir == -1) & (df["signal"] == -1) & _has_target
                _range_mask = _reg_valid & (_reg_name == "RANGE") & (df["signal"] != 0) & _has_target
            else:
                _htf = (pd.to_numeric(df["htf_trend"], errors="coerce").fillna(0)
                        if "htf_trend" in df.columns else pd.Series(0, index=df.index))
                _align_long = (_htf == 1) & (df["signal"] == 1) & _has_target
                _align_short = (_htf == -1) & (df["signal"] == -1) & _has_target
                _range_mask = (_htf == 0) & (df["signal"] != 0) & _has_target
            _trend_mask = _align_long | _align_short

            def _scale_targets(mask, mult):
                """Scale target DISTANCE (never the price) for masked rows."""
                if not mask.any():
                    return
                _long = mask & (df["signal"] == 1)
                _short = mask & (df["signal"] == -1)
                if _long.any():
                    _ep = df.loc[_long, "entry_price"]
                    _cur = df.loc[_long, "target"]
                    df.loc[_long, "target"] = _ep + (_cur - _ep).clip(lower=0) * mult
                if _short.any():
                    _ep = df.loc[_short, "entry_price"]
                    _cur = df.loc[_short, "target"]
                    df.loc[_short, "target"] = _ep - (_ep - _cur).clip(lower=0) * mult

            _scale_targets(_trend_mask, _trend_mult)
            _scale_targets(_range_mask, _range_mult)
            if _log.isEnabledFor(logging.DEBUG):
                _log.debug(
                    "[exitplanner] regime target scaling | aligned=%d x%.2f range=%d x%.2f",
                    int(_trend_mask.sum()), _trend_mult,
                    int(_range_mask.sum()), _range_mult,
                )

        # Apply target-to-stop-loss ratio validation
        if val_rules:
            min_ratio = val_rules.get("min_target_to_sl_ratio", 1.0)
            max_ratio = val_rules.get("max_target_to_sl_ratio", 10.0)
            _log.debug("[exitplanner] validation | min_ratio=%.2f max_ratio=%.2f",
                       min_ratio, max_ratio)

            long_mask = df["signal"] == 1
            short_mask = df["signal"] == -1

            if long_mask.any():
                entry_price = df.loc[long_mask, "entry_price"]
                sl = df.loc[long_mask, "stop_loss"]
                tgt = df.loc[long_mask, "target"]

                sl_distance = (entry_price - sl).clip(lower=0.001)  # Avoid division by zero
                tgt_distance = (tgt - entry_price).clip(lower=0)
                ratio = tgt_distance / sl_distance

                # Adjust target to meet min ratio
                min_adjusted = sl_distance * min_ratio
                df.loc[long_mask, "target"] = np.maximum(tgt, entry_price + min_adjusted)

                # Cap target to meet max ratio
                max_adjusted = sl_distance * max_ratio
                df.loc[long_mask, "target"] = np.minimum(df.loc[long_mask, "target"], entry_price + max_adjusted)

            if short_mask.any():
                entry_price = df.loc[short_mask, "entry_price"]
                sl = df.loc[short_mask, "stop_loss"]
                tgt = df.loc[short_mask, "target"]

                sl_distance = (sl - entry_price).clip(lower=0.001)
                tgt_distance = (entry_price - tgt).clip(lower=0)
                ratio = tgt_distance / sl_distance

                min_adjusted = sl_distance * min_ratio
                df.loc[short_mask, "target"] = np.minimum(tgt, entry_price - min_adjusted)

                max_adjusted = sl_distance * max_ratio
                df.loc[short_mask, "target"] = np.maximum(df.loc[short_mask, "target"], entry_price - max_adjusted)

        # Calculate multiple take-profit levels for signals CSV (informational)
        multi_tp = getattr(config, "multiple_take_profit", {})
        if multi_tp and multi_tp.get("enabled", False):
            levels = multi_tp.get("levels", [])
            if levels:
                _log.debug("[exitplanner] multi-TP levels=%d multipliers=%s",
                           len(levels),
                           [lvl.get("multiplier") for lvl in levels])
                long_mask = df["signal"] == 1
                short_mask = df["signal"] == -1

                for i, level in enumerate(levels):
                    level_mult = float(level.get("multiplier", i + 1.0))
                    level_col = f"target_level_{i+1}"

                    if long_mask.any():
                        entry_price = df.loc[long_mask, "entry_price"]
                        base_tgt = df.loc[long_mask, "target"]
                        tgt_distance = (base_tgt - entry_price).clip(lower=0)
                        level_distance = tgt_distance * level_mult
                        df.loc[long_mask, level_col] = entry_price + level_distance

                    if short_mask.any():
                        entry_price = df.loc[short_mask, "entry_price"]
                        base_tgt = df.loc[short_mask, "target"]
                        tgt_distance = (entry_price - base_tgt).clip(lower=0)
                        level_distance = tgt_distance * level_mult
                        df.loc[short_mask, level_col] = entry_price - level_distance
        else:
            # Single target - copy to level 1
            df.loc[df["signal"] == 1, "target_level_1"] = df.loc[df["signal"] == 1, "target"]
            df.loc[df["signal"] == -1, "target_level_1"] = df.loc[df["signal"] == -1, "target"]

        _log.debug("[exitplanner] SL/TP planned | signals=%d",
                   int((df["signal"] != 0).sum()))
        return ctx
