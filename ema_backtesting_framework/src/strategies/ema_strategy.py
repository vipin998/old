import numpy as np
import pandas as pd

from src.services.pandas_guard import sanitize_series, mark_readonly


class EMAStrategy:
    @staticmethod
    def _compute_warmup_bars(config, fast_period, slow_period, atr_period):
        if not bool(getattr(config, "warmup_enforcement_enabled", True)):
            return 0

        ema_warmup = max(fast_period, slow_period) * float(getattr(config, "warmup_ema_mult", 2.0))
        atr_warmup = atr_period * float(getattr(config, "warmup_atr_mult", 1.5))

        max_period = max(fast_period, slow_period, atr_period)
        global_warmup = max_period * float(getattr(config, "warmup_multiplier", 2.0))

        min_bars = int(getattr(config, "min_warmup_bars", 10))

        warmup = int(max(ema_warmup, atr_warmup, global_warmup, min_bars))
        return warmup

    @staticmethod
    def _resolve_atr_period(config) -> int:
        override = getattr(config, "atr_period_override", None)
        if override is not None:
            return max(1, int(override))

        use_tw = bool(getattr(config, "atr_use_time_window", True))
        if not use_tw:
            return max(1, int(getattr(config, "atr_period", 14) or 14))

        tw_minutes = int(getattr(config, "atr_time_window_minutes", 60) or 60)
        tf_value = getattr(config, "timeframe", None)
        if tf_value is None:
            return max(1, int(getattr(config, "atr_period", 14) or 14))

        tf_str = tf_value.value if hasattr(tf_value, "value") else str(tf_value)
        _TF_TO_MINUTES = {
            "1min": 1, "2min": 2, "3min": 3, "5min": 5,
            "10min": 10, "15min": 15, "30min": 30,
            "1h": 60, "4h": 240, "1d": 1440,
        }
        tf_min = _TF_TO_MINUTES.get(tf_str)
        if tf_min is None:
            return max(1, int(getattr(config, "atr_period", 14) or 14))

        return max(1, int(round(tw_minutes / tf_min)))

    @staticmethod
    def min_bars_required(config) -> int:
        """Minimum bar count this strategy needs to generate signals.

        This is the exact NAN-GUARD threshold used by ``generate_signals``.
        The optimizer's TF-suitability preflight uses it (when the strategy
        exposes it) to skip timeframes the available range can only
        half-warm, instead of letting them crash mid-run. Keep in sync with
        the guard in ``generate_signals``.
        """
        fast = int(getattr(config, "ema_fast_period", 9) or 9)
        slow = int(getattr(config, "ema_slow_period", 15) or 15)
        atr_period = EMAStrategy._resolve_atr_period(config)
        warmup_mult = int(getattr(config, "nan_guard_min_warmup_mult", 2) or 2)
        return max(fast, slow, atr_period) * warmup_mult

    @staticmethod
    def _apply_partial_session_handling(df, config):
        """Detect partial trading sessions and apply the configured handling.

        Returns df with an ``is_partial_session`` column and the original
        composition summary stored in ``df.attrs["_partial_session_summary"]``.
        ``trim`` drops partial days; ``include``/``warn_only`` keep them (signal
        suppression is applied later by the caller for ``include``).
        """
        from src.services.ist_timezone import mark_partial_sessions

        handling = str(getattr(config, "partial_session_handling", "trim") or "trim")
        live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))

        if live_mode:
            # Live / today-only data is inherently partial (today is still
            # forming). Never trim or suppress in live mode.
            df = df.copy()
            df["is_partial_session"] = False
            df.attrs["_partial_session_summary"] = {
                "handling": "warn_only",
                "total_days": 0,
                "full_days": 0,
                "partial_days": 0,
                "partial_first_day": False,
                "partial_last_day": False,
                "partial_pct": 0.0,
                "total_bars": len(df),
                "trimmed_bars": 0,
                "first_date": None,
                "last_date": None,
            }
            return df

        df = mark_partial_sessions(df, config)
        orig_summary = dict(df.attrs.get("_partial_session_summary", {}))
        orig_summary["handling"] = handling

        if handling == "trim":
            partial_mask = df["is_partial_session"].astype(bool)
            trimmed = int(partial_mask.sum())
            if trimmed > 0:
                remaining = df[~partial_mask]
                if remaining.empty:
                    # No full day available to trim to (e.g. single-day range).
                    # Fall back to warn_only instead of returning empty data.
                    orig_summary["handling"] = "warn_only"
                else:
                    df = remaining.reset_index(drop=True)
                    df = mark_partial_sessions(df, config)
                    orig_summary["trimmed_bars"] = trimmed
                    orig_summary["total_bars"] = len(df)

        df.attrs["_partial_session_summary"] = orig_summary
        return df

    def generate_signals(self, data, config):
        if data.empty:
            raise ValueError("Market data is empty")

        mark_readonly(data, config)
        df = data.copy().sort_values("datetime").reset_index(drop=True)
        df = self._apply_partial_session_handling(df, config)
        if df.empty:
            raise ValueError("Market data is empty after partial-session trim")

        partial_summary = df.attrs.get("_partial_session_summary", {})
        handling = str(partial_summary.get("handling") or
                       getattr(config, "partial_session_handling", "trim") or "trim")

        fast = int(config.ema_fast_period or 9)
        slow = int(config.ema_slow_period or 15)
        atr_period = self._resolve_atr_period(config)

        max_period = max(fast, slow, atr_period)
        warmup_mult = int(getattr(config, "nan_guard_min_warmup_mult", 2) or 2)
        min_required = EMAStrategy.min_bars_required(config)
        if len(df) < min_required:
            raise ValueError(
                f"[NAN-GUARD] Insufficient data: {len(df)} bars < "
                f"{min_required} required (max indicator period {max_period} × "
                f"{warmup_mult} warmup multiplier). Increase date range or "
                f"reduce indicator periods.")

        min_slope = float(config.min_slope_degrees or 30)
        # Per-timeframe slope multiplier: sub-5min TFs need steeper slopes to filter noise
        _tf_val = getattr(config, "timeframe", None)
        if _tf_val and not bool(getattr(config, "legacy_entry_mode", False)):
            _tf_str = _tf_val.value if hasattr(_tf_val, "value") else str(_tf_val)
            _slope_mult = {"1min": 1.3, "2min": 1.2, "3min": 1.15, "5min": 1.1}.get(_tf_str, 1.0)
            min_slope *= _slope_mult
        rr = float(config.risk_reward_ratio or 2)
        mult = float(config.big_body_multiplier or 1.5)

        use_dag = bool(getattr(config, "indicator_dag_mode", False))

        if use_dag:
            from .indicator_dag import (
                compute_indicators_dag,
                INDICATORS,
                validate_dependencies,
            )

            if bool(getattr(config, "indicator_dependency_validation", True)):
                validate_dependencies(df, INDICATORS)

            df = compute_indicators_dag(df, config)

            sanitize_series(df, list(INDICATORS.keys()), config)
        else:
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

            _adjust = bool(getattr(config, "ema_adjust_true", False))
            df["ema_fast"] = _close_filled.ewm(span=fast, adjust=_adjust).mean()
            df["ema_slow"] = _close_filled.ewm(span=slow, adjust=_adjust).mean()
            df["ema_fast_slope_deg"] = np.degrees(np.arctan(df["ema_fast"].diff()))
            df["ema_slow_slope_deg"] = np.degrees(np.arctan(df["ema_slow"].diff()))

            sanitize_series(df, ["ema_fast", "ema_slow", "ema_fast_slope_deg",
                                 "ema_slow_slope_deg"], config)

            tr1 = (df["high"] - df["low"]).abs()
            tr2 = (df["high"] - df["close"].shift(1)).abs()
            tr3 = (df["low"] - df["close"].shift(1)).abs()
            tr = np.maximum(tr1, np.maximum(tr2, tr3))
            df["atr"] = tr.ewm(alpha=1/atr_period, adjust=False).mean()

            sanitize_series(df, ["atr"], config)

        warmup_bars = self._compute_warmup_bars(config, fast, slow, atr_period)
        df["is_warmup"] = pd.Series(False, index=df.index)
        if warmup_bars > 0:
            df.loc[df.index < warmup_bars, "is_warmup"] = True

        # Warm-up extension for a partial first day: when the range starts
        # mid-session, EMA/ATR are seeded on partial-day data. Extend the warm-up
        # window through the end of the first day so no signal fires until a
        # full day's worth of session data is available. Only in "include" mode;
        # "warn_only" keeps the range untouched.
        if (handling == "include"
                and partial_summary.get("partial_first_day")
                and warmup_bars > 0
                and "datetime" in df.columns):
            first_date = partial_summary.get("first_date")
            try:
                _dates = pd.to_datetime(df["datetime"]).dt.date
                _first_day_last = int(df.index[_dates == first_date].max())
            except Exception:
                _first_day_last = -1
            if _first_day_last >= 0:
                extended = max(warmup_bars, _first_day_last + 1)
                df.loc[df.index < extended, "is_warmup"] = True
                if extended > warmup_bars:
                    warmup_bars = extended
                    print(f"  [PARTIAL-SESSION] Warm-up extended to {warmup_bars} bars "
                          f"(partial first day {first_date})")

        # Post-EMA NaN check: verify no NaN beyond the warm-up window
        if bool(getattr(config, "ema_nan_check_post", True)):
            _post_warmup = df["is_warmup"] == False
            for _col in ["ema_fast", "ema_slow", "ema_fast_slope_deg", "ema_slow_slope_deg"]:
                if _col not in df.columns:
                    continue
                _nan_beyond = int((_post_warmup & df[_col].isna()).sum())
                if _nan_beyond > 0:
                    raise ValueError(
                        f"[EMA-CHECK] '{_col}' has {_nan_beyond} NaN values beyond the warm-up "
                        f"window ({warmup_bars} bars). This indicates a seed-NaN propagation "
                        f"failure — the first EMA value was NaN and corrupted the entire series. "
                        f"Ensure ema_seed_first_valid=True and check source data quality."
                    )

        # ATR floor filter: clear patterns when ATR is too low (low-vol noise)
        _min_atr = float(getattr(config, "min_atr_filter", 0.0) or 0.0)
        if _min_atr > 0:
            _atr_ok = df["atr"] >= _min_atr
        else:
            _atr_ok = pd.Series(True, index=df.index)

        body = (df["close"] - df["open"]).abs()
        upper = df["high"] - df[["open", "close"]].max(axis=1)
        lower = df[["open", "close"]].min(axis=1) - df["low"]
        avg = body.rolling(10, min_periods=1).mean()

        bull = df["close"] > df["open"]
        bear = df["close"] < df["open"]
        pbull = bull.shift(1).fillna(False)
        pbear = bear.shift(1).fillna(False)

        bull_pin = bull & (lower >= body * 2) & (upper <= body * 0.75)
        bear_pin = bear & (upper >= body * 2) & (lower <= body * 0.75)
        bull_eng = bull & pbear & (df["open"] <= df["close"].shift(1)) & (df["close"] >= df["open"].shift(1))
        bear_eng = bear & pbull & (df["open"] >= df["close"].shift(1)) & (df["close"] <= df["open"].shift(1))
        bull_big = bull & (body >= avg * mult)
        bear_big = bear & (body >= avg * mult)

        df["bullish_pattern"] = np.select([bull_pin, bull_eng, bull_big], ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"], default="")
        df["bearish_pattern"] = np.select([bear_pin, bear_eng, bear_big], ["Bearish Pin Bar", "Bearish Engulfing", "Bearish Big Body"], default="")

        # Pattern position filter: clear patterns when price is too extended from EMA.
        # Patterns at extreme distances from EMAs are often exhaustion/false signals.
        _pat_pos_atr = float(getattr(config, "pattern_position_atr_mult", 2.0) or 2.0)
        if _pat_pos_atr > 0:
            _max_dist = df["atr"] * _pat_pos_atr
            _bull_extended = (df["close"] - df["ema_fast"]) > _max_dist
            df.loc[_bull_extended, "bullish_pattern"] = ""
            _bear_extended = (df["ema_fast"] - df["close"]) > _max_dist
            df.loc[_bear_extended, "bearish_pattern"] = ""

        # Apply ATR floor filter: clear patterns where ATR is below threshold
        if _min_atr > 0:
            df.loc[~_atr_ok, "bullish_pattern"] = ""
            df.loc[~_atr_ok, "bearish_pattern"] = ""

        up = (df["ema_fast_slope_deg"] >= min_slope) & (df["ema_slow_slope_deg"] >= min_slope)
        down = (df["ema_fast_slope_deg"] <= -min_slope) & (df["ema_slow_slope_deg"] <= -min_slope)

        if config.require_ema_alignment:
            up = up & (df["ema_fast"] > df["ema_slow"])
            down = down & (df["ema_fast"] < df["ema_slow"])

        if config.avoid_sideways_market:
            gap = (df["ema_fast"] - df["ema_slow"]).abs()
            min_gap = df["close"].rolling(10, min_periods=1).std().fillna(0) * 0.05
            up = up & (gap > min_gap)
            down = down & (gap > min_gap)

        # Trend strength filter: only enter when slope significantly exceeds minimum
        trend_strength = float(getattr(config, "trend_strength_mult", 1.2) or 1.0)
        if trend_strength > 1.0:
            up = up & (df["ema_fast_slope_deg"] >= min_slope * trend_strength)
            down = down & (df["ema_fast_slope_deg"] <= -min_slope * trend_strength)

        # Absolute minimum slope filter: hard floor regardless of trend_strength_mult
        _abs_min_slope = float(getattr(config, "absolute_min_slope", 0.0) or 0.0)
        if _abs_min_slope > 0:
            up = up & (df["ema_fast_slope_deg"] >= _abs_min_slope)
            down = down & (df["ema_fast_slope_deg"] <= -_abs_min_slope)

        # Slope acceleration filter: only enter when fast EMA slope is accelerating.
        # Current bar slope must be >= average of previous N bars.
        # Avoids entries on fading trends where momentum is declining.
        _slope_accel_bars = int(getattr(config, "slope_acceleration_lookback", 3) or 3)
        if _slope_accel_bars > 0:
            _avg_prev = df["ema_fast_slope_deg"].rolling(
                _slope_accel_bars, min_periods=_slope_accel_bars
            ).mean().shift(1)
            _accel_long = df["ema_fast_slope_deg"] >= _avg_prev
            _accel_short = df["ema_fast_slope_deg"] <= _avg_prev
            up = up & _accel_long
            down = down & _accel_short

        # === MARKET DIRECTION FILTERS ===

        # A1: HTF trend alignment at entry
        # Only enter when the higher timeframe trend matches the trade direction.
        if bool(getattr(config, "require_htf_alignment", False)) and "htf_trend" in df.columns:
            up = up & (df["htf_trend"] == 1)
            down = down & (df["htf_trend"] == -1)
        if bool(getattr(config, "require_htf2_alignment", False)) and "htf2_trend" in df.columns:
            up = up & (df["htf2_trend"] == 1)
            down = down & (df["htf2_trend"] == -1)

        # A2: Price position relative to EMAs
        # For longs: price must be above both EMAs. For shorts: below both.
        if bool(getattr(config, "require_price_above_emas", False)):
            up = up & (df["close"] > df["ema_fast"]) & (df["close"] > df["ema_slow"])
        if bool(getattr(config, "require_price_below_emas", False)):
            down = down & (df["close"] < df["ema_fast"]) & (df["close"] < df["ema_slow"])

        # A3: Trend establishment - require consistent slope for N bars
        # Avoids entering at the very start of a tentative trend change.
        _min_trend_bars = int(getattr(config, "min_trend_bars", 0) or 0)
        if _min_trend_bars > 0:
            _up_slope = df["ema_fast_slope_deg"] > 0
            _down_slope = df["ema_fast_slope_deg"] < 0
            _trend_ok_long = _up_slope.rolling(
                _min_trend_bars, min_periods=_min_trend_bars
            ).sum() >= _min_trend_bars
            _trend_ok_short = _down_slope.rolling(
                _min_trend_bars, min_periods=_min_trend_bars
            ).sum() >= _min_trend_bars
            up = up & _trend_ok_long
            down = down & _trend_ok_short

        long_entry = up & (df["bullish_pattern"] != "") & bool(getattr(config, "allow_long", True))
        short_entry = down & (df["bearish_pattern"] != "") & bool(config.allow_short)

        # === ADDITIONAL ENTRY METHODS ===
        _entry_xlong = pd.Series(False, index=df.index)
        _entry_xshort = pd.Series(False, index=df.index)
        _entry_plong = pd.Series(False, index=df.index)
        _entry_pshort = pd.Series(False, index=df.index)
        _entry_blong = pd.Series(False, index=df.index)
        _entry_bshort = pd.Series(False, index=df.index)
        _entry_slong = pd.Series(False, index=df.index)
        _entry_sshort = pd.Series(False, index=df.index)

        # 1. EMA Crossover Entry — fast EMA crosses above/below slow EMA
        if bool(getattr(config, "allow_crossover_entry", False)):
            _xs_min = float(getattr(config, "crossover_min_slope", 0.0) or 0.0)
            _fast_above = (df["ema_fast"] > df["ema_slow"]).astype(bool)
            _fast_below = (df["ema_fast"] < df["ema_slow"]).astype(bool)
            _prev_above = _fast_above.shift(1, fill_value=False).astype(bool)
            _prev_below = _fast_below.shift(1, fill_value=False).astype(bool)
            _cross_up = _fast_above & (~_prev_above)
            _cross_dn = _fast_below & (~_prev_below)
            _entry_xlong = _cross_up
            _entry_xshort = _cross_dn
            if _xs_min > 0:
                _entry_xlong = _entry_xlong & (df["ema_fast_slope_deg"] >= _xs_min)
                _entry_xshort = _entry_xshort & (df["ema_fast_slope_deg"] <= -_xs_min)
            long_entry = long_entry | _entry_xlong
            short_entry = short_entry | _entry_xshort

        # 2. Pullback Entry — price pulls back to EMA in established trend
        if bool(getattr(config, "allow_pullback_entry", False)):
            _pb_dist = float(getattr(config, "pullback_max_distance_atr", 0.5) or 0.5)
            _was_above = (df["close"] > df["ema_fast"]).shift(1).fillna(False)
            _dipped = (df["low"] <= df["ema_fast"] + df["atr"] * _pb_dist) & _was_above
            _bounced = df["close"] > df["ema_fast"]
            _entry_plong = up & _dipped & _bounced
            _was_below = (df["close"] < df["ema_fast"]).shift(1).fillna(False)
            _rallied = (df["high"] >= df["ema_fast"] - df["atr"] * _pb_dist) & _was_below
            _dropped = df["close"] < df["ema_fast"]
            _entry_pshort = down & _rallied & _dropped
            # Pullbacks only work inside an ESTABLISHED trend: require the fast
            # EMA slope to have pointed in the trade direction for the last N
            # bars. Without this, pullback entries fire at the very start of a
            # tentative move (or inside a range) and get stopped out by noise.
            if bool(getattr(config, "pullback_require_established_trend", False)):
                _pb_n = max(1, int(getattr(config, "pullback_min_trend_bars", 3) or 3))
                _est_up = (
                    (df["ema_fast_slope_deg"] > 0)
                    .rolling(_pb_n, min_periods=_pb_n).sum() >= _pb_n
                )
                _est_dn = (
                    (df["ema_fast_slope_deg"] < 0)
                    .rolling(_pb_n, min_periods=_pb_n).sum() >= _pb_n
                )
                _entry_plong = _entry_plong & _est_up
                _entry_pshort = _entry_pshort & _est_dn
            long_entry = long_entry | _entry_plong
            short_entry = short_entry | _entry_pshort

        # 3. Breakout Entry — price breaks recent swing high/low in trend direction
        if bool(getattr(config, "allow_breakout_entry", False)):
            if bool(getattr(config, "breakout_use_fractal_levels", False)):
                # Structural breakout: break the most recent CONFIRMED fractal
                # swing high/low (Williams fractal, k bars each side). A
                # fractal at bar j is only known k bars later, so at bar i the
                # level is the last fractal confirmed at j <= i - k. No future
                # data is used and the lag matches what live trading sees.
                # Strict pivots (no ties): high[i] must exceed the k bars on
                # each side, otherwise a flat range marks every bar a pivot.
                _k = max(1, int(getattr(config, "breakout_fractal_lookback", 2) or 2))
                _prev_hi = df["high"].rolling(_k, min_periods=_k).max().shift(1)
                # max of high[i+1 .. i+k], computed without a negative shift:
                # reverse, rolling-max, shift forward, reverse back.
                _next_hi = (
                    df["high"].iloc[::-1]
                    .rolling(_k, min_periods=_k).max()
                    .shift(1).iloc[::-1]
                )
                _sw_high = (df["high"] > _prev_hi) & (df["high"] > _next_hi)
                _prev_lo = df["low"].rolling(_k, min_periods=_k).min().shift(1)
                _next_lo = (
                    df["low"].iloc[::-1]
                    .rolling(_k, min_periods=_k).min()
                    .shift(1).iloc[::-1]
                )
                _sw_low = (df["low"] < _prev_lo) & (df["low"] < _next_lo)
                _r_high = df["high"].where(_sw_high.shift(_k).fillna(False)).ffill()
                _r_low = df["low"].where(_sw_low.shift(_k).fillna(False)).ffill()
            else:
                _bb_lk = int(getattr(config, "breakout_lookback_bars", 5) or 5)
                _r_high = df["high"].rolling(_bb_lk, min_periods=_bb_lk).max().shift(1)
                _r_low = df["low"].rolling(_bb_lk, min_periods=_bb_lk).min().shift(1)
            _entry_blong = up & (df["high"] > _r_high) & (df["close"] > df["open"])
            _entry_bshort = down & (df["low"] < _r_low) & (df["close"] < df["open"])
            long_entry = long_entry | _entry_blong
            short_entry = short_entry | _entry_bshort

        # 4. Pattern-Free Entry — strong trend without requiring a candle pattern
        if bool(getattr(config, "allow_pattern_free_entry", False)):
            _sf_mul = float(getattr(config, "pattern_free_strength_mult", 1.5) or 1.5)
            _strong = df["ema_fast_slope_deg"].abs() >= min_slope * _sf_mul

            # Timeframe gate: pattern-free entries are a micro-trend tool.
            # Slower timeframes produced negative expectancy in replay.
            _pf_tfs = getattr(config, "pattern_free_allowed_timeframes", None)
            _pf_tfs = [str(t).strip().lower() for t in (_pf_tfs or []) if str(t).strip()]
            _tf_value = getattr(config, "timeframe", None)
            _tf_name = (
                _tf_value.value if hasattr(_tf_value, "value") else str(_tf_value or "")
            ).strip().lower()
            if not _pf_tfs or "all" in _pf_tfs or not _tf_name:
                _tf_ok = pd.Series(True, index=df.index)
            else:
                _tf_ok = pd.Series(_tf_name in _pf_tfs, index=df.index)

            # Distance gate: do not chase price that is already stretched from
            # the fast EMA. This is the single strongest loss filter in replay.
            # Legacy mode skips it: the original live generator fired pattern-
            # free entries at extensions up to ~3 ATR (evidence: 2026-11-11
            # 12:11-12:13 Strong Trend shorts at 2.2-3.3 ATR).
            _pf_max_ext = float(getattr(config, "pattern_free_max_extension_atr", 1.5) or 0.0)
            if _pf_max_ext > 0 and not bool(getattr(config, "legacy_entry_mode", False)):
                _atr_safe = df["atr"].replace(0, np.nan)
                _ext_long = (df["close"] - df["ema_fast"]) / _atr_safe
                _ext_short = (df["ema_fast"] - df["close"]) / _atr_safe
                _ext_ok_long = (_ext_long <= _pf_max_ext).fillna(False)
                _ext_ok_short = (_ext_short <= _pf_max_ext).fillna(False)
            else:
                _ext_ok_long = pd.Series(True, index=df.index)
                _ext_ok_short = pd.Series(True, index=df.index)

            # Momentum-lead gate: fast EMA slope must lead the slow EMA slope
            # in the trade direction. A fading trend appears first as the fast
            # slope dropping below the slow slope while both remain positive;
            # entering there repeatedly produced Strong Trend stop-outs in
            # replay (2026-11-30 13:32/13:46). Legacy mode skips it.
            _pf_mom = bool(getattr(config, "pattern_free_momentum_lead", True))
            if _pf_mom and not bool(getattr(config, "legacy_entry_mode", False)):
                _lead_long = df["ema_fast_slope_deg"] >= df["ema_slow_slope_deg"]
                _lead_short = df["ema_fast_slope_deg"] <= df["ema_slow_slope_deg"]
            else:
                _lead_long = pd.Series(True, index=df.index)
                _lead_short = pd.Series(True, index=df.index)

            _entry_slong = (
                up & _strong & _tf_ok & _ext_ok_long & _lead_long
                & bool(getattr(config, "allow_long", True))
            )
            _entry_sshort = (
                down & _strong & _tf_ok & _ext_ok_short & _lead_short
                & bool(config.allow_short)
            )
            long_entry = long_entry | _entry_slong
            short_entry = short_entry | _entry_sshort

        # === REGIME DETECTION / TREND ENGINE (preset 32 "Trend Ignition") ===
        _regime_on = bool(getattr(config, "regime_detection_enabled", False))
        # Trend-entry masks are defined even when the regime engine is off so
        # the labelling and SL/TP sections below can reference them always.
        _trend_long = pd.Series(False, index=df.index)
        _trend_short = pd.Series(False, index=df.index)
        _trend_kind = pd.Series("", index=df.index, dtype=object)

        if _regime_on:
            from .regime_detector import compute_regime_features

            df = compute_regime_features(df, config).reset_index(drop=True)
            # Re-align the local entry masks with the (possibly re-indexed) df.
            for _mask_name in ("long_entry", "short_entry",
                               "_entry_xlong", "_entry_xshort",
                               "_entry_plong", "_entry_pshort",
                               "_entry_blong", "_entry_bshort",
                               "_entry_slong", "_entry_sshort"):
                _m = locals()[_mask_name]
                _m.index = df.index

            _regime_valid = df["regime_valid"].fillna(False).astype(bool)
            _regime_dir = pd.to_numeric(
                df["regime_dir"], errors="coerce").fillna(0).astype(int)
            _regime_name = df["regime"].fillna("").astype(str)

            # ---- Router: block counter-regime scalp entries ----
            if bool(getattr(config, "regime_router_enabled", True)):
                long_entry = long_entry & ~(_regime_valid & (_regime_dir == -1))
                short_entry = short_entry & ~(_regime_valid & (_regime_dir == 1))

            # ---- Valid-entry gate: no entries until the regime has warmed up ----
            if bool(getattr(config, "regime_require_valid_entry", False)):
                long_entry = long_entry & _regime_valid
                short_entry = short_entry & _regime_valid

            # ---- Chop veto: entry-timeframe ADX/gap chop check ----
            if bool(getattr(config, "chop_veto_enabled", True)):
                if bool(getattr(config, "regime_use_execution_chop", True)):
                    _chop_adx = pd.to_numeric(df["exec_adx"], errors="coerce")
                    _chop_gap = pd.to_numeric(
                        df["exec_gap_atr"], errors="coerce").abs()
                    _chop_adx_max = float(
                        getattr(config, "regime_exec_adx_chop_max", 20.0) or 20.0)
                    _chop_gap_max = float(
                        getattr(config, "regime_exec_gap_atr_chop", 0.30) or 0.30)
                else:
                    _chop_adx = pd.to_numeric(df["regime_adx"], errors="coerce")
                    _chop_gap = pd.to_numeric(
                        df["regime_gap_atr"], errors="coerce").abs()
                    _chop_adx_max = float(
                        getattr(config, "regime_adx_chop_max", 18.0) or 18.0)
                    _chop_gap_max = float(
                        getattr(config, "regime_gap_atr_chop", 0.15) or 0.15)
                _chop = (
                    _regime_valid
                    & (_chop_adx < _chop_adx_max)
                    & (_chop_gap < _chop_gap_max)
                ).fillna(False)
                long_entry = long_entry & ~_chop
                short_entry = short_entry & ~_chop

            # ---- Scalp-only-in-range: trend regimes only trade the trend engine ----
            if bool(getattr(config, "regime_scalp_only_in_range", False)):
                _scalp_ok = (~_regime_valid) | (_regime_name == "RANGE")
                long_entry = long_entry & _scalp_ok
                short_entry = short_entry & _scalp_ok

            # ---- Lunch block: no RANGE scalps during the midday chop window ----
            if bool(getattr(config, "regime_lunch_block_enabled", True)):
                _lb_start = pd.Timestamp(
                    str(getattr(config, "chop_block_start", "11:45") or "11:45")
                ).time()
                _lb_end = pd.Timestamp(
                    str(getattr(config, "chop_block_end", "13:15") or "13:15")
                ).time()
                _t = pd.to_datetime(df["datetime"]).dt.time
                _lunch_block = (
                    (_t >= _lb_start) & (_t < _lb_end)
                    & _regime_valid & (_regime_name == "RANGE")
                )
                long_entry = long_entry & ~_lunch_block
                short_entry = short_entry & ~_lunch_block

            # === TREND ENGINE ENTRIES (exempt from the vetoes above) ===
            if bool(getattr(config, "trend_engine_enabled", True)):
                _atr_safe = df["atr"].replace(0, np.nan)
                _allow_l = bool(getattr(config, "allow_long", True))
                _allow_s = bool(config.allow_short)
                _up_regime = _regime_valid & (_regime_dir == 1)
                _dn_regime = _regime_valid & (_regime_dir == -1)
                _prev_close = df["close"].shift(1)
                _prev_dir = _regime_dir.shift(1).fillna(0).astype(int)

                _t_long = pd.Series(False, index=df.index)
                _t_short = pd.Series(False, index=df.index)
                _kind = pd.Series("", index=df.index, dtype=object)

                # 1. Trend ignition: first close through the opening range.
                if bool(getattr(config, "trend_ignition_entry", True)):
                    _ign_l = (_up_regime
                              & (_prev_close <= df["orb_high"])
                              & (df["close"] > df["orb_high"]))
                    _ign_s = (_dn_regime
                              & (_prev_close >= df["orb_low"])
                              & (df["close"] < df["orb_low"]))
                    _t_long = _t_long | _ign_l
                    _t_short = _t_short | _ign_s
                    _kind = _kind.where(~_ign_l, "Trend Ignition")
                    _kind = _kind.where(~_ign_s, "Trend Ignition")

                # 2. Anchored-mean (session VWAP proxy) break.
                if bool(getattr(config, "trend_vwap_break_entry", True)):
                    _vw_l = (_up_regime
                             & (_prev_close <= df["session_mean"])
                             & (df["close"] > df["session_mean"]))
                    _vw_s = (_dn_regime
                             & (_prev_close >= df["session_mean"])
                             & (df["close"] < df["session_mean"]))
                    _t_long = _t_long | _vw_l
                    _t_short = _t_short | _vw_s
                    _kind = _kind.where(~_vw_l, "Trend VWAP Break")
                    _kind = _kind.where(~_vw_s, "Trend VWAP Break")

                # 3. Pullback to the regime slow EMA + continuation close.
                if bool(getattr(config, "trend_pullback_entry", True)):
                    _pb_atr = float(
                        getattr(config, "trend_pullback_atr", 0.25) or 0.25)
                    _pb_l = (
                        _up_regime
                        & (_prev_close < df["regime_ema_slow"])
                        & (df["low"] <= df["regime_ema_slow"] + _atr_safe * _pb_atr)
                        & (df["close"] > df["regime_ema_slow"])
                    )
                    _pb_s = (
                        _dn_regime
                        & (_prev_close > df["regime_ema_slow"])
                        & (df["high"] >= df["regime_ema_slow"] - _atr_safe * _pb_atr)
                        & (df["close"] < df["regime_ema_slow"])
                    )
                    _t_long = _t_long | _pb_l
                    _t_short = _t_short | _pb_s
                    _kind = _kind.where(~_pb_l, "Trend Pullback")
                    _kind = _kind.where(~_pb_s, "Trend Pullback")

                # 4. Resumption: reclaim of the regime fast EMA after a bounce.
                if bool(getattr(config, "trend_resumption_entry", True)):
                    _res_l = (_up_regime
                              & (_prev_close < df["regime_ema_fast"])
                              & (df["close"] > df["regime_ema_fast"]))
                    _res_s = (_dn_regime
                              & (_prev_close > df["regime_ema_fast"])
                              & (df["close"] < df["regime_ema_fast"]))
                    _t_long = _t_long | _res_l
                    _t_short = _t_short | _res_s
                    _kind = _kind.where(~_res_l, "Trend Resumption")
                    _kind = _kind.where(~_res_s, "Trend Resumption")

                # 5. Regime flip: first bar of the new regime with price on the
                #    correct side of the session mean. This catches the move at
                #    the flip instead of waiting for the slow MTF anchors.
                if bool(getattr(config, "trend_regime_flip_entry", True)):
                    _flip_l = (_up_regime & (_prev_dir != 1)
                               & (df["close"] > df["session_mean"]))
                    _flip_s = (_dn_regime & (_prev_dir != -1)
                               & (df["close"] < df["session_mean"]))
                    _t_long = _t_long | _flip_l
                    _t_short = _t_short | _flip_s
                    _kind = _kind.where(~_flip_l, "Regime Flip")
                    _kind = _kind.where(~_flip_s, "Regime Flip")

                _trend_long = (_t_long & _allow_l).fillna(False)
                _trend_short = (_t_short & _allow_s).fillna(False)
                _trend_kind = _kind

        # Volume confirmation: require entry bar volume > SMA × multiplier
        vol_filter = getattr(config, "volume_filter", {})
        if vol_filter and vol_filter.get("enabled", False) and "volume" in df.columns:
            vol_period = int(vol_filter.get("volume_sma_period", 20) or 20)
            vol_mult = float(vol_filter.get("volume_multiplier", 1.2) or 1.2)
            if vol_mult > 0:
                vol_sma = df["volume"].rolling(vol_period, min_periods=1).mean()

                # Weight the threshold by volume quality so estimated
                # (zero/NaN-filled) bars have a reduced effective threshold.
                _quality = pd.Series(1.0, index=df.index)
                if bool(getattr(config, "volume_quality_weight_enabled", True)) and "volume_quality" in df.columns:
                    _quality = df["volume_quality"].fillna(1.0)

                vol_ok = df["volume"] >= vol_sma * vol_mult * _quality

                # Below the min-volume floor, treat the filter as passed — don't
                # let unreliable (near-zero) volume data gate an entry decision.
                min_vol = float(getattr(config, "min_volume_for_filter", 100) or 100)
                if min_vol > 0:
                    vol_ok = vol_ok | (df["volume"] < min_vol)

                long_entry = long_entry & vol_ok
                short_entry = short_entry & vol_ok

        # B4: Minimum bar range filter - skip entry when range is too small
        # Low-volatility bars have a higher chance of getting stopped out by noise.
        _min_range_atr = float(getattr(config, "min_range_atr_mult", 0.0) or 0.0)
        if _min_range_atr > 0:
            _bar_range = df["high"] - df["low"]
            _min_range = df["atr"] * _min_range_atr
            _range_ok = _bar_range >= _min_range
            long_entry = long_entry & _range_ok
            short_entry = short_entry & _range_ok

        # Final direction gate: no entry path (base, crossover, pullback,
        # breakout, pattern-free, trend engine) may bypass the configured side.
        long_entry = long_entry & bool(getattr(config, "allow_long", True))
        short_entry = short_entry & bool(getattr(config, "allow_short", True))

        # Trend-engine entries join the entry masks AFTER the direction gate.
        # They were already gated inside the regime section; this OR keeps the
        # single long_entry/short_entry pipeline for the rest of the method.
        long_entry = long_entry | _trend_long
        short_entry = short_entry | _trend_short

        df["signal"] = 0
        df["entry_price"] = np.nan
        df["entry_trigger"] = np.nan
        df["stop_loss"] = np.nan
        df["target"] = np.nan
        df["pattern"] = ""
        df["signal_reason"] = ""
        df["entry_engine"] = ""

        # Multiple take-profit support
        multi_tp = getattr(config, "multiple_take_profit", {})
        if multi_tp and multi_tp.get("enabled", False):
            levels = multi_tp.get("levels", [])
            for i, level in enumerate(levels):
                df[f"target_level_{i+1}"] = np.nan
                df[f"target_level_{i+1}_pct"] = level.get("percentage", 0)
        else:
            df["target_level_1"] = np.nan
            df["target_level_1_pct"] = 100

        df.loc[long_entry, "signal"] = 1
        df.loc[long_entry, "entry_price"] = df.loc[long_entry, "close"]
        df.loc[long_entry, "entry_trigger"] = df.loc[long_entry, "high"]
        df.loc[long_entry, "pattern"] = df.loc[long_entry, "bullish_pattern"]
        df.loc[long_entry, "signal_reason"] = "BUY"

        df.loc[short_entry, "signal"] = -1
        df.loc[short_entry, "entry_price"] = df.loc[short_entry, "close"]
        df.loc[short_entry, "entry_trigger"] = df.loc[short_entry, "low"]
        df.loc[short_entry, "pattern"] = df.loc[short_entry, "bearish_pattern"]
        df.loc[short_entry, "signal_reason"] = "SELL"

        # Override pattern names for alternative entry methods (keep original if candle pattern exists)
        # Use separate masks for long and short to avoid mismatching patterns with signal direction
        _no_candle_long = (df["bullish_pattern"] == "") & (df["signal"] == 1)
        _no_candle_short = (df["bearish_pattern"] == "") & (df["signal"] == -1)
        if _entry_xlong.any():
            df.loc[_entry_xlong & _no_candle_long, "pattern"] = "EMA Crossover"
        if _entry_xshort.any():
            df.loc[_entry_xshort & _no_candle_short, "pattern"] = "EMA Crossover"
        if _entry_plong.any():
            df.loc[_entry_plong & _no_candle_long, "pattern"] = "Pullback"
        if _entry_pshort.any():
            df.loc[_entry_pshort & _no_candle_short, "pattern"] = "Pullback"
        if _entry_blong.any():
            df.loc[_entry_blong & _no_candle_long, "pattern"] = "Breakout"
        if _entry_bshort.any():
            df.loc[_entry_bshort & _no_candle_short, "pattern"] = "Breakout"
        if _entry_slong.any():
            df.loc[_entry_slong & _no_candle_long, "pattern"] = "Strong Trend"
        if _entry_sshort.any():
            df.loc[_entry_sshort & _no_candle_short, "pattern"] = "Strong Trend"

        # Default engine label: every entry so far is a scalp-type entry.
        df.loc[df["signal"] != 0, "entry_engine"] = "scalp"

        # Trend-engine entries: label with their specific entry type and mark
        # the engine so the backtester applies trend trailing / regime exits.
        if _trend_long.any() or _trend_short.any():
            _trend_rows = (df["signal"] != 0) & (_trend_long | _trend_short)
            df.loc[_trend_rows, "pattern"] = _trend_kind[_trend_rows]
            df.loc[_trend_rows, "entry_engine"] = "trend"

        # Explicit pattern blocklist. Applied after every entry method has been
        # labelled, so it can suppress candle patterns and alternative entries
        # alike. Direction masks must also be cleared to stop the SL/TP block
        # below from re-populating a suppressed signal.
        _blocked = [
            str(p).strip().lower()
            for p in (getattr(config, "blocked_patterns", None) or [])
            if str(p).strip()
        ]
        if _blocked:
            _blocked_mask = (
                df["pattern"].astype(str).str.strip().str.lower().isin(_blocked)
                & (df["signal"] != 0)
            )
            if _blocked_mask.any():
                long_entry = long_entry & ~_blocked_mask
                short_entry = short_entry & ~_blocked_mask
                df.loc[_blocked_mask, "signal"] = 0
                df.loc[_blocked_mask, "entry_price"] = np.nan
                df.loc[_blocked_mask, "entry_trigger"] = np.nan
                df.loc[_blocked_mask, "stop_loss"] = np.nan
                df.loc[_blocked_mask, "target"] = np.nan
                df.loc[_blocked_mask, "pattern"] = ""
                df.loc[_blocked_mask, "signal_reason"] = ""
                df.loc[_blocked_mask, "entry_engine"] = ""

        # Skip trading during first ~15 min of the session (9:15-9:30)
        # to avoid opening-bell noise and erratic price action.
        if "datetime" in df.columns and not df.empty:
            from src.services.ist_timezone import OPENING_BELL_END as _ob_end
            _early = (df["signal"] != 0) & (df["datetime"].dt.time < _ob_end)
            if _early.any():
                df.loc[_early, "signal"] = 0
                df.loc[_early, "entry_price"] = np.nan
                df.loc[_early, "entry_trigger"] = np.nan
                df.loc[_early, "stop_loss"] = np.nan
                df.loc[_early, "target"] = np.nan
                df.loc[_early, "pattern"] = ""
                df.loc[_early, "signal_reason"] = ""
                df.loc[_early, "entry_engine"] = ""

        # Signal cooldown: blank out signals that fire too soon after a
        # previous signal in the same direction.
        cooldown_enabled = bool(getattr(config, "cooldown_enabled", False))
        cooldown_bars = int(getattr(config, "min_bars_between_trades", 0) or 0)
        if cooldown_enabled:
            cooldown_bars = int(getattr(config, "cooldown_bars", 2) or 2)
            cooldown_by_tf = getattr(config, "cooldown_bars_by_tf", {})
            if cooldown_by_tf:
                tf_value = getattr(config, "timeframe", None)
                if tf_value:
                    tf_str = tf_value.value if hasattr(tf_value, "value") else str(tf_value)
                    if tf_str in cooldown_by_tf:
                        cooldown_bars = int(cooldown_by_tf[tf_str])
        if cooldown_bars > 0:
            signal_mask = df["signal"] != 0
            signal_indices = df.index[signal_mask].tolist()
            last_idx = {}
            for idx in signal_indices:
                sig_dir = df.loc[idx, "signal"]
                last = last_idx.get(sig_dir, -cooldown_bars - 1)
                if idx - last <= cooldown_bars:
                    df.loc[idx, "signal"] = 0
                    df.loc[idx, "entry_price"] = np.nan
                    df.loc[idx, "entry_trigger"] = np.nan
                    df.loc[idx, "stop_loss"] = np.nan
                    df.loc[idx, "target"] = np.nan
                    df.loc[idx, "pattern"] = ""
                    df.loc[idx, "signal_reason"] = ""
                    df.loc[idx, "entry_engine"] = ""
                else:
                    last_idx[sig_dir] = idx

        use_atr = bool(getattr(config, "use_atr_sl_tp", False)) or bool(getattr(config, "high_winrate_mode", False))
        atr_sl_mult = float(getattr(config, "atr_sl_mult", 1.5) or 1.5)
        atr_tp_mult = float(getattr(config, "atr_tp_mult", 0.6) or 0.6)
        sl_buffer_mult = float(getattr(config, "sl_buffer_mult", 0.0) or 0.0)
        use_swing_sl = bool(getattr(config, "use_swing_sl", False))
        swing_lookback = int(getattr(config, "swing_lookback", 5) or 5)
        vol_sl_adjust = bool(getattr(config, "volatility_sl_adjust", False))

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
                if _tgt_nan.any():
                    _ep = df.loc[_tgt_nan, "entry_price"]
                    if _sign == 1:
                        df.loc[_tgt_nan, "target"] = _ep * (1 + fallback_sl_pct * 2)
                    else:
                        df.loc[_tgt_nan, "target"] = _ep * (1 - fallback_sl_pct * 2)
                    print(f"  [TP-GUARD] {int(_tgt_nan.sum())} signal(s) with NaN target "
                          f"— applied {fallback_sl_pct*200:.1f}% fallback target")

        # Trend-engine SL/TP: wider stop and far target. When ATR trailing is
        # enabled (trend_atr_trail_enabled), the trail — not the target — is
        # what actually locks in the profit.
        if _regime_on and (_trend_long.any() or _trend_short.any()):
            _tsl = float(getattr(config, "trend_sl_atr_mult", 1.3) or 1.3)
            _ttp = float(getattr(config, "trend_tp_atr_mult", 4.0) or 4.0)
            _sig_rows = df["signal"] != 0
            _t_long_rows = _sig_rows & _trend_long
            _t_short_rows = _sig_rows & _trend_short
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
        min_tgt_per_tf = getattr(config, "min_target_per_timeframe", {})
        max_tgt_per_tf = getattr(config, "max_target_per_timeframe", {})
        pct_tgt_per_tf = getattr(config, "percentage_target_per_timeframe", {})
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

        # Apply dynamic targets based on market conditions
        if dyn_tgt and dyn_tgt.get("enabled", False):
            use_atr_mult = dyn_tgt.get("use_atr_multiplier", True)
            use_vol_adj = dyn_tgt.get("use_volatility_adjustment", True)
            use_slope_adj = dyn_tgt.get("use_slope_adjustment", True)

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

        # Apply target-to-stop-loss ratio validation
        if val_rules:
            min_ratio = val_rules.get("min_target_to_sl_ratio", 1.0)
            max_ratio = val_rules.get("max_target_to_sl_ratio", 10.0)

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
        if multi_tp and multi_tp.get("enabled", False):
            levels = multi_tp.get("levels", [])
            if levels:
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

        if warmup_bars > 0:
            warmup_mask = df["is_warmup"]
            warmup_signal_count = int((warmup_mask & (df["signal"] != 0)).sum())
            if warmup_signal_count > 0:
                df.loc[warmup_mask, "signal"] = 0
                df.loc[warmup_mask, "entry_price"] = np.nan
                df.loc[warmup_mask, "entry_trigger"] = np.nan
                df.loc[warmup_mask, "stop_loss"] = np.nan
                df.loc[warmup_mask, "target"] = np.nan
                df.loc[warmup_mask, "pattern"] = ""
                df.loc[warmup_mask, "signal_reason"] = ""
                df.loc[warmup_mask, "entry_engine"] = ""
                for col in df.columns:
                    if col.startswith("target_level_"):
                        df.loc[warmup_mask, col] = np.nan
                print(f"  [WARMUP] Suppressed {warmup_signal_count} signal(s) in first {warmup_bars} warm-up bars")

            df.attrs["warmup_bars"] = warmup_bars

        if bool(getattr(config, "live_only_closed_bars", True)) and "is_forming" in df.columns:
            forming_mask = df["is_forming"]
            forming_signal_count = int((forming_mask & (df["signal"] != 0)).sum())
            if forming_signal_count > 0:
                df.loc[forming_mask, "signal"] = 0
                df.loc[forming_mask, "entry_price"] = np.nan
                df.loc[forming_mask, "entry_trigger"] = np.nan
                df.loc[forming_mask, "stop_loss"] = np.nan
                df.loc[forming_mask, "target"] = np.nan
                df.loc[forming_mask, "pattern"] = ""
                df.loc[forming_mask, "signal_reason"] = ""
                df.loc[forming_mask, "entry_engine"] = ""
                for col in df.columns:
                    if col.startswith("target_level_"):
                        df.loc[forming_mask, col] = np.nan
                print(f"  [LIVE] Suppressed {forming_signal_count} signal(s) on forming bar(s)")

        # Suppress signals on partial sessions (include mode). Session-context
        # indicators (VWAP, session VAH/VAL, ORB range) are undefined on partial
        # days; any signal that fired there is dropped so partial-day data can't
        # corrupt results.
        if handling == "include" and "is_partial_session" in df.columns:
            partial_mask = df["is_partial_session"].astype(bool)
            partial_signal_count = int((partial_mask & (df["signal"] != 0)).sum())
            if partial_signal_count > 0:
                df.loc[partial_mask, "signal"] = 0
                df.loc[partial_mask, "entry_price"] = np.nan
                df.loc[partial_mask, "entry_trigger"] = np.nan
                df.loc[partial_mask, "stop_loss"] = np.nan
                df.loc[partial_mask, "target"] = np.nan
                df.loc[partial_mask, "pattern"] = ""
                df.loc[partial_mask, "signal_reason"] = ""
                df.loc[partial_mask, "entry_engine"] = ""
                for col in df.columns:
                    if col.startswith("target_level_"):
                        df.loc[partial_mask, col] = np.nan
                print(f"  [PARTIAL-SESSION] Suppressed {partial_signal_count} signal(s) "
                      f"on partial-session bars")

        if not bool(getattr(config, "partial_session_marker_column", True)) \
                and "is_partial_session" in df.columns:
            df = df.drop(columns=["is_partial_session"])

        return df
