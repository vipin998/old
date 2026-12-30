"""EntryAssembler: alternative entry methods + the regime/trend engine.

Builds the full ``long_entry``/``short_entry`` masks on top of the base
trend+pattern entries:

1. EMA crossover       - fast EMA crosses the slow EMA
2. Pullback            - price pulls back to the fast EMA in an established trend
3. Breakout            - price breaks a recent swing high/low (or fractal level)
4. Pattern-free        - strong slope trend without a candle pattern
5. Regime/trend engine - preset 32 "Trend Ignition" (ORB ignition,
                        pullback, resumption, regime flip) with the
                        regime router, chop veto and lunch block.

The per-method masks are stored on the context for the pattern-name
overrides in SignalBuilder.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from trading_engine.utils.guards import (
    get_nonnegative_float,
    get_nonnegative_int,
    get_positive_float,
    get_positive_int,
    resolve_config_value,
)

_log = logging.getLogger(__name__)


class EntryAssembler:
    """Alternative entry methods + regime/trend-engine entries."""

    @staticmethod
    def apply(ctx):
        df = ctx.df
        config = ctx.config
        up, down = ctx.up, ctx.down
        min_slope = ctx.min_slope

        long_entry = up & (df["bullish_pattern"] != "") & bool(getattr(config, "allow_long", True))
        short_entry = down & (df["bearish_pattern"] != "") & bool(config.allow_short)
        ctx.funnel.snap("trend+pattern", long_entry, short_entry)
        _log.debug("[entryassembler] start | base long=%d short=%d",
                   int(long_entry.sum()), int(short_entry.sum()))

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
            _xs_min = resolve_config_value(
                config, "crossover_min_slope", 0.0, get_nonnegative_float,
                float(getattr(config, "crossover_min_slope", 0.0) or 0.0),
            )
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
            # Candle-body confluence: the crossing candle (or a candle within
            # crossover_candle_lookback_bars after it) must print a decisive
            # body in the trade direction. A doji cross defers the entry to
            # the first qualifying candle inside the lookback; with lookback 0
            # nothing fires until a qualifying body appears on the cross bar
            # itself. NaN angles compare False and are never zero-filled.
            _xc_angle_min = resolve_config_value(
                config, "crossover_candle_angle_min", 0.0, get_nonnegative_float,
                float(getattr(config, "crossover_candle_angle_min", 0.0) or 0.0),
            )
            if _xc_angle_min > 0 and "candle_angle_atr_deg" in df.columns:
                _xc_lookback = resolve_config_value(
                    config, "crossover_candle_lookback_bars", 0,
                    get_nonnegative_int,
                    int(getattr(config, "crossover_candle_lookback_bars", 0) or 0),
                )
                _body_up = df["candle_angle_atr_deg"] >= _xc_angle_min
                _body_dn = df["candle_angle_atr_deg"] <= -_xc_angle_min
                _entry_xlong = EntryAssembler._candle_rescue(
                    _entry_xlong, _body_up, _xc_lookback)
                _entry_xshort = EntryAssembler._candle_rescue(
                    _entry_xshort, _body_dn, _xc_lookback)
            long_entry = long_entry | _entry_xlong
            short_entry = short_entry | _entry_xshort

        # 2. Pullback Entry — price pulls back to EMA in established trend
        if bool(getattr(config, "allow_pullback_entry", False)):
            _pb_dist = resolve_config_value(
                config, "pullback_max_distance_atr", 0.5, get_nonnegative_float,
                float(getattr(config, "pullback_max_distance_atr", 0.5) or 0.5),
            )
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
                _pb_n = max(1, resolve_config_value(
                    config, "pullback_min_trend_bars", 3, get_nonnegative_int,
                    int(getattr(config, "pullback_min_trend_bars", 3) or 3),
                ))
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
                _k = max(1, resolve_config_value(
                    config, "breakout_fractal_lookback", 2, get_positive_int,
                    int(getattr(config, "breakout_fractal_lookback", 2) or 2),
                ))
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
                _bb_lk = resolve_config_value(
                    config, "breakout_lookback_bars", 5, get_positive_int,
                    int(getattr(config, "breakout_lookback_bars", 5) or 5),
                )
                _r_high = df["high"].rolling(_bb_lk, min_periods=_bb_lk).max().shift(1)
                _r_low = df["low"].rolling(_bb_lk, min_periods=_bb_lk).min().shift(1)
            _entry_blong = up & (df["high"] > _r_high) & (df["close"] > df["open"])
            _entry_bshort = down & (df["low"] < _r_low) & (df["close"] < df["open"])
            long_entry = long_entry | _entry_blong
            short_entry = short_entry | _entry_bshort

        # 4. Pattern-Free Entry — strong trend without requiring a candle pattern
        if bool(getattr(config, "allow_pattern_free_entry", False)):
            _sf_mul = resolve_config_value(
                config, "pattern_free_strength_mult", 1.5, get_positive_float,
                float(getattr(config, "pattern_free_strength_mult", 1.5) or 1.5),
            )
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
            # free entries at extensions up to ~3 ATR.
            _pf_max_ext = resolve_config_value(
                config, "pattern_free_max_extension_atr", 1.5,
                get_nonnegative_float,
                float(getattr(config, "pattern_free_max_extension_atr", 1.5) or 0.0),
            )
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
            # replay. Legacy mode skips it.
            _pf_mom = bool(getattr(config, "pattern_free_momentum_lead", True))
            if _pf_mom and not bool(getattr(config, "legacy_entry_mode", False)):
                _lead_long = df["ema_fast_slope_deg"] >= df["ema_slow_slope_deg"]
                _lead_short = df["ema_fast_slope_deg"] <= df["ema_slow_slope_deg"]
            else:
                _lead_long = pd.Series(True, index=df.index)
                _lead_short = pd.Series(True, index=df.index)

            # Candle-body confluence: pattern-free entries additionally print
            # a decisive body in the trade direction. 0 disables the gate, so
            # NaN-heavy frames keep the legacy behavior. NaN angles compare
            # False and are never zero-filled.
            _pf_angle_min = resolve_config_value(
                config, "pattern_free_candle_angle_min", 0.0,
                get_nonnegative_float,
                float(getattr(config, "pattern_free_candle_angle_min", 0.0) or 0.0),
            )
            if _pf_angle_min > 0 and "candle_angle_atr_deg" in df.columns:
                _body_long = df["candle_angle_atr_deg"] >= _pf_angle_min
                _body_short = df["candle_angle_atr_deg"] <= -_pf_angle_min
            else:
                _body_long = pd.Series(True, index=df.index)
                _body_short = pd.Series(True, index=df.index)

            _entry_slong = (
                up & _strong & _tf_ok & _ext_ok_long & _lead_long & _body_long
                & bool(getattr(config, "allow_long", True))
            )
            _entry_sshort = (
                down & _strong & _tf_ok & _ext_ok_short & _lead_short & _body_short
                & bool(config.allow_short)
            )
            long_entry = long_entry | _entry_slong
            short_entry = short_entry | _entry_sshort
        ctx.funnel.snap("alts", long_entry, short_entry)
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug(
                "[entryassembler] alt methods | crossover_long=%d crossover_short=%d "
                "pullback_long=%d pullback_short=%d breakout_long=%d breakout_short=%d "
                "patternfree_long=%d patternfree_short=%d | total long=%d short=%d",
                int(_entry_xlong.sum()), int(_entry_xshort.sum()),
                int(_entry_plong.sum()), int(_entry_pshort.sum()),
                int(_entry_blong.sum()), int(_entry_bshort.sum()),
                int(_entry_slong.sum()), int(_entry_sshort.sum()),
                int(long_entry.sum()), int(short_entry.sum()),
            )

        # Publish pre-restriction masks on the shared context so the regime
        # restriction stage can live in its own behavior-preserving method
        # (Phase 2.2).
        ctx.long_entry = long_entry
        ctx.short_entry = short_entry
        ctx.entry_methods = {
            "xlong": _entry_xlong, "xshort": _entry_xshort,
            "plong": _entry_plong, "pshort": _entry_pshort,
            "blong": _entry_blong, "bshort": _entry_bshort,
            "slong": _entry_slong, "sshort": _entry_sshort,
        }
        return EntryAssembler._apply_regime_restrictions(ctx)

    @staticmethod
    def _candle_rescue(cross: pd.Series, body_ok: pd.Series, lookback: int) -> pd.Series:
        """Move each True cross to the first bar in [i, i+lookback] whose
        candle body qualifies (body_ok); crosses with no qualifying candle in
        the window drop out. Forward-looking only - no negative shifts."""
        _out = pd.Series(False, index=cross.index)
        _c = cross.to_numpy()
        _q = body_ok.to_numpy()
        _n = len(_c)
        _e = np.zeros(_n, dtype=bool)
        for _i in range(_n):
            if not _c[_i]:
                continue
            for _k in range(int(lookback) + 1):
                if _i + _k >= _n:
                    break
                if _q[_i + _k]:
                    _e[_i + _k] = True
                    break
        _out.iloc[:] = _e
        return _out

    @staticmethod
    def _record_veto(ctx, code, blocked_mask=None, conditions=None):
        """Record a restriction's blocked bars and active condition masks."""
        if blocked_mask is not None:
            _b = blocked_mask.fillna(False).astype(bool)
            _prev = ctx.veto_reasons.get(code)
            ctx.veto_reasons[code] = _b if _prev is None else (_prev | _b)
        for _key, _mask in (conditions or {}).items():
            _a = _mask.fillna(False).astype(bool)
            _prev = ctx.veto_conditions.get(_key)
            ctx.veto_conditions[_key] = _a if _prev is None else (_prev | _a)

    @staticmethod
    def _apply_regime_restrictions(ctx):
        """Apply the regime router/chop/lunch/trend-engine restrictions.

        Extracted verbatim from ``apply`` (behavior-preserving); each
        restriction additionally records its blocked bars in
        ``ctx.veto_reasons`` and, where direction-agnostic, its active
        condition mask in ``ctx.veto_conditions``.
        """
        df = ctx.df
        config = ctx.config
        long_entry = ctx.long_entry
        short_entry = ctx.short_entry
        _entry_xlong = ctx.entry_methods.get(
            "xlong", pd.Series(False, index=df.index))
        _entry_xshort = ctx.entry_methods.get(
            "xshort", pd.Series(False, index=df.index))
        _entry_plong = ctx.entry_methods.get(
            "plong", pd.Series(False, index=df.index))
        _entry_pshort = ctx.entry_methods.get(
            "pshort", pd.Series(False, index=df.index))
        _entry_blong = ctx.entry_methods.get(
            "blong", pd.Series(False, index=df.index))
        _entry_bshort = ctx.entry_methods.get(
            "bshort", pd.Series(False, index=df.index))
        _entry_slong = ctx.entry_methods.get(
            "slong", pd.Series(False, index=df.index))
        _entry_sshort = ctx.entry_methods.get(
            "sshort", pd.Series(False, index=df.index))

        # === REGIME DETECTION / TREND ENGINE (preset 32 "Trend Ignition") ===
        _regime_on = bool(getattr(config, "regime_detection_enabled", False))
        # Trend-entry masks are defined even when the regime engine is off so
        # the labelling and SL/TP sections below can reference them always.
        _trend_long = pd.Series(False, index=df.index)
        _trend_short = pd.Series(False, index=df.index)
        _trend_kind = pd.Series("", index=df.index, dtype=object)

        if _regime_on:
            from ..indicators.regime import compute_regime_features

            df = compute_regime_features(df, config).reset_index(drop=True)
            # Re-align the local entry masks (and ctx.entry_methods) with the
            # (possibly re-indexed) df.
            for _mask_name in ("long_entry", "short_entry",
                               "_entry_xlong", "_entry_xshort",
                               "_entry_plong", "_entry_pshort",
                               "_entry_blong", "_entry_bshort",
                               "_entry_slong", "_entry_sshort"):
                _m = locals()[_mask_name]
                _m.index = df.index
            for _k, _m in ctx.entry_methods.items():
                if _m is not None:
                    _m.index = df.index

            _regime_valid = df["regime_valid"].fillna(False).astype(bool)
            _regime_dir = pd.to_numeric(
                df["regime_dir"], errors="coerce").fillna(0).astype(int)
            _regime_name = df["regime"].fillna("").astype(str)

            # ---- Router: block counter-regime scalp entries ----
            if bool(getattr(config, "regime_router_enabled", True)):
                _router_long = (_regime_valid & (_regime_dir == -1)).fillna(False)
                _router_short = (_regime_valid & (_regime_dir == 1)).fillna(False)
                _before_l, _before_s = long_entry, short_entry
                long_entry = long_entry & ~_router_long
                short_entry = short_entry & ~_router_short
                EntryAssembler._record_veto(
                    ctx, "REGIME_ROUTER",
                    (_before_l & ~long_entry) | (_before_s & ~short_entry),
                    {
                        "REGIME_ROUTER_LONG": _router_long,
                        "REGIME_ROUTER_SHORT": _router_short,
                    },
                )

            # ---- Valid-entry gate: no entries until the regime has warmed up ----
            if bool(getattr(config, "regime_require_valid_entry", False)):
                _req_block = (~_regime_valid).fillna(False)
                _before_l, _before_s = long_entry, short_entry
                long_entry = long_entry & _regime_valid
                short_entry = short_entry & _regime_valid
                EntryAssembler._record_veto(
                    ctx, "REGIME_REQUIRE_VALID",
                    (_before_l & ~long_entry) | (_before_s & ~short_entry),
                    {"REGIME_REQUIRE_VALID": _req_block},
                )

            # ---- Chop veto: entry-timeframe ADX/gap chop check ----
            if bool(getattr(config, "chop_veto_enabled", True)):
                if bool(getattr(config, "regime_use_execution_chop", True)):
                    _chop_adx = pd.to_numeric(df["exec_adx"], errors="coerce")
                    _chop_gap = pd.to_numeric(
                        df["exec_gap_atr"], errors="coerce").abs()
                    _chop_adx_max = resolve_config_value(
                        config, "regime_exec_adx_chop_max", 20.0,
                        get_nonnegative_float,
                        float(getattr(config, "regime_exec_adx_chop_max", 20.0) or 20.0),
                    )
                    _chop_gap_max = resolve_config_value(
                        config, "regime_exec_gap_atr_chop", 0.30,
                        get_nonnegative_float,
                        float(getattr(config, "regime_exec_gap_atr_chop", 0.30) or 0.30),
                    )
                else:
                    _chop_adx = pd.to_numeric(df["regime_adx"], errors="coerce")
                    _chop_gap = pd.to_numeric(
                        df["regime_gap_atr"], errors="coerce").abs()
                    _chop_adx_max = resolve_config_value(
                        config, "regime_adx_chop_max", 18.0,
                        get_nonnegative_float,
                        float(getattr(config, "regime_adx_chop_max", 18.0) or 18.0),
                    )
                    _chop_gap_max = resolve_config_value(
                        config, "regime_gap_atr_chop", 0.15,
                        get_nonnegative_float,
                        float(getattr(config, "regime_gap_atr_chop", 0.15) or 0.15),
                    )
                _chop = (
                    _regime_valid
                    & (_chop_adx < _chop_adx_max)
                    & (_chop_gap < _chop_gap_max)
                ).fillna(False)
                _before_l, _before_s = long_entry, short_entry
                long_entry = long_entry & ~_chop
                short_entry = short_entry & ~_chop
                EntryAssembler._record_veto(
                    ctx, "CHOP_VETO",
                    (_before_l & ~long_entry) | (_before_s & ~short_entry),
                    {"CHOP_VETO": _chop},
                )

            # ---- Scalp-only-in-range: trend regimes only trade the trend engine ----
            if bool(getattr(config, "regime_scalp_only_in_range", False)):
                _scalp_ok = ((~_regime_valid) | (_regime_name == "RANGE")).fillna(False)
                _scalp_block = ~_scalp_ok
                _before_l, _before_s = long_entry, short_entry
                long_entry = long_entry & _scalp_ok
                short_entry = short_entry & _scalp_ok
                EntryAssembler._record_veto(
                    ctx, "SCALP_ONLY_RANGE",
                    (_before_l & ~long_entry) | (_before_s & ~short_entry),
                    {"SCALP_ONLY_RANGE": _scalp_block},
                )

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
                ).fillna(False)
                _before_l, _before_s = long_entry, short_entry
                long_entry = long_entry & ~_lunch_block
                short_entry = short_entry & ~_lunch_block
                EntryAssembler._record_veto(
                    ctx, "LUNCH_BLOCK",
                    (_before_l & ~long_entry) | (_before_s & ~short_entry),
                    {"LUNCH_BLOCK": _lunch_block},
                )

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

                # (The former "Trend VWAP Break" anchored-mean setup was
                # removed with the anchored-mean setup 2026-12-30;
                # ORB ignition and regime-flip entries cover the same breaks.)

                # 2. Pullback to the regime slow EMA + continuation close.
                if bool(getattr(config, "trend_pullback_entry", True)):
                    _pb_atr = resolve_config_value(
                        config, "trend_pullback_atr", 0.25,
                        get_nonnegative_float,
                        float(getattr(config, "trend_pullback_atr", 0.25) or 0.25),
                    )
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

                # 3. Resumption: reclaim of the regime fast EMA after a bounce.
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

                # 4. Regime flip: first bar of the new regime with price on the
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

                # 5. Trend Continuation (doc §7): a SEPARATE setup for a
                #    one-direction grind that never pulls back to the EMAs.
                #    Behind its own flag so its impact is measurable; ORB
                #    one-shot semantics are untouched. Logic lives in
                #    strategies/trend_continuation.py (unit-tested in
                #    isolation; this block only wires regime + ATR context).
                if bool(getattr(config, "trend_continuation_v1", False)):
                    from trading_engine.strategies.trend_continuation import (
                        trend_continuation_entries,
                    )

                    _cont_l, _cont_s = trend_continuation_entries(
                        df,
                        up_regime=_up_regime,
                        dn_regime=_dn_regime,
                        atr_safe=_atr_safe,
                        enabled=True,
                        consolidation_bars=int(
                            getattr(
                                config, "trend_continuation_consolidation_bars", 3
                            ) or 3
                        ),
                        consolidation_range_atr=float(
                            getattr(
                                config,
                                "trend_continuation_consolidation_range_atr",
                                1.5,
                            ) or 1.5
                        ),
                        max_extension_atr=float(
                            getattr(
                                config, "trend_continuation_max_extension_atr", 1.0
                            ) or 1.0
                        ),
                        close_position_min=float(
                            getattr(
                                config, "trend_continuation_close_position_min", 0.3
                            ) or 0.3
                        ),
                        upper_wick_max=float(
                            getattr(
                                config, "trend_continuation_upper_wick_max", 0.5
                            ) or 0.5
                        ),
                    )
                    _t_long = _t_long | _cont_l
                    _t_short = _t_short | _cont_s
                    _kind = _kind.where(~_cont_l, "Trend Continuation")
                    _kind = _kind.where(~_cont_s, "Trend Continuation")
                    _log.debug(
                        "[entryassembler] trend-continuation | long=%d short=%d",
                        int(_cont_l.sum()), int(_cont_s.sum()),
                    )

                _trend_long = (_t_long & _allow_l).fillna(False)
                _trend_short = (_t_short & _allow_s).fillna(False)
                _trend_kind = _kind

            if _log.isEnabledFor(logging.DEBUG):
                _log.debug(
                    "[entryassembler] regime | trend_long=%d trend_short=%d kinds=%s "
                    "scalp long=%d short=%d",
                    int(_trend_long.sum()), int(_trend_short.sum()),
                    dict(_trend_kind[_trend_kind != ""].value_counts())
                    if (_trend_kind != "").any() else "-",
                    int(long_entry.sum()), int(short_entry.sum()),
                )

        ctx.df = df  # regime section may have re-indexed/replaced the frame
        ctx.long_entry = long_entry
        ctx.short_entry = short_entry
        ctx.trend_long = _trend_long
        ctx.trend_short = _trend_short
        ctx.trend_kind = _trend_kind
        ctx.regime_on = _regime_on
        ctx.entry_methods = {
            "xlong": _entry_xlong, "xshort": _entry_xshort,
            "plong": _entry_plong, "pshort": _entry_pshort,
            "blong": _entry_blong, "bshort": _entry_bshort,
            "slong": _entry_slong, "sshort": _entry_sshort,
        }

        _log.debug("[entryassembler] done | long=%d short=%d trend_long=%d "
                   "trend_short=%d regime=%s",
                   int(long_entry.sum()), int(short_entry.sum()),
                   int(_trend_long.sum()), int(_trend_short.sum()), _regime_on)
        return ctx
