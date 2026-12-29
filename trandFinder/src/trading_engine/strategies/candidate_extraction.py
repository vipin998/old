"""RawCandidateExtractor: per-method raw candidates before TrendFilters.

Runs right after PatternDetector and BEFORE TrendFilters' restrictive chain
(slope floors, HTF alignment, price position, ...). Uses only raw evidence so
opportunities that legacy filters would delete remain observable for the
SignalDecisionEngine / candidate audit.

The extractor never mutates ``ctx.up`` / ``ctx.down`` or any legacy entry
mask. Everything is gated by ``raw_candidates_enabled`` (default False) and
is also activated automatically when a shadow consumer (the signal decision
engine or Section 18 shadow mode) is active.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from trading_engine.utils.guards import (
    get_boolean,
    get_nonnegative_float,
    get_nonnegative_int,
    get_positive_float,
    get_positive_int,
)

_log = logging.getLogger(__name__)


def _raw_enabled(config) -> bool:
    """Raw extraction runs when explicitly enabled or a shadow consumer asks."""
    if get_boolean(config, "raw_candidates_enabled", False):
        return True
    if get_boolean(config, "signal_decision_engine_enabled", False):
        return True
    if get_boolean(config, "section18_shadow_mode", False):
        return True
    return False


def _empty_false(index) -> pd.Series:
    return pd.Series(False, index=index, dtype=bool)


class RawCandidateExtractor:
    """Build raw per-method candidate masks from pre-filter evidence."""

    @staticmethod
    def extract(ctx):
        df = ctx.df
        config = ctx.config
        index = df.index

        methods = {
            "xlong": _empty_false(index), "xshort": _empty_false(index),
            "plong": _empty_false(index), "pshort": _empty_false(index),
            "blong": _empty_false(index), "bshort": _empty_false(index),
            "slong": _empty_false(index), "sshort": _empty_false(index),
        }
        raw_long = _empty_false(index)
        raw_short = _empty_false(index)
        pattern_long = _empty_false(index)
        pattern_short = _empty_false(index)
        status = {"TREND_ENGINE": "NOT_EVALUATED"}

        if not _raw_enabled(config):
            ctx.raw_methods = methods
            ctx.raw_long = raw_long
            ctx.raw_short = raw_short
            ctx.raw_pattern_long = pattern_long
            ctx.raw_pattern_short = pattern_short
            ctx.raw_status = status
            return ctx

        ema_fast = pd.to_numeric(df.get("ema_fast"), errors="coerce")
        ema_slow = pd.to_numeric(df.get("ema_slow"), errors="coerce")
        close = pd.to_numeric(df.get("close"), errors="coerce")
        open_ = pd.to_numeric(df.get("open"), errors="coerce")
        high = pd.to_numeric(df.get("high"), errors="coerce")
        low = pd.to_numeric(df.get("low"), errors="coerce")
        atr = pd.to_numeric(df.get("atr"), errors="coerce")
        slope = pd.to_numeric(df.get("ema_fast_slope_deg"), errors="coerce")
        slope_s = pd.to_numeric(df.get("ema_slow_slope_deg"), errors="coerce")

        if "bullish_pattern_raw" in df.columns:
            bull_label = df["bullish_pattern_raw"].fillna("").astype(str)
        else:
            bull_label = df.get("bullish_pattern", pd.Series("", index=index)).fillna("").astype(str)
        if "bearish_pattern_raw" in df.columns:
            bear_label = df["bearish_pattern_raw"].fillna("").astype(str)
        else:
            bear_label = df.get("bearish_pattern", pd.Series("", index=index)).fillna("").astype(str)

        # Raw EMA direction (alignment only, no slope floor / HTF / price pos).
        bull_trend = (ema_fast > ema_slow).fillna(False).astype(bool)
        bear_trend = (ema_fast < ema_slow).fillna(False).astype(bool)

        # Raw base: EMA alignment + raw candle pattern present.
        pattern_long = (bull_trend & (bull_label != "")).fillna(False).astype(bool)
        pattern_short = (bear_trend & (bear_label != "")).fillna(False).astype(bool)

        allow_long = bool(getattr(config, "allow_long", True))
        allow_short = bool(getattr(config, "allow_short", True))

        # 1. EMA crossover (raw cross, optional min slope).
        fast_above = (ema_fast > ema_slow).fillna(False).astype(bool)
        fast_below = (ema_fast < ema_slow).fillna(False).astype(bool)
        prev_above = fast_above.shift(1, fill_value=False).astype(bool)
        prev_below = fast_below.shift(1, fill_value=False).astype(bool)
        cross_up = fast_above & ~prev_above
        cross_dn = fast_below & ~prev_below
        try:
            xs_min = get_nonnegative_float(config, "crossover_min_slope", 0.0)
        except ValueError:
            xs_min = float(getattr(config, "crossover_min_slope", 0.0) or 0.0)
        if xs_min > 0:
            cross_up = cross_up & (slope >= xs_min)
            cross_dn = cross_dn & (slope <= -xs_min)
        methods["xlong"] = cross_up.fillna(False).astype(bool)
        methods["xshort"] = cross_dn.fillna(False).astype(bool)

        # 2. Pullback proximity (close vs fast EMA).
        try:
            pb_dist = get_nonnegative_float(
                config, "pullback_max_distance_atr", 0.5
            )
        except ValueError:
            pb_dist = float(getattr(config, "pullback_max_distance_atr", 0.5) or 0.5)
        was_above = (close > ema_fast).shift(1).fillna(False)
        dipped = (low <= ema_fast + atr * pb_dist) & was_above
        bounced = close > ema_fast
        plong = bull_trend & dipped & bounced
        was_below = (close < ema_fast).shift(1).fillna(False)
        rallied = (high >= ema_fast - atr * pb_dist) & was_below
        dropped = close < ema_fast
        pshort = bear_trend & rallied & dropped
        if bool(getattr(config, "pullback_require_established_trend", False)):
            try:
                pb_n = max(1, get_nonnegative_int(
                    config, "pullback_min_trend_bars", 3
                ))
            except ValueError:
                pb_n = max(1, int(getattr(config, "pullback_min_trend_bars", 3) or 3))
            est_up = (
                (slope > 0).rolling(pb_n, min_periods=pb_n).sum() >= pb_n
            )
            est_dn = (
                (slope < 0).rolling(pb_n, min_periods=pb_n).sum() >= pb_n
            )
            plong = plong & est_up
            pshort = pshort & est_dn
        methods["plong"] = plong.fillna(False).astype(bool)
        methods["pshort"] = pshort.fillna(False).astype(bool)

        # 3. Breakout (raw fractal / swing levels; no slope floor).
        if bool(getattr(config, "breakout_use_fractal_levels", False)):
            try:
                k = max(1, get_positive_int(config, "breakout_fractal_lookback", 2))
            except ValueError:
                k = max(1, int(getattr(config, "breakout_fractal_lookback", 2) or 2))
            prev_hi = high.rolling(k, min_periods=k).max().shift(1)
            next_hi = (
                high.iloc[::-1].rolling(k, min_periods=k).max().shift(1).iloc[::-1]
            )
            sw_high = (high > prev_hi) & (high > next_hi)
            prev_lo = low.rolling(k, min_periods=k).min().shift(1)
            next_lo = (
                low.iloc[::-1].rolling(k, min_periods=k).min().shift(1).iloc[::-1]
            )
            sw_low = (low < prev_lo) & (low < next_lo)
            r_high = high.where(sw_high.shift(k).fillna(False)).ffill()
            r_low = low.where(sw_low.shift(k).fillna(False)).ffill()
        else:
            try:
                bb_lk = get_positive_int(config, "breakout_lookback_bars", 5)
            except ValueError:
                bb_lk = max(1, int(getattr(config, "breakout_lookback_bars", 5) or 5))
            r_high = high.rolling(bb_lk, min_periods=bb_lk).max().shift(1)
            r_low = low.rolling(bb_lk, min_periods=bb_lk).min().shift(1)
        blong = bull_trend & (high > r_high) & (close > open_)
        bshort = bear_trend & (low < r_low) & (close < open_)
        methods["blong"] = blong.fillna(False).astype(bool)
        methods["bshort"] = bshort.fillna(False).astype(bool)

        # 4. Pattern-free: raw slope strength (no candle pattern required).
        try:
            sf_mult = get_positive_float(config, "pattern_free_strength_mult", 1.5)
        except ValueError:
            sf_mult = float(getattr(config, "pattern_free_strength_mult", 1.5) or 1.5)
        strong_up = slope >= (float(ctx.min_slope) * sf_mult)
        strong_dn = slope <= -(float(ctx.min_slope) * sf_mult)

        pf_tfs = getattr(config, "pattern_free_allowed_timeframes", None)
        pf_tfs = [str(t).strip().lower() for t in (pf_tfs or []) if str(t).strip()]
        tf_val = getattr(config, "timeframe", None)
        tf_name = (
            tf_val.value if hasattr(tf_val, "value") else str(tf_val or "")
        ).strip().lower()
        if not pf_tfs or "all" in pf_tfs or not tf_name:
            tf_ok = pd.Series(True, index=index)
        else:
            tf_ok = pd.Series(tf_name in pf_tfs, index=index)

        try:
            pf_max_ext = get_nonnegative_float(
                config, "pattern_free_max_extension_atr", 1.5
            )
        except ValueError:
            pf_max_ext = float(
                getattr(config, "pattern_free_max_extension_atr", 1.5) or 0.0
            )
        if pf_max_ext > 0 and not bool(getattr(config, "legacy_entry_mode", False)):
            atr_safe = atr.replace(0, np.nan)
            ext_long = (close - ema_fast) / atr_safe
            ext_short = (ema_fast - close) / atr_safe
            ext_ok_long = (ext_long <= pf_max_ext).fillna(False)
            ext_ok_short = (ext_short <= pf_max_ext).fillna(False)
        else:
            ext_ok_long = pd.Series(True, index=index)
            ext_ok_short = pd.Series(True, index=index)

        pf_mom = bool(getattr(config, "pattern_free_momentum_lead", True))
        if pf_mom and not bool(getattr(config, "legacy_entry_mode", False)):
            lead_long = slope >= slope_s
            lead_short = slope <= slope_s
        else:
            lead_long = pd.Series(True, index=index)
            lead_short = pd.Series(True, index=index)

        slong = strong_up & tf_ok & ext_ok_long & lead_long
        sshort = strong_dn & tf_ok & ext_ok_short & lead_short
        methods["slong"] = slong.fillna(False).astype(bool)
        methods["sshort"] = sshort.fillna(False).astype(bool)

        # Union of raw evidence; direction allow flags gate the observable
        # directional raw masks (method masks stay ungated for audit).
        union_long = pattern_long.copy()
        union_short = pattern_short.copy()
        for _key in ("xlong", "plong", "blong", "slong"):
            union_long = union_long | methods[_key]
        for _key in ("xshort", "pshort", "bshort", "sshort"):
            union_short = union_short | methods[_key]
        raw_long = (union_long & allow_long).fillna(False).astype(bool)
        raw_short = (union_short & allow_short).fillna(False).astype(bool)

        ctx.raw_methods = methods
        ctx.raw_long = raw_long
        ctx.raw_short = raw_short
        ctx.raw_pattern_long = pattern_long
        ctx.raw_pattern_short = pattern_short
        ctx.raw_status = status

        _log.debug(
            "[rawcandidates] tf=%s | long=%d short=%d | pattern=%d/%d "
            "x=%d/%d p=%d/%d b=%d/%d s=%d/%d | TREND_ENGINE=NOT_EVALUATED",
            ctx.tf_name, int(raw_long.sum()), int(raw_short.sum()),
            int(pattern_long.sum()), int(pattern_short.sum()),
            int(methods["xlong"].sum()), int(methods["xshort"].sum()),
            int(methods["plong"].sum()), int(methods["pshort"].sum()),
            int(methods["blong"].sum()), int(methods["bshort"].sum()),
            int(methods["slong"].sum()), int(methods["sshort"].sum()),
        )
        return ctx
