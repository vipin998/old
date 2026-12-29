"""Independent reference oracles used by simulator expectations.

These functions intentionally do not import the production implementations
they validate (PatternDetector / ORB / decision-stage branch rules).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .calendar import parse_hhmm, parse_timeframe


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _append_reason(cur: pd.Series, mask: pd.Series, code: str) -> pd.Series:
    mask = mask.fillna(False).astype(bool)
    add = pd.Series(code, index=cur.index, dtype=object).where(mask, "")
    both = (cur != "") & (add != "")
    out = cur.copy()
    out = out.mask(mask & (cur == ""), code)
    out = out.mask(both, cur + "|" + code)
    return out


def pattern_oracle(
    df: pd.DataFrame,
    *,
    min_atr_filter: float = 0.0,
    big_body_multiplier: float = 1.5,
    pattern_position_atr_mult: float = 1.5,
    pattern_detector_v2_enabled: bool = False,
    engulfing_same_session_only: bool = True,
) -> pd.DataFrame:
    """Independent expected PatternDetector columns for a dataframe."""
    o, h, l, c = (_numeric(df, x) for x in ("open", "high", "low", "close"))
    atr = _numeric(df, "atr")
    ema_fast = _numeric(df, "ema_fast")

    finite_ohlc = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    )
    ohlc_valid = (
        finite_ohlc
        & (h >= pd.concat([o, c], axis=1).max(axis=1))
        & (l <= pd.concat([o, c], axis=1).min(axis=1))
        & (h >= l)
    ).fillna(False).astype(bool)

    atr_finite = np.isfinite(atr)
    atr_pos = (atr_finite & (atr > 0)).fillna(False).astype(bool)
    atr_zero = (atr_finite & (atr == 0)).fillna(False).astype(bool)
    atr_negative = (atr_finite & (atr < 0)).fillna(False).astype(bool)
    atr_not_ready = ((~atr_finite) | atr_negative).fillna(False).astype(bool)
    if min_atr_filter > 0:
        atr_below_floor = (atr_pos & (atr < min_atr_filter)).fillna(False).astype(bool)
    else:
        atr_below_floor = pd.Series(False, index=df.index, dtype=bool)
    atr_ok = (atr_pos & ~atr_below_floor).fillna(False).astype(bool)
    atr_block = ~atr_ok

    body = (c - o).abs()
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    avg = body.rolling(10, min_periods=1).mean()

    bull = (c > o).fillna(False).astype(bool)
    bear = (c < o).fillna(False).astype(bool)
    pbull = bull.shift(1).fillna(False).astype(bool)
    pbear = bear.shift(1).fillna(False).astype(bool)

    if "datetime" in df.columns and len(df) > 0:
        try:
            days = pd.to_datetime(df["datetime"]).dt.date
            same_session = (days == days.shift(1)).fillna(True).astype(bool)
        except Exception:
            same_session = pd.Series(True, index=df.index, dtype=bool)
    else:
        same_session = pd.Series(True, index=df.index, dtype=bool)

    bull_pin = (bull & (lower >= body * 2) & (upper <= body * 0.75)).fillna(False).astype(bool)
    bear_pin = (bear & (upper >= body * 2) & (lower <= body * 0.75)).fillna(False).astype(bool)
    bull_eng_raw = (
        bull & pbear & (o <= c.shift(1)) & (c >= o.shift(1))
    ).fillna(False).astype(bool)
    bear_eng_raw = (
        bear & pbull & (o >= c.shift(1)) & (c <= o.shift(1))
    ).fillna(False).astype(bool)
    bull_big = (bull & (body >= avg * big_body_multiplier)).fillna(False).astype(bool)
    bear_big = (bear & (body >= avg * big_body_multiplier)).fillna(False).astype(bool)

    if bool(pattern_detector_v2_enabled and engulfing_same_session_only):
        bull_eng = (bull_eng_raw & same_session).fillna(False).astype(bool)
        bear_eng = (bear_eng_raw & same_session).fillna(False).astype(bool)
    else:
        bull_eng, bear_eng = bull_eng_raw, bear_eng_raw

    bull_pre = pd.Series(
        np.select(
            [bull_pin, bull_eng, bull_big],
            ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"],
            default="",
        ),
        index=df.index, dtype=object,
    )
    bear_pre = pd.Series(
        np.select(
            [bear_pin, bear_eng, bear_big],
            ["Bearish Pin Bar", "Bearish Engulfing", "Bearish Big Body"],
            default="",
        ),
        index=df.index, dtype=object,
    )
    bull_geom = pd.Series(
        np.select(
            [bull_pin, bull_eng_raw, bull_big],
            ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"],
            default="",
        ),
        index=df.index, dtype=object,
    )
    bear_geom = pd.Series(
        np.select(
            [bear_pin, bear_eng_raw, bear_big],
            ["Bearish Pin Bar", "Bearish Engulfing", "Bearish Big Body"],
            default="",
        ),
        index=df.index, dtype=object,
    )

    raw_bull = bull_geom.where(ohlc_valid, "")
    raw_bear = bear_geom.where(ohlc_valid, "")
    legacy_bull = bull_pre.where(ohlc_valid, "")
    legacy_bear = bear_pre.where(ohlc_valid, "")
    bull_present = raw_bull != ""
    bear_present = raw_bear != ""

    ema_ready = np.isfinite(ema_fast).fillna(False).astype(bool)
    bull_ext = pd.Series(False, index=df.index, dtype=bool)
    bear_ext = pd.Series(False, index=df.index, dtype=bool)
    if pattern_position_atr_mult > 0:
        max_dist = atr * pattern_position_atr_mult
        bull_ext = (((c - ema_fast) > max_dist) & atr_pos & ema_ready).fillna(False).astype(bool)
        bear_ext = (((ema_fast - c) > max_dist) & atr_pos & ema_ready).fillna(False).astype(bool)
        legacy_bull = legacy_bull.mask(bull_ext, "")
        legacy_bear = legacy_bear.mask(bear_ext, "")

    bull_pos_reject = (bull_present & bull_ext).fillna(False).astype(bool)
    bear_pos_reject = (bear_present & bear_ext).fillna(False).astype(bool)
    bull_atr_reject = (bull_present & ~bull_pos_reject & atr_block).fillna(False).astype(bool)
    bear_atr_reject = (bear_present & ~bear_pos_reject & atr_block).fillna(False).astype(bool)
    legacy_bull = legacy_bull.mask(atr_block, "")
    legacy_bear = legacy_bear.mask(atr_block, "")

    if pattern_detector_v2_enabled and engulfing_same_session_only:
        bull_cross = (bull_present & (bull_pre != bull_geom)).fillna(False).astype(bool)
        bear_cross = (bear_present & (bear_pre != bear_geom)).fillna(False).astype(bool)
    else:
        bull_cross = pd.Series(False, index=df.index, dtype=bool)
        bear_cross = pd.Series(False, index=df.index, dtype=bool)

    def _reasons(geom_label, raw_present, cross, extended):
        geom = geom_label != ""
        invalid = geom & ~ohlc_valid
        cur = pd.Series("", index=df.index, dtype=object)
        cur = _append_reason(cur, invalid, "INVALID_OHLC")
        cur = _append_reason(cur, raw_present & cross, "CROSS_SESSION")
        cur = _append_reason(cur, raw_present & extended, "EMA_EXTENSION")
        if pattern_position_atr_mult > 0:
            cur = _append_reason(cur, raw_present & ~ema_ready, "INSUFFICIENT_HISTORY")
        cur = _append_reason(cur, raw_present & atr_not_ready, "ATR_NOT_READY")
        cur = _append_reason(cur, raw_present & atr_zero, "ATR_ZERO")
        cur = _append_reason(cur, raw_present & atr_below_floor, "ATR_BELOW_FLOOR")
        return cur

    out = pd.DataFrame(index=df.index)
    out["bullish_pattern"] = legacy_bull
    out["bearish_pattern"] = legacy_bear
    out["bullish_pattern_raw"] = raw_bull
    out["bearish_pattern_raw"] = raw_bear
    out["bull_pin_detected"] = (bull_pin & ohlc_valid).astype(bool)
    out["bull_engulfing_detected"] = (bull_eng_raw & ohlc_valid).astype(bool)
    out["bull_big_body_detected"] = (bull_big & ohlc_valid).astype(bool)
    out["bear_pin_detected"] = (bear_pin & ohlc_valid).astype(bool)
    out["bear_engulfing_detected"] = (bear_eng_raw & ohlc_valid).astype(bool)
    out["bear_big_body_detected"] = (bear_big & ohlc_valid).astype(bool)
    out["bullish_pattern_rejection_reason"] = _reasons(bull_geom, bull_present, bull_cross, bull_ext)
    out["bearish_pattern_rejection_reason"] = _reasons(bear_geom, bear_present, bear_cross, bear_ext)
    out["bull_position_cleared"] = bull_pos_reject
    out["bear_position_cleared"] = bear_pos_reject
    out["bull_atr_cleared"] = bull_atr_reject
    out["bear_atr_cleared"] = bear_atr_reject
    out["ohlc_valid"] = ohlc_valid
    out["bullish_pattern_valid"] = (legacy_bull != "").astype(bool)
    out["bearish_pattern_valid"] = (legacy_bear != "").astype(bool)
    return out


def orb_oracle(
    df: pd.DataFrame,
    *,
    timeframe: str = "1min",
    orb_start_time: str = "09:15",
    orb_end_time: str = "09:30",
) -> pd.DataFrame:
    """Independent expected ORB as-of columns for a dataframe."""
    out = pd.DataFrame(index=df.index)
    if df is None or df.empty or "datetime" not in df.columns:
        for c in (
            "orb_high_raw", "orb_low_raw", "orb_available",
            "orb_window_complete", "orb_high", "orb_low", "orb_position",
        ):
            out[c] = pd.Series(dtype=float if c not in ("orb_available", "orb_window_complete") else bool)
        return out

    dt = pd.to_datetime(df["datetime"])
    if dt.dt.tz is None:
        day = dt.dt.normalize()
        times = dt.dt.time
    else:
        dt = dt.dt.tz_convert("Asia/Kolkata")
        day = dt.dt.normalize()
        times = dt.dt.time
    orb_start = parse_hhmm(orb_start_time, "09:15")
    orb_end = parse_hhmm(orb_end_time, "09:30")
    mask = (times > orb_start) & (times <= orb_end)
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")

    high_raw = high.where(mask).groupby(day).transform("max")
    low_raw = low.where(mask).groupby(day).transform("min")
    base_minutes = parse_timeframe(timeframe)
    window_minutes = int(
        (
            pd.Timestamp.combine(pd.Timestamp("2000-01-01").date(), orb_end)
            - pd.Timestamp.combine(pd.Timestamp("2000-01-01").date(), orb_start)
        ).total_seconds()
        // 60
    )
    expected = (
        max(1, int(math.ceil(window_minutes / base_minutes)))
        if window_minutes > 0 and base_minutes > 0
        else 1
    )
    bucket_counts = (
        pd.Series(mask.astype(int), index=df.index).groupby(day).transform("sum")
    )
    complete = (bucket_counts >= expected).fillna(False).astype(bool)
    offset = pd.Timedelta(
        hours=orb_end.hour, minutes=orb_end.minute, seconds=orb_end.second
    )
    end_ts = day + offset
    available = ((dt >= end_ts) & complete).fillna(False).astype(bool)

    orb_high = high_raw.where(available, np.nan)
    orb_low = low_raw.where(available, np.nan)
    rng = (orb_high - orb_low).replace(0.0, np.nan)
    position = ((close - orb_low) / rng).clip(0.0, 1.0)
    out["orb_high_raw"] = high_raw
    out["orb_low_raw"] = low_raw
    out["orb_window_complete"] = complete
    out["orb_available"] = available
    out["orb_high"] = orb_high
    out["orb_low"] = orb_low
    out["orb_position"] = position
    return out


def alignment_oracle(value: Any, direction: int, valid: bool = True) -> str:
    if not valid:
        return "MISSING"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "MISSING"
    if v != v or np.isinf(v):
        return "MISSING"
    if int(v) == int(direction):
        return "ALIGNED"
    if int(v) == -int(direction):
        return "OPPOSITE"
    return "NEUTRAL"


def stage_oracle(
    row: Mapping[str, Any],
    *,
    direction: int = 1,
    stage_early_adx_min: float = 15.0,
    stage_confirmed_adx_min: float = 22.0,
    stage_strong_adx_min: float = 25.0,
    strict_htf_conflict_veto: bool = True,
    early_entries_enabled: bool = False,
    section18_early_entry: bool = True,
) -> Dict[str, Any]:
    """Independent expected stage/executability for a context-only feature row.

    Hard vetoes other than chop are not modeled here; use explicit scenario
    expectations for veto cases.  Models context conflicts, stage thresholds,
    chop cap and early policy semantics.
    """
    def _get(key, default=None):
        v = row.get(key, default)
        if isinstance(v, float) and v != v:
            return default
        return v

    ema_fast = _get("ema_fast")
    ema_slow = _get("ema_slow")
    if ema_fast is None or ema_slow is None:
        exec_align = "MISSING"
    else:
        try:
            ef, es = float(ema_fast), float(ema_slow)
            if ef != ef or es != es:
                exec_align = "MISSING"
            elif (direction > 0 and ef > es) or (direction < 0 and ef < es):
                exec_align = "ALIGNED"
            else:
                exec_align = "MISALIGNED"
        except (TypeError, ValueError):
            exec_align = "MISSING"

    regime_valid = bool(_get("regime_valid", False) is True or str(_get("regime_valid", "")).lower() == "true")
    htf_align = alignment_oracle(_get("htf_trend"), direction)
    htf2_align = alignment_oracle(_get("htf2_trend"), direction)
    regime_align = alignment_oracle(_get("regime_dir"), direction, regime_valid) if regime_valid else "MISSING"
    market_state = str(_get("market_state", "") or "")
    adx_raw = _get("exec_adx")
    try:
        adx = None if adx_raw is None else float(adx_raw)
        if adx is not None and (adx != adx or np.isinf(adx)):
            adx = None
    except (TypeError, ValueError):
        adx = None

    context_reasons = []
    if exec_align == "MISALIGNED":
        context_reasons.append("EXECUTION_MISALIGNMENT")
    if strict_htf_conflict_veto and htf_align == "OPPOSITE":
        context_reasons.append("HTF_CONFLICT")
    if strict_htf_conflict_veto and regime_align == "OPPOSITE":
        context_reasons.append("REGIME_CONFLICT")
    if adx is None:
        context_reasons.append("ADX_MISSING")
    elif adx < stage_early_adx_min:
        context_reasons.append("ADX_BELOW_MIN")

    chop_veto = bool(_get("chop_veto", False))
    reasons = list(context_reasons)
    if context_reasons:
        stage = "REJECTED"
    else:
        regime_confirm = (
            regime_align == "ALIGNED"
            and regime_valid
            and market_state not in ("TRANSITION", "SIDEWAYS")
        )
        htf_confirm = htf_align == "ALIGNED"
        htf2_confirm = htf2_align == "ALIGNED"
        if (
            adx is not None
            and adx >= stage_confirmed_adx_min
            and htf_confirm
            and regime_confirm
        ):
            if adx >= stage_strong_adx_min and htf2_confirm:
                stage = "STRONG"
            else:
                stage = "CONFIRMED"
        elif adx is not None and adx >= stage_early_adx_min:
            stage = "EARLY"
        else:
            stage = "REJECTED"
            reasons.append("ADX_MISSING" if adx is None else "ADX_BELOW_MIN")
        if chop_veto and stage in ("CONFIRMED", "STRONG"):
            stage = "EARLY"

    early_policy = bool(early_entries_enabled and section18_early_entry)
    executable = False
    block_reason = ""
    if context_reasons:
        block_reason = "|".join(dict.fromkeys(context_reasons))
    elif stage == "REJECTED":
        block_reason = "|".join(dict.fromkeys(context_reasons)) or "REJECTED"
    elif stage in ("CONFIRMED", "STRONG"):
        executable = True
    elif stage == "EARLY":
        if early_policy:
            executable = True
        else:
            block_reason = "EARLY_ENTRY_DISABLED"
    # Note: hard vetoes (chop etc.) may make executable False in production;
    # caller scenarios with hard vetoes must assert those explicitly.
    return {
        "stage": stage,
        "executable": executable,
        "block_reason": block_reason,
        "reasons": reasons,
        "execution_alignment": exec_align,
        "htf_alignment": htf_align,
        "regime_alignment": regime_align,
    }


__all__ = [
    "alignment_oracle",
    "orb_oracle",
    "pattern_oracle",
    "stage_oracle",
]
