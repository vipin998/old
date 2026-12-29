"""PatternDetector: candle-pattern detection + pattern-clearing filters.

Detects the six core patterns (Pin Bar / Engulfing / Big Body, bull and
bear), then clears patterns that are too extended from the fast EMA or below
the ATR floor - those bars are exhaustion/noise candidates, not entries.

Improvement-plan additions (all additive; legacy labels stay unchanged when
the new flags are off):

* raw pattern labels/flags/rejection reasons are preserved before clearing
  (``preserve_raw_patterns``, ``pattern_diagnostics_enabled``);
* OHLC geometry and ATR validity are guarded explicitly (no negative-wick
  escapes, no NaN/zero-ATR escape);
* rejection counts intersect with raw pattern presence and are counted
  sequentially (extension then ATR), matching improvment.md P0-03;
* ``pattern_detector_v2_enabled`` + ``engulfing_same_session_only`` reject
  cross-session engulfing in the new mode without touching legacy labels.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from trading_engine.utils.guards import (
    get_boolean,
    get_nonnegative_float,
    get_positive_float,
)

_log = logging.getLogger(__name__)


def _append_reason(cur: pd.Series, mask: pd.Series, code: str) -> pd.Series:
    """Append ``code`` (with ``|`` separator) to non-empty reasons in mask."""
    mask = mask.fillna(False).astype(bool)
    add = pd.Series(code, index=cur.index, dtype=object).where(mask, "")
    both = (cur != "") & (add != "")
    out = cur.copy()
    out = out.mask(mask & (cur == ""), code)
    out = out.mask(both, cur + "|" + code)
    return out


class PatternDetector:
    """Candle-pattern detection and pattern-position/ATR-floor clearing."""

    @staticmethod
    def detect(df, config):
        """Add bullish_pattern/bearish_pattern columns (in place) and return df."""
        # ---- Typed config (task 1.2): zero-safe, fail-fast on invalid values.
        _min_atr = get_nonnegative_float(config, "min_atr_filter", 0.0)
        _mult = get_positive_float(config, "big_body_multiplier", 1.5)
        _pat_pos_atr = get_nonnegative_float(
            config, "pattern_position_atr_mult", 1.5
        )
        preserve_raw = get_boolean(config, "preserve_raw_patterns", True)
        diagnostics = get_boolean(config, "pattern_diagnostics_enabled", True)
        detector_v2 = get_boolean(config, "pattern_detector_v2_enabled", False)
        engulf_same_session = get_boolean(
            config, "engulfing_same_session_only", True
        )

        # ---- OHLC geometry guard (task 1.5) --------------------------------
        o = pd.to_numeric(df["open"], errors="coerce")
        h = pd.to_numeric(df["high"], errors="coerce")
        l = pd.to_numeric(df["low"], errors="coerce")
        c = pd.to_numeric(df["close"], errors="coerce")
        finite_ohlc = (
            np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        )
        ohlc_valid = (
            finite_ohlc
            & (h >= np.maximum(o, c))
            & (l <= np.minimum(o, c))
            & (h >= l)
        )
        ohlc_valid = ohlc_valid.fillna(False).astype(bool)

        # ---- ATR validity (task 1.5) ---------------------------------------
        atr_series = pd.to_numeric(df["atr"], errors="coerce")
        atr_finite = np.isfinite(atr_series)
        atr_pos = (atr_finite & (atr_series > 0)).fillna(False).astype(bool)
        atr_zero = (atr_finite & (atr_series == 0)).fillna(False).astype(bool)
        atr_negative = (atr_finite & (atr_series < 0)).fillna(False).astype(bool)
        atr_not_ready = (
            (~atr_finite) | atr_negative
        ).fillna(False).astype(bool)

        if _min_atr > 0:
            atr_below_floor = (
                atr_pos & (atr_series < _min_atr)
            ).fillna(False).astype(bool)
        else:
            atr_below_floor = pd.Series(False, index=df.index, dtype=bool)

        # ATR-valid requires positive finite ATR at/above the optional floor.
        atr_ok = atr_pos & ~atr_below_floor
        atr_block = ~atr_ok

        body = (c - o).abs()
        upper = h - pd.concat([o, c], axis=1).max(axis=1)
        lower = pd.concat([o, c], axis=1).min(axis=1) - l
        # Legacy baseline intentionally includes the current bar; the
        # historical-baseline quality filter lives in pattern_eligibility.py.
        avg = body.rolling(10, min_periods=1).mean()

        bull = (c > o).fillna(False)
        bear = (c < o).fillna(False)
        pbull = bull.shift(1).fillna(False)
        pbear = bear.shift(1).fillna(False)

        # Session ids for cross-session engulfing (task 4.2): bars carry
        # right-labelled IST timestamps; compare calendar dates.
        if "datetime" in df.columns and len(df) > 0:
            try:
                _days = pd.to_datetime(df["datetime"]).dt.date
                same_session = (_days == _days.shift(1)).fillna(True).astype(bool)
            except (TypeError, ValueError):
                same_session = pd.Series(True, index=df.index, dtype=bool)
        else:
            same_session = pd.Series(True, index=df.index, dtype=bool)

        bull_pin = (bull & (lower >= body * 2) & (upper <= body * 0.75)).fillna(False)
        bear_pin = (bear & (upper >= body * 2) & (lower <= body * 0.75)).fillna(False)
        bull_eng_raw = (
            bull & pbear
            & (o <= c.shift(1))
            & (c >= o.shift(1))
        ).fillna(False)
        bear_eng_raw = (
            bear & pbull
            & (o >= c.shift(1))
            & (c <= o.shift(1))
        ).fillna(False)
        bull_big = (bull & (body >= avg * _mult)).fillna(False)
        bear_big = (bear & (body >= avg * _mult)).fillna(False)

        # v2 same-session engulfing restriction (new mode only; legacy output
        # stays byte-identical when v2 is off).
        cross_session_mode = bool(detector_v2 and engulf_same_session)
        if cross_session_mode:
            bull_eng = bull_eng_raw & same_session
            bear_eng = bear_eng_raw & same_session
        else:
            bull_eng = bull_eng_raw
            bear_eng = bear_eng_raw

        # ---- Labels before validity/clearing ------------------------------
        bull_label_pre = pd.Series(
            np.select(
                [bull_pin, bull_eng, bull_big],
                ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"],
                default="",
            ),
            index=df.index,
            dtype=object,
        )
        bear_label_pre = pd.Series(
            np.select(
                [bear_pin, bear_eng, bear_big],
                ["Bearish Pin Bar", "Bearish Engulfing", "Bearish Big Body"],
                default="",
            ),
            index=df.index,
            dtype=object,
        )
        # Geometry labels (ignoring same-session) used for the raw-pattern
        # audit trail and for INVALID_OHLC reason reporting.
        bull_label_geom = pd.Series(
            np.select(
                [bull_pin, bull_eng_raw, bull_big],
                ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"],
                default="",
            ),
            index=df.index,
            dtype=object,
        )
        bear_label_geom = pd.Series(
            np.select(
                [bear_pin, bear_eng_raw, bear_big],
                ["Bearish Pin Bar", "Bearish Engulfing", "Bearish Big Body"],
                default="",
            ),
            index=df.index,
            dtype=object,
        )

        raw_bull = bull_label_geom.where(ohlc_valid, "")
        raw_bear = bear_label_geom.where(ohlc_valid, "")

        # Legacy labels start from the (possibly v2 same-session filtered)
        # detection, gated by OHLC validity. Invalid-OHLC bars never produce
        # an executable pattern label (approved P0-04 fix).
        df["bullish_pattern"] = bull_label_pre.where(ohlc_valid, "")
        df["bearish_pattern"] = bear_label_pre.where(ohlc_valid, "")

        bull_raw_present = raw_bull != ""
        bear_raw_present = raw_bear != ""

        _n_bull = int(bull_raw_present.sum())
        _n_bear = int(bear_raw_present.sum())

        # ---- Extension / position filter ("pattern clearing" #1) ----------
        ema_fast = pd.to_numeric(df["ema_fast"], errors="coerce")
        ema_ready = np.isfinite(ema_fast).fillna(False).astype(bool)
        bull_extended = pd.Series(False, index=df.index, dtype=bool)
        bear_extended = pd.Series(False, index=df.index, dtype=bool)
        if _pat_pos_atr > 0:
            _max_dist = atr_series * _pat_pos_atr
            # ATR-dependent filter only runs where ATR is valid (task 1.5).
            bull_extended = (
                ((c - ema_fast) > _max_dist) & atr_pos & ema_ready
            ).fillna(False).astype(bool)
            bear_extended = (
                ((ema_fast - c) > _max_dist) & atr_pos & ema_ready
            ).fillna(False).astype(bool)
            df.loc[bull_extended, "bullish_pattern"] = ""
            df.loc[bear_extended, "bearish_pattern"] = ""

        bull_pos_reject = (bull_raw_present & bull_extended).fillna(False).astype(bool)
        bear_pos_reject = (bear_raw_present & bear_extended).fillna(False).astype(bool)
        _n_pos_cleared = int(bull_pos_reject.sum() + bear_pos_reject.sum())

        # ---- ATR floor / validity filter ("pattern clearing" #2) ----------
        # Invalid ATR (NaN/inf or <= 0) blocks patterns as well: a pattern
        # cannot be trusted when its ATR is unusable (P0-15).
        bull_atr_reject = (
            bull_raw_present & ~bull_pos_reject & atr_block
        ).fillna(False).astype(bool)
        bear_atr_reject = (
            bear_raw_present & ~bear_pos_reject & atr_block
        ).fillna(False).astype(bool)
        if bool(atr_block.any()):
            df.loc[atr_block, "bullish_pattern"] = ""
            df.loc[atr_block, "bearish_pattern"] = ""
        _n_atr_cleared = int(bull_atr_reject.sum() + bear_atr_reject.sum())

        # ---- Cross-session rejection (v2 mode only) -----------------------
        if cross_session_mode:
            bull_cross_reject = (
                bull_raw_present
                & (bull_label_pre != bull_label_geom)
            ).fillna(False).astype(bool)
            bear_cross_reject = (
                bear_raw_present
                & (bear_label_pre != bear_label_geom)
            ).fillna(False).astype(bool)
        else:
            bull_cross_reject = pd.Series(False, index=df.index, dtype=bool)
            bear_cross_reject = pd.Series(False, index=df.index, dtype=bool)

        # ---- Raw preservation / diagnostics (tasks 1.4 / 1.5) -------------
        if preserve_raw:
            df["bullish_pattern_raw"] = raw_bull
            df["bearish_pattern_raw"] = raw_bear
            df["bull_pin_detected"] = (bull_pin & ohlc_valid).fillna(False).astype(bool)
            df["bull_engulfing_detected"] = (
                bull_eng_raw & ohlc_valid
            ).fillna(False).astype(bool)
            df["bull_big_body_detected"] = (
                bull_big & ohlc_valid
            ).fillna(False).astype(bool)
            df["bear_pin_detected"] = (bear_pin & ohlc_valid).fillna(False).astype(bool)
            df["bear_engulfing_detected"] = (
                bear_eng_raw & ohlc_valid
            ).fillna(False).astype(bool)
            df["bear_big_body_detected"] = (
                bear_big & ohlc_valid
            ).fillna(False).astype(bool)

        if diagnostics:
            def _reasons(geom_label, raw_present, cross_reject, extended):
                geom = geom_label != ""
                invalid = geom & ~ohlc_valid
                cur = pd.Series("", index=df.index, dtype=object)
                cur = _append_reason(cur, invalid, "INVALID_OHLC")
                cur = _append_reason(cur, raw_present & cross_reject, "CROSS_SESSION")
                cur = _append_reason(cur, raw_present & extended, "EMA_EXTENSION")
                if _pat_pos_atr > 0:
                    cur = _append_reason(
                        cur, raw_present & ~ema_ready, "INSUFFICIENT_HISTORY"
                    )
                cur = _append_reason(
                    cur, raw_present & atr_not_ready, "ATR_NOT_READY"
                )
                cur = _append_reason(
                    cur, raw_present & atr_zero, "ATR_ZERO"
                )
                cur = _append_reason(
                    cur, raw_present & atr_below_floor, "ATR_BELOW_FLOOR"
                )
                return cur

            df["bullish_pattern_rejection_reason"] = _reasons(
                bull_label_geom, bull_raw_present, bull_cross_reject,
                bull_extended,
            )
            df["bearish_pattern_rejection_reason"] = _reasons(
                bear_label_geom, bear_raw_present, bear_cross_reject,
                bear_extended,
            )
            df["bull_position_cleared"] = bull_pos_reject
            df["bear_position_cleared"] = bear_pos_reject
            df["bull_atr_cleared"] = bull_atr_reject
            df["bear_atr_cleared"] = bear_atr_reject
            df["ohlc_valid"] = ohlc_valid
            df["bullish_pattern_valid"] = (df["bullish_pattern"] != "").astype(bool)
            df["bearish_pattern_valid"] = (df["bearish_pattern"] != "").astype(bool)

        _log.debug(
            "[patterns] detected bull=%d bear=%d | position-cleared=%d "
            "atr-floor-cleared=%d (atr_floor=%.2f pos_mult=%.2f big_body=%.2f)",
            _n_bull, _n_bear, _n_pos_cleared, _n_atr_cleared,
            _min_atr, _pat_pos_atr, _mult,
        )
        return df
