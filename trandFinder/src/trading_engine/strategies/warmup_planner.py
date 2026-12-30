"""WarmupPlanner: warmup/ATR-period/min-bars planning + partial sessions.

Pure helpers extracted from ``EMAStrategy``; they answer "how many bars are
needed before signals are trustworthy" and "how should partial trading
sessions be treated".
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WarmupResult:
    ok: bool
    available: int
    required: int
    reason: Optional[str] = None


@dataclass(frozen=True)
class WarmupRequirements:
    fast_period: int
    slow_period: int
    atr_period: int
    multiplier: float
    base_bars: int
    crossover_bars: int
    slope_bars: int
    adx_bars: int
    htf_bars: int
    pattern_bars: int
    required_bars: int


def _bar_is_completed_and_valid(bar: Any, now=None) -> bool:
    """Generic single-bar validity check (candle objects or mappings)."""
    if isinstance(bar, dict):
        get = bar.get
    else:
        def get(name, default=None):
            return getattr(bar, name, default)

    if get("is_forming", False):
        return False
    for flag in ("is_closed", "closed"):
        val = get(flag, None)
        if val is not None and not bool(val):
            return False
    for flag in ("is_valid", "valid"):
        val = get(flag, None)
        if val is not None and not bool(val):
            return False
    if get("is_gap", False):
        return False
    ohlc = [get(k, None) for k in ("open", "high", "low", "close")]
    if any(v is not None for v in ohlc):
        for v in ohlc:
            if v is None:
                return False
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(fv):
                return False
        high, low = float(ohlc[1]), float(ohlc[2])
        if high < low:
            return False
    if now is not None:
        ts = get("datetime", None)
        if ts is not None and hasattr(ts, "to_pydatetime"):
            try:
                if ts > now:
                    return False
            except Exception:
                pass
    return True


def check_warmup(bars, required: int, *, now=None,
                 timeframe=None) -> WarmupResult:
    """Count valid, completed bars available as of the replay cursor.

    Counts only rows with finite OHLC (excluding NaN/gapped/forming rows) and,
    when ``now`` is provided, only bars whose close is at/before ``now`` so no
    future candles leak into the warmup decision. ``timeframe`` (e.g. "15min")
    sets the bar-interval formula used for the replay-cursor boundary.
    """
    if required <= 0:
        raise ValueError("required must be positive")
    if bars is None:
        return WarmupResult(False, 0, int(required), "INSUFFICIENT_DATA")

    # DataFrame path (optimizer frames)
    if hasattr(bars, "columns") and hasattr(bars, "empty"):
        import pandas as pd

        df = bars
        if getattr(df, "empty", True):
            return WarmupResult(False, 0, int(required), "INSUFFICIENT_DATA")
        mask = pd.Series(True, index=df.index)

        if "is_forming" in df.columns:
            mask &= ~df["is_forming"].fillna(False).astype(bool)
        if "is_valid" in df.columns:
            mask &= df["is_valid"].fillna(True).astype(bool)
        if "is_gap" in df.columns:
            mask &= ~df["is_gap"].fillna(False).astype(bool)
        # A bar is only valid when its OHLC values are finite and high >= low.
        ohlc = {}
        for col in ("open", "high", "low", "close"):
            if col in df.columns:
                numeric = pd.to_numeric(df[col], errors="coerce")
                ohlc[col] = numeric
                finite = numeric.map(
                    lambda v: bool(pd.notna(v) and math.isfinite(float(v)))
                )
                mask &= finite
        if "high" in ohlc and "low" in ohlc:
            mask &= ohlc["high"] >= ohlc["low"]

        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"], errors="coerce")
            mask &= dt.notna()
            if now is not None:
                now_ts = pd.Timestamp(now)
                if dt.dt.tz is None and now_ts.tzinfo is not None:
                    dt = dt.dt.tz_localize(now_ts.tzinfo)
                elif dt.dt.tz is not None and now_ts.tzinfo is None:
                    dt = dt.dt.tz_convert(dt.dt.tz).dt.tz_localize(None)
                # Bars are complete only once their closing minute has ended.
                # Higher-TF frames are resampled label="right" (bucket end),
                # 1min bars are labelled by bucket start; both close at
                # label + 1 minute (matches identify_forming_bars).
                mask &= (dt + pd.Timedelta(minutes=1)) <= now_ts

        count = int(mask.sum())
        ok = count >= int(required)
        return WarmupResult(ok, count, int(required), None if ok else "INSUFFICIENT_DATA")

    # Generic iterable of candle objects/mappings
    count = 0
    try:
        for bar in bars:
            if _bar_is_completed_and_valid(bar, now=now):
                count += 1
    except TypeError:
        count = 0
    ok = count >= int(required)
    return WarmupResult(ok, count, int(required), None if ok else "INSUFFICIENT_DATA")


class WarmupPlanner:
    """Warmup/ATR-period/min-bars planning and partial-session handling."""

    @staticmethod
    def compute_warmup_bars(config, fast_period, slow_period, atr_period):
        if not bool(getattr(config, "warmup_enforcement_enabled", True)):
            _log.debug("[warmup] enforcement disabled - warmup_bars=0")
            return 0

        ema_warmup = max(fast_period, slow_period) * float(getattr(config, "warmup_ema_mult", 2.0))
        atr_warmup = atr_period * float(getattr(config, "warmup_atr_mult", 1.5))

        max_period = max(fast_period, slow_period, atr_period)
        global_warmup = max_period * float(getattr(config, "warmup_multiplier", 2.0))

        min_bars = int(getattr(config, "min_warmup_bars", 10))

        warmup = int(max(ema_warmup, atr_warmup, global_warmup, min_bars))
        _log.debug("[warmup] warmup_bars=%d (fast=%d slow=%d atr=%d | "
                   "ema=%.0f atr=%.0f global=%.0f min=%d)",
                   warmup, fast_period, slow_period, atr_period,
                   ema_warmup, atr_warmup, global_warmup, min_bars)
        return warmup

    @staticmethod
    def resolve_atr_period(config) -> int:
        override = getattr(config, "atr_period_override", None)
        if override is not None:
            _log.debug("[warmup] atr_period override: %s", override)
            return max(1, int(override))

        use_tw = bool(getattr(config, "atr_use_time_window", True))
        if not use_tw:
            _period = max(1, int(getattr(config, "atr_period", 14) or 14))
            _log.debug("[warmup] atr_period fixed: %d (time-window off)", _period)
            return _period

        tw_minutes = int(getattr(config, "atr_time_window_minutes", 60) or 60)
        tf_value = getattr(config, "timeframe", None)
        if tf_value is None:
            _period = max(1, int(getattr(config, "atr_period", 14) or 14))
            _log.debug("[warmup] atr_period fixed: %d (no timeframe)", _period)
            return _period

        tf_str = tf_value.value if hasattr(tf_value, "value") else str(tf_value)
        _TF_TO_MINUTES = {
            "1min": 1, "2min": 2, "3min": 3, "5min": 5,
            "10min": 10, "15min": 15, "30min": 30,
            "1h": 60, "4h": 240, "1d": 1440,
        }
        tf_min = _TF_TO_MINUTES.get(tf_str)
        if tf_min is None:
            _period = max(1, int(getattr(config, "atr_period", 14) or 14))
            _log.debug("[warmup] atr_period fixed: %d (unknown tf %s)", _period, tf_str)
            return _period

        _period = max(1, int(round(tw_minutes / tf_min)))
        _log.debug("[warmup] atr_period=%d (window=%dm / tf=%s=%dm)",
                   _period, tw_minutes, tf_str, tf_min)
        return _period

    @staticmethod
    def compute_warmup_requirements(config) -> WarmupRequirements:
        """Centralized warmup requirements for a config/timeframe.

        base = max(ema_fast, ema_slow, atr_period) * warmup_multiplier (the
        documented NAN-GUARD floor, e.g. 15 * 2 = 30), then every dependent
        lookback is folded in via max(): crossover confirmation, slope /
        acceleration window, ADX smoothing when regime detection is active,
        HTF context lag, and pattern/breakout windows.
        """
        fast = max(1, int(getattr(config, "ema_fast_period", 9) or 9))
        slow = max(1, int(getattr(config, "ema_slow_period", 15) or 15))
        atr_period = WarmupPlanner.resolve_atr_period(config)
        # Central base multiplier: the documented warmup_multiplier, but
        # never weaker than the strategy's NAN-GUARD multiplier (both are 2
        # by default) so preflight can never pass a frame generate_signals
        # will reject.
        mults = []
        for attr in ("warmup_multiplier", "nan_guard_min_warmup_mult"):
            try:
                value = float(getattr(config, attr, 2) or 2)
            except (TypeError, ValueError):
                value = 2.0
            if math.isfinite(value) and value > 0:
                mults.append(value)
        multiplier = max(mults) if mults else 2.0
        base = int(math.ceil(max(fast, slow, atr_period) * multiplier))

        crossover = slow + 1
        try:
            candle_lb = int(getattr(config, "crossover_candle_lookback_bars", 0) or 0)
        except (TypeError, ValueError):
            candle_lb = 0
        crossover += max(0, candle_lb)

        try:
            min_trend = int(getattr(config, "min_trend_bars", 1) or 1)
            slope_accel = int(getattr(config, "slope_acceleration_lookback", 0) or 0)
            breakout_lb = int(getattr(config, "breakout_lookback_bars", 0) or 0)
            fractal_lb = int(getattr(config, "breakout_fractal_lookback", 0) or 0)
            pullback_lb = int(getattr(config, "pullback_min_trend_bars", 0) or 0)
            swing_lb = int(getattr(config, "swing_lookback", 0) or 0)
            big_body_lb = int(getattr(config, "big_body_lookback", 0) or 0)
        except (TypeError, ValueError):
            min_trend, slope_accel, breakout_lb, fractal_lb = 1, 0, 0, 0
            pullback_lb, swing_lb, big_body_lb = 0, 0, 0
        slope_bars = max(1, min_trend + max(0, slope_accel) + 1, pullback_lb + 1)

        adx_bars = 0
        if bool(getattr(config, "regime_detection_enabled", False)) or bool(
            getattr(config, "pattern_quality_filters_enabled", False)
        ):
            try:
                adx_period = max(
                    int(getattr(config, "regime_adx_period", 14) or 14),
                    int(getattr(config, "regime_exec_adx_period", 14) or 14),
                )
                adx_mult = float(getattr(config, "warmup_adx_mult", 5.0) or 5.0)
                adx_bars = max(adx_period + 2, int(round(adx_period * adx_mult)))
            except (TypeError, ValueError):
                adx_bars = 0

        htf_bars = 0
        if bool(getattr(config, "require_htf_alignment", False)):
            try:
                htf_bars = max(1, int(getattr(config, "htf_lag_bars", 1) or 1))
            except (TypeError, ValueError):
                htf_bars = 1
            try:
                htf_bars += max(1, int(getattr(config, "mtf_strength_lookback_bars", 1) or 1))
            except (TypeError, ValueError):
                pass

        pattern_bars = max(
            1,
            breakout_lb + max(0, fractal_lb) + 1,
            swing_lb + 1,
            big_body_lb + 1,
        )

        required = max(
            base, crossover, slope_bars, adx_bars, htf_bars, pattern_bars, 1
        )
        _log.debug(
            "[warmup] requirements | fast=%d slow=%d atr=%d x%.2f base=%d "
            "crossover=%d slope=%d adx=%d htf=%d pattern=%d -> %d",
            fast, slow, atr_period, multiplier, base, crossover, slope_bars,
            adx_bars, htf_bars, pattern_bars, required,
        )
        return WarmupRequirements(
            fast_period=fast,
            slow_period=slow,
            atr_period=atr_period,
            multiplier=multiplier,
            base_bars=base,
            crossover_bars=crossover,
            slope_bars=slope_bars,
            adx_bars=adx_bars,
            htf_bars=htf_bars,
            pattern_bars=pattern_bars,
            required_bars=required,
        )

    @staticmethod
    def min_bars_required(config) -> int:
        """Minimum bar count the strategy needs to generate signals.

        The exact NAN-GUARD threshold used by ``generate_signals``; the
        optimizer's TF-suitability preflight uses it to skip timeframes the
        available range can only half-warm.
        """
        req = WarmupPlanner.compute_warmup_requirements(config)
        _log.debug(
            "[warmup] min_bars_required=%d (fast=%d slow=%d atr=%d x%.1f)",
            req.required_bars, req.fast_period, req.slow_period,
            req.atr_period, req.multiplier,
        )
        return req.required_bars

    @staticmethod
    def check_warmup(bars, config, *, now=None) -> WarmupResult:
        """Check a frame against the centralized requirements for config."""
        required = WarmupPlanner.min_bars_required(config)
        timeframe = getattr(config, "timeframe", None)
        return check_warmup(bars, required, now=now, timeframe=timeframe)

    @staticmethod
    def apply_partial_session_handling(df, config):
        """Detect partial trading sessions and apply the configured handling.

        Returns df with an ``is_partial_session`` column and the original
        composition summary stored in ``df.attrs["_partial_session_summary"]``.
        ``trim`` drops partial days; ``include``/``warn_only`` keep them (signal
        suppression is applied later by the caller for ``include``).
        """
        from trading_engine.utils.timezone import mark_partial_sessions

        handling = str(getattr(config, "partial_session_handling", "trim") or "trim")
        live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
        _log.debug("[warmup] partial-session handling=%s live=%s bars=%d",
                   handling, live_mode, len(df))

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
            _log.debug("[warmup] live mode: partial-session trimming bypassed")
            return df

        df = mark_partial_sessions(df, config)
        orig_summary = dict(df.attrs.get("_partial_session_summary", {}))
        orig_summary["handling"] = handling

        if handling == "trim":
            partial_mask = df["is_partial_session"].astype(bool)
            trimmed = int(partial_mask.sum())
            _log.debug("[warmup] partial-session trim: %d partial bars detected", trimmed)
            if trimmed > 0:
                remaining = df[~partial_mask]
                if remaining.empty:
                    # No full day available to trim to (e.g. single-day range).
                    # Fall back to warn_only instead of returning empty data.
                    orig_summary["handling"] = "warn_only"
                    _log.warning("[warmup] no full day available to trim to - "
                                 "falling back to warn_only")
                else:
                    df = remaining.reset_index(drop=True)
                    df = mark_partial_sessions(df, config)
                    orig_summary["trimmed_bars"] = trimmed
                    orig_summary["total_bars"] = len(df)
                    _log.debug("[warmup] partial-session trim: dropped %d bars, "
                               "%d remaining", trimmed, len(df))

        df.attrs["_partial_session_summary"] = orig_summary
        return df
