"""WarmupPlanner: warmup/ATR-period/min-bars planning + partial sessions.

Pure helpers extracted from ``EMAStrategy``; they answer "how many bars are
needed before signals are trustworthy" and "how should partial trading
sessions be treated".
"""

from __future__ import annotations

import logging

_log = logging.getLogger(__name__)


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
    def min_bars_required(config) -> int:
        """Minimum bar count the strategy needs to generate signals.

        The exact NAN-GUARD threshold used by ``generate_signals``; the
        optimizer's TF-suitability preflight uses it to skip timeframes the
        available range can only half-warm.
        """
        fast = int(getattr(config, "ema_fast_period", 9) or 9)
        slow = int(getattr(config, "ema_slow_period", 15) or 15)
        atr_period = WarmupPlanner.resolve_atr_period(config)
        warmup_mult = int(getattr(config, "nan_guard_min_warmup_mult", 2) or 2)
        _required = max(fast, slow, atr_period) * warmup_mult
        _log.debug("[warmup] min_bars_required=%d (fast=%d slow=%d atr=%d x%d)",
                   _required, fast, slow, atr_period, warmup_mult)
        return _required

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
