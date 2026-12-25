"""Session/bar helpers for the backtester (extracted verbatim
from backtester.py)."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np

from trading_engine.models import TimeFrame

_log = logging.getLogger(__name__)


MIN_MTF_STRENGTH = 0.55

_TIMEFRAME_MINUTES = {
    "1min": 1, "2min": 2, "3min": 3, "5min": 5, "10min": 10,
    "15min": 15, "30min": 30, "1h": 60, "4h": 240, "1d": 1440,
}

def _timeframe_minutes(config) -> int:
    tf = getattr(config, "timeframe", None)
    if tf is None:
        return 1
    tf_str = tf.value if hasattr(tf, "value") else str(tf)
    return _TIMEFRAME_MINUTES.get(tf_str, 1)


# Built-in minimum bars per timeframe (keyed by minutes). These are merged with
# the user-configurable ``tf_min_bars`` so TFs not explicitly listed still get a
# sensible floor. Daily (1440) is included for the "1D" key.
_DEFAULT_TF_MIN_BARS = {
    1: 100, 2: 60, 3: 45, 5: 30, 10: 20,
    15: 15, 30: 10, 60: 5, 240: 3, 1440: 2,
}

def _normalize_tf_min_bar_key(key) -> int:
    """Map a tf_min_bars dict key (int minutes or a daily string) to minutes."""
    if isinstance(key, bool):
        return 0
    if isinstance(key, int):
        return int(key)
    s = str(key).strip().lower()
    if s in ("1d", "d1", "daily", "day", "d"):
        return 1440
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return 0

def _tf_min_bars(config, tf_minutes) -> int:
    """Return the minimum bar count required for a timeframe to be meaningful.

    The user's ``tf_min_bars`` overrides built-in defaults; unknown keys are
    ignored. Unlisted timeframes fall back to a per-minute heuristic floor.
    """
    tf_minutes = max(1, int(tf_minutes))
    table = dict(_DEFAULT_TF_MIN_BARS)
    cfg = getattr(config, "tf_min_bars", None) or {}
    if isinstance(cfg, dict):
        for key, val in cfg.items():
            minutes = _normalize_tf_min_bar_key(key)
            if minutes > 0:
                try:
                    table[minutes] = max(1, int(val))
                except (TypeError, ValueError):
                    _log.debug(
                        "[helpers] tf_min_bars: ignoring bad override key=%s val=%s",
                        key, val,
                    )
                    continue
    if tf_minutes in table:
        return int(table[tf_minutes])
    # Fallback heuristic: smaller bars need more samples; never below 2.
    return max(2, 100 // tf_minutes)

def _parse_hhmm(value, default):
    try:
        return datetime.strptime(str(value or default), "%H:%M").time()
    except Exception:
        return datetime.strptime(default, "%H:%M").time()

def _expected_bars_per_session(config, tf_minutes):
    session_open = _parse_hhmm(getattr(config, "session_open_time", "09:15"), "09:15")
    session_close = _parse_hhmm(getattr(config, "session_close_time", "15:30"), "15:30")
    open_min = session_open.hour * 60 + session_open.minute
    close_min = session_close.hour * 60 + session_close.minute
    session_min = max(close_min - open_min, 1)
    if session_min % tf_minutes != 0:
        return None  # only exact divisors produce a reliable expected count
    return session_min // tf_minutes

def _build_eod_exit_mask(dt_arr, n, eod_exit_mode, eod_bars_before_end,
                         tf_minutes, session_open_time, session_close_time,
                         eod_time_obj):
    """Return a boolean mask (length n) marking bars that trigger an EOD exit."""
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    eod_bars_before_end = max(int(eod_bars_before_end), 0)

    if eod_exit_mode == "timestamp_check":
        if eod_time_obj is None:
            return mask
        for i, ts in enumerate(dt_arr):
            try:
                if ts.time() >= eod_time_obj:
                    mask[i] = True
            except Exception:
                pass
        return mask

    if eod_exit_mode == "bar_count":
        expected = _expected_bars_per_session_from_times(
            session_open_time, session_close_time, tf_minutes)
        if expected is None or expected <= 0:
            return mask
        cur_date = None
        pos = 0
        for i, ts in enumerate(dt_arr):
            try:
                d = ts.date()
            except Exception:
                continue
            if d != cur_date:
                cur_date = d
                pos = 0
            if pos == expected - 1 - eod_bars_before_end:
                mask[i] = True
            pos += 1
        return mask

    # bar_close (default): the session's last bar is detected by a date change;
    # the final bar of the dataset is also treated as a session end.
    for i in range(n - 1):
        try:
            if dt_arr[i].date() != dt_arr[i + 1].date():
                exit_i = i - eod_bars_before_end
                if 0 <= exit_i < n:
                    mask[exit_i] = True
        except Exception:
            pass
    exit_i = (n - 1) - eod_bars_before_end
    if 0 <= exit_i < n:
        mask[exit_i] = True
    _log.debug(
        "[eod] exit mask | mode=%s n=%d bars_before_end=%d marked=%d",
        eod_exit_mode, n, eod_bars_before_end, int(mask.sum()),
    )
    return mask

def _expected_bars_per_session_from_times(session_open_time, session_close_time, tf_minutes):
    session_open = _parse_hhmm(session_open_time, "09:15")
    session_close = _parse_hhmm(session_close_time, "15:30")
    open_min = session_open.hour * 60 + session_open.minute
    close_min = session_close.hour * 60 + session_close.minute
    session_min = max(close_min - open_min, 1)
    if session_min % tf_minutes != 0:
        return None
    return session_min // tf_minutes

def _validate_session_bar_counts(dt_arr, expected):
    """Log a warning if the per-session bar count differs from expected by >5%."""
    if expected is None or expected <= 0 or len(dt_arr) == 0:
        return
    counts = []
    cur_date = None
    cur = 0
    for ts in dt_arr:
        try:
            d = ts.date()
        except Exception:
            continue
        if d != cur_date:
            if cur_date is not None:
                counts.append(cur)
            cur_date = d
            cur = 1
        else:
            cur += 1
    if cur_date is not None:
        counts.append(cur)

    if not counts:
        return

    # Ignore the last (possibly partial) session when comparing against a full
    # session's expected count; use the median of prior full sessions.
    prior = counts[:-1] if len(counts) > 1 else counts
    if not prior:
        return
    median = sorted(prior)[len(prior) // 2]
    if median <= 0:
        return
    diff_pct = abs(median - expected) / expected * 100.0
    if diff_pct > 5.0:
        _log.warning(
            "[eod] session bar-count mismatch | median=%d bars/session "
            "expected=%d (%.1f%% off) -- session detection may be wrong",
            median, expected, diff_pct,
        )
        print(f"  [EOD] Session bar-count validation: median={median} bars/session "
              f"vs expected={expected} ({diff_pct:.1f}% off) -- session detection "
              f"may be wrong")
    else:
        _log.debug(
            "[eod] session bar-count ok | median=%d expected=%d (%.1f%% off)",
            median, expected, diff_pct,
        )

