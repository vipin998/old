"""
IST (India Standard Time) timezone handling module.

Provides a single source of truth for all IST time constants, epoch detection,
session boundary marking, and holiday calendar integration. All internal
timestamps should flow through this module to ensure consistent UTC+05:30
handling without pytz historical-DST edge cases.

Usage:
    from trading_engine.utils.timezone import (
        IST, IST_OFFSET, SESSION_OPEN, SESSION_CLOSE, EOD_TIME, OPENING_BELL_END,
        to_ist_timestamp, detect_epoch_type, add_session_boundary_markers,
        is_market_open, load_nse_holidays, is_nse_holiday,
    )
"""

import numpy as np
import os
import pandas as pd
from datetime import datetime, date, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Core IST timezone constants
# ---------------------------------------------------------------------------

IST_OFFSET = timedelta(hours=5, minutes=30)
IST = timezone(IST_OFFSET)

IST_TZ_NAME = "Asia/Kolkata"

# ---------------------------------------------------------------------------
# NSE trading session times (IST)
# ---------------------------------------------------------------------------

SESSION_OPEN = time(9, 15, 0)
SESSION_CLOSE = time(15, 30, 0)
EOD_TIME = time(15, 20, 0)
OPENING_BELL_END = time(9, 30, 0)

SESSION_START_HOUR = 9
SESSION_START_MINUTE = 15
SESSION_END_HOUR = 15
SESSION_END_MINUTE = 30

# ---------------------------------------------------------------------------
# Weekend days
# ---------------------------------------------------------------------------

WEEKEND_DAYS = {5, 6}  # Saturday=5, Sunday=6 (Python weekday: Monday=0)

# Special trading sessions (e.g. Muhurat trading) keyed by "YYYY-MM-DD".
# Value: (open time, close time, label). A special session overrides both
# weekend and holiday classification for that date.
SPECIAL_TRADING_DAYS: Dict[str, Tuple[time, time, str]] = {}


# ===========================================================================
# Timestamp conversion
# ===========================================================================

def to_ist_timestamp(ts: Any) -> pd.Timestamp:
    """Convert various timestamp formats to a consistent IST tz-aware pd.Timestamp.

    Handles:
    - pd.Timestamp (naive or tz-aware): localizes or converts to IST.
    - int / float: Unix epoch — uses epoch autodetection if enabled.
    - datetime.datetime: converts to IST-aware pd.Timestamp.
    - str: parses with pandas, assumes IST if naive.

    Returns a pd.Timestamp with tz=IST (UTC+05:30 fixed-offset, no DST).
    """
    if isinstance(ts, pd.Timestamp):
        if ts.tz is None:
            return ts.tz_localize(IST)
        return ts.tz_convert(IST)

    if isinstance(ts, (int, float, np.integer, np.floating)):
        return _epoch_to_ist(ts)

    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return pd.Timestamp(ts).tz_localize(IST)
        return pd.Timestamp(ts).tz_convert(IST)

    if isinstance(ts, str):
        parsed = pd.to_datetime(ts)
        if isinstance(parsed, pd.Timestamp):
            if parsed.tz is None:
                return parsed.tz_localize(IST)
            return parsed.tz_convert(IST)
        # Series fallback
        ts_obj = pd.Timestamp(ts)
        if ts_obj.tz is None:
            return ts_obj.tz_localize(IST)
        return ts_obj.tz_convert(IST)

    raise TypeError(f"Cannot convert type {type(ts).__name__} to IST timestamp: {ts!r}")


def to_ist_datetime(dt: Any) -> datetime:
    """Convert to IST-aware datetime.datetime."""
    ts = to_ist_timestamp(dt)
    return ts.to_pydatetime()


# ===========================================================================
# Epoch autodetection
# ===========================================================================

def detect_epoch_type(timestamps: pd.Series, autodetect: bool = True) -> bool:
    """Detect if epoch values are UTC or IST-based.

    Returns True if the epoch is UTC (needs +5:30 adjustment).
    Returns False if the epoch is already IST (no adjustment needed).

    Heuristic: interpret the epoch directly (without utc=True).
    If the resulting hour is within NSE trading hours (09:00-16:00),
    the API returned IST-named epochs. Otherwise the epoch is UTC-based.

    Example:
        UTC epoch 1705283100 → direct = 2024-01-15 03:45:00 → hour=3 → is_utc=True
        IST epoch 1705302900 → direct = 2024-01-15 09:15:00 → hour=9 → is_utc=False
    """
    if not autodetect:
        return True

    if timestamps is None or len(timestamps) == 0:
        return True

    first_val = timestamps.iloc[0]
    if not isinstance(first_val, (int, float, np.integer, np.floating)):
        return True

    try:
        as_direct = pd.to_datetime(first_val, unit="s")
        direct_hour = as_direct.hour

        if 9 <= direct_hour <= 16:
            return False

        return True
    except Exception:
        return True


def _epoch_to_ist(epoch_val: Union[int, float], is_utc: bool = True) -> pd.Timestamp:
    """Convert epoch to IST-aware pd.Timestamp.

    Args:
        epoch_val: Unix epoch seconds.
        is_utc: If True, epoch is UTC-based. If False, epoch is already IST-based.
    """
    if is_utc:
        ts = pd.to_datetime(epoch_val, unit="s", utc=True)
        ts_ist = ts.tz_convert(IST_TZ_NAME)
        return ts_ist.tz_convert(IST)
    else:
        ts = pd.to_datetime(epoch_val, unit="s")
        return ts.tz_localize(IST)


def convert_epoch_series(timestamps: pd.Series, autodetect: bool = True) -> pd.DatetimeIndex:
    """Convert a Series of epoch values to IST tz-aware DatetimeIndex.

    If autodetect is True, first determines if epoch is UTC or IST-based,
    then converts accordingly.
    """
    is_utc = detect_epoch_type(timestamps, autodetect)

    if is_utc:
        dt = pd.to_datetime(timestamps, unit="s", utc=True)
        dt_ist = dt.tz_convert(IST_TZ_NAME)
        return dt_ist.tz_convert(IST)
    else:
        dt = pd.to_datetime(timestamps, unit="s")
        return dt.tz_localize(IST)


# ===========================================================================
# Session boundary markers
# ===========================================================================

def add_session_boundary_markers(df: pd.DataFrame,
                                  datetime_col: str = "datetime") -> pd.DataFrame:
    """Add is_session_start and is_session_end boolean columns.

    - is_session_start: True for the first bar of each trading session.
    - is_session_end: True for the last bar before a date gap or session end.

    These markers allow EOD logic and opening-bell filters to operate on
    explicit boolean columns rather than string/fragile time comparisons.
    """
    df = df.copy()

    if datetime_col not in df.columns or df.empty:
        df["is_session_start"] = False
        df["is_session_end"] = False
        return df

    dti = pd.to_datetime(df[datetime_col])
    dates = dti.dt.date

    df["is_session_start"] = dates != dates.shift(1)
    first_idx = df.index[0]
    df.at[first_idx, "is_session_start"] = True

    df["_date"] = dates
    df["_rownum"] = range(len(df))
    last_rows = df.groupby("_date", sort=False)["_rownum"].transform("max")
    df["is_session_end"] = df["_rownum"] == last_rows
    df = df.drop(columns=["_date", "_rownum"])

    if hasattr(df[datetime_col].dtype, 'tz') and df[datetime_col].dtype.tz is None:
        eod_mask = dti.dt.time >= EOD_TIME
        df.loc[eod_mask & ~df["is_session_end"], "is_session_end"] = True

    df["is_session_start"] = df["is_session_start"].fillna(False).astype(bool)
    df["is_session_end"] = df["is_session_end"].fillna(False).astype(bool)

    return df


# ===========================================================================
# Partial session detection
# ===========================================================================

def parse_session_time(value: str, default: str = "09:15") -> time:
    """Parse a HH:MM string into a datetime.time, falling back to ``default``."""
    try:
        return datetime.strptime(str(value or default), "%H:%M").time()
    except Exception:
        return datetime.strptime(default, "%H:%M").time()


def _empty_partial_session_summary() -> dict:
    return {
        "handling": None,
        "total_days": 0,
        "full_days": 0,
        "partial_days": 0,
        "partial_first_day": False,
        "partial_last_day": False,
        "partial_pct": 0.0,
        "total_bars": 0,
        "trimmed_bars": 0,
        "first_date": None,
        "last_date": None,
    }


def mark_partial_sessions(df: pd.DataFrame,
                          config=None,
                          datetime_col: str = "datetime",
                          margin_minutes: int = 5) -> pd.DataFrame:
    """Mark bars belonging to a partial trading session.

    The first day is classified partial when its first bar starts after
    ``session_open + margin`` (late open); the last day is classified partial
    when its last bar ends before ``session_close - margin`` (early close).
    This detects backtest ranges that begin mid-session (partial first day) or
    end mid-session (partial last day), where session-context indicators (VWAP,
    session VAH/VAL, ORB range) and seeded rolling calculations (ATR) are
    computed on incomplete data.

    Adds an ``is_partial_session`` boolean column and stores a summary dict in
    ``df.attrs["_partial_session_summary"]``.
    """
    df = df.copy()

    if datetime_col not in df.columns or df.empty:
        df["is_partial_session"] = False
        df.attrs["_partial_session_summary"] = _empty_partial_session_summary()
        return df

    session_open = getattr(config, "session_open_time", "09:15") if config is not None else "09:15"
    session_close = getattr(config, "session_close_time", "15:30") if config is not None else "15:30"
    if config is not None:
        margin_minutes = int(getattr(config, "partial_session_margin_minutes", margin_minutes) or margin_minutes)
    margin_minutes = max(0, int(margin_minutes))

    open_t = parse_session_time(session_open, "09:15")
    close_t = parse_session_time(session_close, "15:30")
    open_min = open_t.hour * 60 + open_t.minute
    close_min = close_t.hour * 60 + close_t.minute
    start_limit = open_min + margin_minutes
    end_limit = close_min - margin_minutes

    dti = pd.to_datetime(df[datetime_col])
    dates = dti.dt.date
    minute_of_day = dti.dt.hour * 60 + dti.dt.minute

    _tmp = pd.DataFrame({"date": dates.values, "minute": minute_of_day.values}, index=df.index)
    agg = _tmp.groupby("date", sort=False)["minute"].agg(["min", "max"])
    first_min = agg["min"]
    last_min = agg["max"]

    unique_dates = sorted(agg.index.tolist())
    partial_dates = set()
    partial_first_day = False
    partial_last_day = False

    if unique_dates:
        first = unique_dates[0]
        last = unique_dates[-1]
        partial_first_day = bool(first_min.loc[first] > start_limit)
        partial_last_day = bool(last_min.loc[last] < end_limit)
        if partial_first_day:
            partial_dates.add(first)
        if partial_last_day:
            partial_dates.add(last)

    is_partial = _tmp["date"].isin(partial_dates)
    df["is_partial_session"] = is_partial.fillna(False).astype(bool)

    partial_days = len(partial_dates)
    full_days = len(unique_dates) - partial_days

    summary = {
        "handling": None,
        "total_days": len(unique_dates),
        "full_days": full_days,
        "partial_days": partial_days,
        "partial_first_day": partial_first_day,
        "partial_last_day": partial_last_day,
        "partial_pct": (partial_days / len(unique_dates) * 100.0) if unique_dates else 0.0,
        "total_bars": len(df),
        "trimmed_bars": 0,
        "first_date": unique_dates[0] if unique_dates else None,
        "last_date": unique_dates[-1] if unique_dates else None,
    }
    df.attrs["_partial_session_summary"] = summary

    return df


# ===========================================================================
# Market hours check
# ===========================================================================

def is_market_open(dt: Optional[datetime] = None) -> bool:
    """Check if NSE is currently open (weekday + 09:15-15:30 IST).

    Args:
        dt: datetime to check. If None, uses current IST time.
    """
    if dt is None:
        now_utc = datetime.now(timezone.utc)
        now_ist = now_utc.astimezone(IST)
    else:
        if dt.tzinfo is None:
            now_ist = dt.replace(tzinfo=IST)
        else:
            now_ist = dt.astimezone(IST)

    if now_ist.weekday() in WEEKEND_DAYS:
        return False

    current_time = now_ist.time()
    return SESSION_OPEN <= current_time < SESSION_CLOSE


def time_until_close(dt: Optional[datetime] = None) -> float:
    """Return seconds until market close (15:30 IST)."""
    if dt is None:
        now_utc = datetime.now(timezone.utc)
        now_ist = now_utc.astimezone(IST)
    else:
        if dt.tzinfo is None:
            now_ist = dt.replace(tzinfo=IST)
        else:
            now_ist = dt.astimezone(IST)

    close = now_ist.replace(hour=SESSION_END_HOUR, minute=SESSION_END_MINUTE,
                            second=0, microsecond=0)
    delta = (close - now_ist).total_seconds()
    return max(0.0, delta)


def ist_now() -> datetime:
    """Return current datetime in IST timezone."""
    return datetime.now(timezone.utc).astimezone(IST)


def ist_today() -> date:
    """Return today's date in IST timezone."""
    return ist_now().date()


# ===========================================================================
# NSE Holiday calendar
# ===========================================================================

_nse_holidays_cache: Optional[List[date]] = None
_nse_holidays_path_cache: Optional[str] = None
_nse_holiday_map_cache: Optional[Dict[date, str]] = None
_nse_holiday_map_path_cache: Optional[str] = None


def load_nse_holidays(holidays_path: Optional[str] = None) -> List[date]:
    """Load NSE holiday list from CSV file.

    CSV format: one column 'date' with YYYY-MM-DD format, or a column
    named 'Date', 'trading_date', or 'holiday_date'.

    Caches the result to avoid repeated file I/O.
    """
    global _nse_holidays_cache, _nse_holidays_path_cache

    if holidays_path is None:
        holidays_path = os.path.join("config", "nse_holidays.csv")

    if _nse_holidays_cache is not None and _nse_holidays_path_cache == holidays_path:
        return _nse_holidays_cache

    if not os.path.isfile(holidays_path):
        _nse_holidays_cache = []
        _nse_holidays_path_cache = holidays_path
        return _nse_holidays_cache

    try:
        from ..storage.file_io import cached_csv
        df = cached_csv(holidays_path)
        date_col = None
        for candidate in ["date", "Date", "trading_date", "holiday_date", "holiday"]:
            if candidate in df.columns:
                date_col = candidate
                break

        if date_col is None:
            date_col = df.columns[0]

        dates = pd.to_datetime(df[date_col], errors="coerce").dt.date.dropna()
        _nse_holidays_cache = sorted(set(dates.tolist()))
        _nse_holidays_path_cache = holidays_path

        if _nse_holidays_cache:
            print(f"  [HOLIDAYS] Loaded {len(_nse_holidays_cache)} NSE holidays from {holidays_path}")

        return _nse_holidays_cache

    except Exception as e:
        print(f"  [HOLIDAYS] Failed to load NSE holidays from {holidays_path}: {e}")
        _nse_holidays_cache = []
        _nse_holidays_path_cache = holidays_path
        return _nse_holidays_cache


def is_nse_holiday(check_date: Union[date, datetime, str],
                   holidays_path: Optional[str] = None) -> bool:
    """Check if a given date is an NSE holiday or weekend.

    Args:
        check_date: date, datetime, or YYYY-MM-DD string to check.
        holidays_path: Optional path to holiday CSV.
    """
    if isinstance(check_date, str):
        check_date = date.fromisoformat(check_date)
    elif isinstance(check_date, datetime):
        check_date = check_date.date()

    if check_date.weekday() in WEEKEND_DAYS:
        return True

    holidays = load_nse_holidays(holidays_path)
    return check_date in holidays


def load_nse_holiday_map(holidays_path: Optional[str] = None) -> Dict[date, str]:
    """Load {date: holiday_name} mapping from the holiday CSV."""
    global _nse_holiday_map_cache, _nse_holiday_map_path_cache

    if holidays_path is None:
        holidays_path = os.path.join("config", "nse_holidays.csv")

    if _nse_holiday_map_cache is not None and _nse_holiday_map_path_cache == holidays_path:
        return _nse_holiday_map_cache

    if not os.path.isfile(holidays_path):
        _nse_holiday_map_cache = {}
        _nse_holiday_map_path_cache = holidays_path
        return _nse_holiday_map_cache

    try:
        from ..storage.file_io import cached_csv
        df = cached_csv(holidays_path)
        date_col = None
        for candidate in ["date", "Date", "trading_date", "holiday_date"]:
            if candidate in df.columns:
                date_col = candidate
                break
        if date_col is None:
            date_col = df.columns[0]

        name_col = None
        for candidate in ["holiday", "name", "holiday_name", "description", "remarks"]:
            if candidate in df.columns:
                name_col = candidate
                break

        dates = pd.to_datetime(df[date_col], errors="coerce").dt.date
        result = {}
        if name_col is not None:
            names = df[name_col].astype(str)
            for d, n in zip(dates, names):
                if pd.isna(d):
                    continue
                result[d] = str(n)
        else:
            for d in dates:
                if pd.isna(d):
                    continue
                result[d] = ""
        _nse_holiday_map_cache = result
        _nse_holiday_map_path_cache = holidays_path
        return _nse_holiday_map_cache
    except Exception as e:
        print(f"  [HOLIDAYS] Failed to load holiday map from {holidays_path}: {e}")
        _nse_holiday_map_cache = {}
        _nse_holiday_map_path_cache = holidays_path
        return _nse_holiday_map_cache


def is_trading_day(check_date: Union[date, datetime, str],
                   holidays_path: Optional[str] = None) -> bool:
    """True if the date is a trading day (weekday, not a holiday, or a special
    session that overrides weekends/holidays)."""
    if isinstance(check_date, str):
        check_date = date.fromisoformat(check_date)
    elif isinstance(check_date, datetime):
        check_date = check_date.date()

    if check_date.isoformat() in SPECIAL_TRADING_DAYS:
        return True
    if check_date.weekday() in WEEKEND_DAYS:
        return False
    holidays = load_nse_holidays(holidays_path)
    return check_date not in holidays


def get_special_session(check_date: Union[date, datetime, str]) -> Optional[Tuple[time, time, str]]:
    """Return the special (open, close, label) for the date, or None."""
    if isinstance(check_date, datetime):
        check_date = check_date.date()
    key = check_date.isoformat() if isinstance(check_date, date) else str(check_date)
    return SPECIAL_TRADING_DAYS.get(key)


def trading_days_in_range(from_date: Union[date, str],
                          to_date: Union[date, str],
                          holidays_path: Optional[str] = None) -> List[date]:
    """Return the list of trading days between from_date and to_date (inclusive)."""
    if isinstance(from_date, str):
        from_date = date.fromisoformat(from_date)
    if isinstance(to_date, str):
        to_date = date.fromisoformat(to_date)

    days: List[date] = []
    cur = from_date
    while cur <= to_date:
        if is_trading_day(cur, holidays_path):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def holiday_calendar_stale(holidays_path: str, warn_days: int = 30) -> Optional[str]:
    """Return a warning message if the holiday calendar is missing or stale,
    otherwise None."""
    if not os.path.isfile(holidays_path):
        return f"Holiday calendar file missing: {holidays_path}"
    try:
        mtime = datetime.fromtimestamp(os.path.getmtime(holidays_path))
        age_days = (datetime.now() - mtime).days
        if age_days > warn_days:
            return f"Holiday calendar is {age_days} days old (warn threshold {warn_days} days)"
    except Exception as e:
        return f"Could not stat holiday calendar: {e}"
    return None


def should_skip_data_fetch(from_date: Union[date, str],
                           to_date: Union[date, str],
                           holidays_path: Optional[str] = None) -> bool:
    """Return True if ALL dates in the range are non-trading days.

    Used to skip API calls during known market closures.
    """
    if isinstance(from_date, str):
        from_date = date.fromisoformat(from_date)
    if isinstance(to_date, str):
        to_date = date.fromisoformat(to_date)

    cur = from_date
    while cur <= to_date:
        if is_trading_day(cur, holidays_path):
            return False
        cur += timedelta(days=1)

    return True


def _clear_holiday_cache():
    """Clear the holiday calendar cache (useful for testing)."""
    global _nse_holidays_cache, _nse_holidays_path_cache
    global _nse_holiday_map_cache, _nse_holiday_map_path_cache
    _nse_holidays_cache = None
    _nse_holidays_path_cache = None
    _nse_holiday_map_cache = None
    _nse_holiday_map_path_cache = None
    try:
        from ..storage.file_io import clear_cache
        clear_cache()
    except Exception:
        pass
