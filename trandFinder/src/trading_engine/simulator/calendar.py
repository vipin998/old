"""IST session calendar and right-labelled timestamp helpers.

The production engine's canonical convention is right-labelled IST bars
(``candles/multi_timeframe.py::bucket_label``): a bar's ``datetime`` is the
bucket END/completion time.  The simulator uses the same convention.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any, Iterable, List, Optional, Sequence

import pandas as pd

IST = "Asia/Kolkata"

TIMEFRAME_MINUTES = {
    "1min": 1,
    "2min": 2,
    "3min": 3,
    "5min": 5,
    "10min": 10,
    "15min": 15,
    "30min": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def parse_timeframe(value: Any) -> int:
    """Return timeframe length in minutes from a TimeFrame/string."""
    if value is None:
        return 1
    if hasattr(value, "value"):
        value = value.value
    text = str(value).strip().lower()
    if text in TIMEFRAME_MINUTES:
        return TIMEFRAME_MINUTES[text]
    try:
        if text.endswith("min"):
            return max(1, int(float(text[:-3])))
        if text.endswith("m"):
            return max(1, int(float(text[:-1])))
        if text.endswith("h"):
            return max(1, int(float(text[:-1]) * 60))
        if text.endswith("d"):
            return max(1, int(float(text[:-1]) * 1440))
        return max(1, int(float(text)))
    except (TypeError, ValueError):
        return 1


def parse_hhmm(value: Any, default: str = "09:15") -> time:
    """Parse ``HH:MM`` / timestamp into :class:`datetime.time`."""
    text = str(value or default).strip()
    try:
        return pd.Timestamp(text).time()
    except Exception:
        return pd.Timestamp(default).time()


def to_ist(value: Any) -> pd.Timestamp:
    """Coerce a value to an IST-aware :class:`pandas.Timestamp`."""
    ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {value!r}")
    if ts.tzinfo is None:
        return ts.tz_localize(IST)
    return ts.tz_convert(IST)


def _date_objects(value: Any) -> List[date]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, pd.Index)):
        out: List[date] = []
        for item in value:
            out.extend(_date_objects(item))
        return out
    ts = pd.Timestamp(value)
    if isinstance(value, datetime) or isinstance(value, pd.Timestamp):
        # Date range semantics are only for explicit start_date/end_date.
        return [ts.date()]
    return [ts.date()]


def session_dates(
    start: Any = None,
    end: Any = None,
    *,
    skip_weekends: bool = True,
) -> List[date]:
    """Enumerate calendar dates between start and end inclusive."""
    start_d = _date_objects(start)
    end_d = _date_objects(end)
    if not start_d and not end_d:
        return []
    if not start_d:
        start = end
        start_d = _date_objects(start)
    if not end_d:
        end = start
        end_d = _date_objects(end)
    d0 = pd.Timestamp(start_d[0]).date()
    d1 = pd.Timestamp(end_d[-1]).date()
    if d1 < d0:
        d0, d1 = d1, d0
    dates: List[date] = []
    cur = d0
    while cur <= d1:
        if not skip_weekends or cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    return dates


def _combine_ist(day: date, value: Any) -> pd.Timestamp:
    text = str(value).strip()
    if "-" in text or "/" in text or "T" in text or "+" in text:
        return to_ist(text)
    t = parse_hhmm(text)
    naive = datetime.combine(day, t)
    return pd.Timestamp(naive).tz_localize(IST)


def _times_between(
    start_label: str,
    close_label: str,
    step_minutes: int,
) -> List[time]:
    """Right-labelled labels from start_label through close_label inclusive."""
    start = pd.Timestamp(start_label)
    close = pd.Timestamp(close_label)
    if close < start:
        return []
    out: List[time] = []
    cur = start
    step = pd.Timedelta(minutes=max(1, int(step_minutes)))
    while cur <= close:
        out.append(cur.time())
        cur = cur + step
    return out


def session_labels(session: Any, timeframe: str = "1min") -> List[pd.Timestamp]:
    """Return IST right-labelled timestamps for one :class:`SessionSpec`.

    Supports:
    * explicit ``labels`` (``HH:MM`` or full timestamps),
    * ``bars`` starting at ``open_label`` (default: session open + tf),
    * full session from first right label through ``close_label``.
    """
    tf_min = parse_timeframe(timeframe)
    dates = _session_dates_from_spec(session)
    if not dates:
        dates = [date(2026, 1, 5)]

    labels: List[pd.Timestamp] = []
    explicit = list(getattr(session, "labels", None) or [])
    open_label = getattr(session, "open_label", None)
    close_label = getattr(session, "close_label", "15:30") or "15:30"
    session_open = getattr(session, "session_open", "09:15") or "09:15"
    bars = getattr(session, "bars", None)

    if explicit:
        has_dates = any(
            ("-" in str(x) or "/" in str(x)) for x in explicit
        )
        if has_dates:
            labels = [to_ist(x) for x in explicit]
        else:
            for d in dates:
                for x in explicit:
                    labels.append(_combine_ist(d, x))
    elif bars is not None:
        n = max(0, int(bars))
        times = _times_between(
            open_label or str(
                (pd.Timestamp(session_open) + pd.Timedelta(minutes=tf_min)).time()
            ),
            "23:59",
            tf_min,
        )[:n]
        for d in dates:
            for t in times:
                labels.append(pd.Timestamp(datetime.combine(d, t)).tz_localize(IST))
    else:
        start_text = open_label
        if start_text is None:
            start_dt = pd.Timestamp(session_open) + pd.Timedelta(minutes=tf_min)
            start_text = str(start_dt.time())
        times = _times_between(start_text, close_label, tf_min)
        for d in dates:
            for t in times:
                labels.append(pd.Timestamp(datetime.combine(d, t)).tz_localize(IST))

    gap_labels = [str(g).strip() for g in (getattr(session, "gap_labels", None) or [])]
    if gap_labels:
        def _is_gap(ts: pd.Timestamp) -> bool:
            text = str(ts)
            hhmm = ts.strftime("%H:%M")
            for g in gap_labels:
                if g == hhmm or g == text:
                    return True
                if len(g) <= 8 and g == ts.strftime("%H:%M:%S"):
                    return True
                try:
                    if to_ist(g) == ts:
                        return True
                except Exception:
                    pass
            return False
        labels = [ts for ts in labels if not _is_gap(ts)]

    # De-duplicate while preserving order, then sort chronologically.
    seen = set()
    unique: List[pd.Timestamp] = []
    for ts in labels:
        key = ts.value
        if key not in seen:
            seen.add(key)
            unique.append(ts)
    return sorted(unique)


def _session_dates_from_spec(session: Any) -> List[date]:
    d = getattr(session, "date", None)
    if d:
        return _date_objects(d)
    dates = getattr(session, "dates", None)
    if dates:
        out: List[date] = []
        for item in dates:
            out.extend(_date_objects(item))
        return sorted(set(out))
    start = getattr(session, "start_date", None)
    end = getattr(session, "end_date", None)
    if start or end:
        return session_dates(
            start or end,
            end or start,
            skip_weekends=bool(getattr(session, "skip_weekends", True)),
        )
    return []


def resolve_row_index(
    df: pd.DataFrame,
    *,
    at: Any = None,
    at_label: Any = None,
    at_time: Any = None,
) -> Any:
    """Resolve a row index in ``df`` from index/label/time specifications.

    ``at`` may be an integer index label, a positional integer, a ``HH:MM``
    time, or a full timestamp.  ``at_label``/``at_time`` match against the
    ``datetime`` column (``HH:MM`` times or full timestamps).
    """
    if df is None or len(df) == 0:
        raise KeyError("Cannot resolve a row in an empty dataframe")

    def _lookup_key(key: Any) -> Any:
        # Exact index label first.
        try:
            if key in df.index:
                return key
        except Exception:
            pass
        # Positional integer.
        if isinstance(key, (int,)) and not isinstance(key, bool):
            pos = int(key)
            if 0 <= pos < len(df):
                return df.index[pos]
        text = str(key).strip()
        # HH:MM lookup.
        if ":" in text and "-" not in text and "/" not in text and "T" not in text:
            if "datetime" not in df.columns:
                raise KeyError(f"No datetime column for time lookup {key!r}")
            hhmm = text[:5]
            times = pd.to_datetime(df["datetime"]).dt.strftime("%H:%M")
            matches = df.index[times == hhmm]
            if len(matches):
                return matches[0]
            # Also allow HH:MM:SS
            times_sec = pd.to_datetime(df["datetime"]).dt.strftime("%H:%M:%S")
            matches = df.index[times_sec == text]
            if len(matches):
                return matches[0]
            raise KeyError(f"No row at time {key!r}")
        # Full timestamp / date.
        if "datetime" in df.columns:
            target = to_ist(key)
            dts = pd.to_datetime(df["datetime"])
            try:
                dts = dts.dt.tz_localize(IST) if dts.dt.tz is None else dts.dt.tz_convert(IST)
            except Exception:
                dts = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(IST)
            matches = df.index[dts == target]
            if len(matches):
                return matches[0]
            # Date-only match -> first bar of that date.
            matches = df.index[dts.dt.date == target.date()]
            if len(matches):
                return matches[0]
        raise KeyError(f"Row not found for {key!r}")

    for key in (at_label, at_time, at):
        if key is None:
            continue
        try:
            return _lookup_key(key)
        except KeyError:
            if key is at_label or key is at_time:
                # Try next candidate before failing.
                continue
            continue
    raise KeyError(
        f"Could not resolve row (at={at!r}, at_label={at_label!r}, at_time={at_time!r})"
    )
