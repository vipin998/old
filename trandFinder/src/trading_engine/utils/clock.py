"""Wall-clock provider used by the live engine.

``RealClock`` is the live default. ``ReplayClock`` drives the identical live
pipeline through a historical session (DATA_MODE=HISTORICAL): one simulated
minute can take one real second (60x) or be processed as fast as the live
loop's poll pace allows (speed <= 0). Ported from the original project's
``src/services/replay_clock.py`` — the live flow only ever calls
``now() / today()``, so swapping the clock changes timestamps, never logic.
"""

from __future__ import annotations

import time as _time
from datetime import date, datetime, time, timedelta

from trading_engine.utils.timezone import (
    IST,
    SESSION_CLOSE,
    SESSION_OPEN,
    get_special_session,
    ist_now,
)


def parse_clock_time(value, default: time) -> time:
    raw = str(value or "").strip()
    if not raw:
        return default
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).time()
        except ValueError:
            continue
    return default


def replay_session_bounds(session_date: date):
    """Return official (open, close) times for a replay date."""
    special = get_special_session(session_date)
    if special is not None:
        return special[0], special[1]
    return SESSION_OPEN, SESSION_CLOSE


class RealClock:
    """Wall-clock implementation used by the live engine."""

    def now(self) -> datetime:
        return ist_now()

    def today(self) -> date:
        return self.now().date()

    def set_now(self, value) -> None:
        return None

    def advance(self, minutes: float) -> None:
        return None

    def pace_until(self, target) -> None:
        return None

    @property
    def is_replay(self) -> bool:
        return False


class ReplayClock:
    """Simulated IST clock for running the live pipeline on historical data.

    ``session_date`` drives ``now()/today()`` so session dirs, today-filters
    and deadlines use historical timestamps, never system time. ``speed``
    controls ``pace_until`` sleeping (<= 0 = instant).
    """

    def __init__(self, session_date, start_time="09:15", speed=60.0,
                 end_time=None):
        if isinstance(session_date, str):
            session_date = date.fromisoformat(session_date)
        self.session_date = session_date
        self.session_open, self.session_close = replay_session_bounds(session_date)
        self.start_time = parse_clock_time(start_time, self.session_open)
        self.end_time = (
            parse_clock_time(end_time, self.session_close)
            if end_time else self.session_close
        )
        self.speed = float(speed if speed is not None else 60.0)
        self._now = datetime.combine(session_date, self.start_time).replace(tzinfo=IST)

    @property
    def is_replay(self) -> bool:
        return True

    @property
    def deadline(self) -> datetime:
        return datetime.combine(self.session_date, self.end_time).replace(tzinfo=IST)

    def now(self) -> datetime:
        return self._now

    def today(self) -> date:
        return self._now.date()

    def set_now(self, value) -> None:
        ts = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        else:
            ts = ts.astimezone(IST)
        if ts > self._now:
            self._now = ts

    def advance(self, minutes: float) -> None:
        if minutes:
            self._now = self._now + timedelta(minutes=float(minutes))

    def pace_until(self, target) -> None:
        """Sleep so simulated time advances at the configured speed.

        speed <= 0 means instant replay (no sleep).
        """
        if self.speed <= 0:
            return
        ts = target if isinstance(target, datetime) else datetime.fromisoformat(str(target))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        else:
            ts = ts.astimezone(IST)
        delta_sec = (ts - self._now).total_seconds()
        if delta_sec <= 0:
            return
        delay = delta_sec / self.speed
        if delay > 0:
            _time.sleep(delay)
