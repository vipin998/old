"""Unit tests for the ported ReplayClock."""

from __future__ import annotations

import time as _t
from datetime import date, datetime, time as dtime

import pytest

from trading_engine.utils.clock import (
    RealClock,
    ReplayClock,
    parse_clock_time,
    replay_session_bounds,
)
from trading_engine.utils.timezone import IST, SESSION_CLOSE, SESSION_OPEN


def test_real_clock_is_not_replay() -> None:
    c = RealClock()
    assert c.is_replay is False
    assert c.now().tzinfo is not None


def test_replay_clock_defaults() -> None:
    c = ReplayClock(session_date=date(2026, 12, 24), speed=0)
    assert c.is_replay is True
    assert c.today() == date(2026, 12, 24)
    assert c.now() == datetime(2026, 12, 24, 9, 15, tzinfo=IST)
    assert c.session_open == SESSION_OPEN
    assert c.session_close == SESSION_CLOSE
    assert c.deadline == datetime(2026, 12, 24, 15, 30, tzinfo=IST)


def test_replay_clock_string_date_and_times() -> None:
    c = ReplayClock(session_date="2026-12-24", start_time="10:00",
                    end_time="14:30", speed=60)
    assert c.now().time() == dtime(10, 0)
    assert c.deadline.time() == dtime(14, 30)


def test_set_now_monotonic() -> None:
    c = ReplayClock(session_date=date(2026, 12, 24), speed=0)
    c.set_now(datetime(2026, 12, 24, 11, 0, tzinfo=IST))
    assert c.now().hour == 11
    # Never goes backwards
    c.set_now(datetime(2026, 12, 24, 10, 0, tzinfo=IST))
    assert c.now().hour == 11
    # Naive input localized to IST; ISO string accepted
    c.set_now("2026-12-24 12:00:00")
    assert c.now().tzinfo == IST
    assert c.now().hour == 12


def test_advance() -> None:
    c = ReplayClock(session_date=date(2026, 12, 24), speed=0)
    c.advance(5)
    assert c.now().minute == 20


def test_pace_until_instant_no_sleep() -> None:
    c = ReplayClock(session_date=date(2026, 12, 24), speed=0)
    start = _t.monotonic()
    c.pace_until(datetime(2026, 12, 24, 15, 30, tzinfo=IST))
    assert _t.monotonic() - start < 0.5


def test_parse_clock_time_fallbacks() -> None:
    assert parse_clock_time("", dtime(9, 15)) == dtime(9, 15)
    assert parse_clock_time("junk", dtime(9, 15)) == dtime(9, 15)
    assert parse_clock_time("10:30", dtime(9, 15)) == dtime(10, 30)
    assert parse_clock_time("10:30:45", dtime(9, 15)) == dtime(10, 30, 45)


def test_replay_session_bounds_default() -> None:
    open_t, close_t = replay_session_bounds(date(2026, 12, 24))
    assert open_t == SESSION_OPEN
    assert close_t == SESSION_CLOSE
