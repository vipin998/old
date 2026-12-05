"""Unit tests for the replay clock."""

import os
import sys
from datetime import date, datetime, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services.ist_timezone import IST, SESSION_CLOSE, SESSION_OPEN
from src.services.replay_clock import ReplayClock, parse_clock_time, replay_session_bounds


class TestReplayClock:
    def test_starts_at_session_open(self):
        clock = ReplayClock(date(2026, 11, 13), speed=0)
        assert clock.now() == datetime(2026, 11, 13, 9, 15, tzinfo=IST)
        assert clock.today() == date(2026, 11, 13)
        assert clock.is_replay is True

    def test_deadline_is_session_close(self):
        clock = ReplayClock(date(2026, 11, 13), speed=0)
        assert clock.deadline == datetime(2026, 11, 13, 15, 30, tzinfo=IST)

    def test_custom_end_time(self):
        clock = ReplayClock(date(2026, 11, 13), speed=0, end_time="14:45")
        assert clock.deadline == datetime(2026, 11, 13, 14, 45, tzinfo=IST)

    def test_advance_and_set_now_only_move_forward(self):
        clock = ReplayClock(date(2026, 11, 13), speed=0)
        clock.advance(5)
        assert clock.now().minute == 20
        clock.set_now(datetime(2026, 11, 13, 9, 10, tzinfo=IST))
        assert clock.now().minute == 20
        clock.set_now(datetime(2026, 11, 13, 9, 30, tzinfo=IST))
        assert clock.now().minute == 30

    def test_instant_pace_does_not_sleep(self):
        clock = ReplayClock(date(2026, 11, 13), speed=0)
        before = clock.now()
        clock.pace_until(datetime(2026, 11, 13, 15, 30, tzinfo=IST))
        assert clock.now() == before


class TestSessionHelpers:
    def test_parse_clock_time(self):
        assert parse_clock_time("14:45", SESSION_CLOSE) == time(14, 45)
        assert parse_clock_time("", SESSION_OPEN) == SESSION_OPEN
        assert parse_clock_time("garbage", SESSION_CLOSE) == SESSION_CLOSE

    def test_replay_session_bounds_default(self):
        assert replay_session_bounds(date(2026, 11, 13)) == (SESSION_OPEN, SESSION_CLOSE)
