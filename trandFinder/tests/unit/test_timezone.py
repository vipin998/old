"""Unit tests for IST timezone handling."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone


from trading_engine.utils.timezone import (
    IST,
    SESSION_CLOSE,
    SESSION_OPEN,
    is_market_open,
    is_nse_holiday,
    is_trading_day,
    ist_now,
    ist_today,
    parse_session_time,
    to_ist_timestamp,
)


def test_ist_offset() -> None:
    assert IST.utcoffset(None) == timedelta(hours=5, minutes=30)


def test_ist_now_is_aware() -> None:
    now = ist_now()
    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(hours=5, minutes=30)


def test_ist_today_type() -> None:
    assert isinstance(ist_today(), date)


def test_to_ist_timestamp_naive_localizes() -> None:
    ts = to_ist_timestamp("2026-01-01 09:15:00")
    assert ts.tz == IST
    assert ts.hour == 9


def test_to_ist_timestamp_utc_converts() -> None:
    utc = datetime(2026, 1, 1, 4, 0, tzinfo=timezone.utc)
    ts = to_ist_timestamp(utc)
    assert ts.hour == 9
    assert ts.minute == 30


def test_is_market_open_bounds() -> None:
    open_dt = datetime(2026, 1, 5, 9, 15, tzinfo=IST)  # Monday
    assert is_market_open(open_dt)
    before = datetime(2026, 1, 5, 9, 14, tzinfo=IST)
    assert not is_market_open(before)
    close_dt = datetime(2026, 1, 5, 15, 30, tzinfo=IST)
    assert not is_market_open(close_dt)  # close is exclusive
    saturday = datetime(2026, 1, 10, 10, 0, tzinfo=IST)
    assert not is_market_open(saturday)


def test_parse_session_time() -> None:
    assert parse_session_time("11:45", "09:15") == time(11, 45)
    assert parse_session_time("bogus", "09:15") == time(9, 15)


def test_is_trading_day_weekend() -> None:
    assert not is_trading_day(date(2026, 1, 10))  # Saturday
    assert is_trading_day(date(2026, 1, 12))  # Monday (no holidays file needed)


def test_is_nse_holiday_weekend_only() -> None:
    assert is_nse_holiday(date(2026, 1, 11))  # Sunday
    assert not is_nse_holiday(date(2026, 1, 12))  # Monday


def test_session_constants() -> None:
    assert SESSION_OPEN == time(9, 15)
    assert SESSION_CLOSE == time(15, 30)
