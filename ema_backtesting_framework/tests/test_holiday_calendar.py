"""
Unit tests for holiday / weekend trading-day detection.

Covers:
  - loading holiday calendar + holiday name map from CSV
  - is_trading_day / trading_days_in_range (weekends, holidays, special sessions)
  - holiday_calendar_stale
  - expected-bar calculation with holidays filtered out
  - trading-chunk scheduling that skips weekends/holidays before API calls
"""
import os
import pytest
from datetime import date, time
from types import SimpleNamespace

from src.repositories.dhan_repository import _calculate_expected_bars, DhanRepository
from src.services import ist_timezone as ist

HOLIDAY_CSV = "date,holiday\n2024-01-26,Republic Day\n2024-03-08,Mahashivratri\n"


@pytest.fixture(autouse=True)
def _reset_holiday_cache():
    ist._clear_holiday_cache()
    yield
    ist._clear_holiday_cache()


def _write_holiday_csv(tmp_path, content=HOLIDAY_CSV):
    p = tmp_path / "nse_holidays.csv"
    p.write_text(content, encoding="utf-8")
    return str(p)


def _config(holidays_path, **kwargs):
    base = {
        "holiday_check_enabled": True,
        "nse_holidays_path": holidays_path,
        "holiday_auto_update_warn_days": 30,
        "empty_response_max_retries": 2,
        "session_open_time": "09:15",
        "session_close_time": "15:30",
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


class TestHolidayCalendarLoading:
    def test_load_holidays(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        holidays = ist.load_nse_holidays(path)
        assert date(2024, 1, 26) in holidays
        assert date(2024, 3, 8) in holidays
        assert len(holidays) == 2

    def test_load_holiday_map(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        holiday_map = ist.load_nse_holiday_map(path)
        assert holiday_map[date(2024, 1, 26)] == "Republic Day"
        assert holiday_map[date(2024, 3, 8)] == "Mahashivratri"

    def test_missing_file_returns_empty(self, tmp_path):
        missing = str(tmp_path / "nope.csv")
        assert ist.load_nse_holidays(missing) == []
        assert ist.load_nse_holiday_map(missing) == {}


class TestTradingDayDetection:
    def test_weekday_is_trading(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        assert ist.is_trading_day(date(2024, 1, 24), path) is True

    def test_weekend_is_not_trading(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        assert ist.is_trading_day(date(2024, 1, 27), path) is False  # Saturday
        assert ist.is_trading_day(date(2024, 1, 28), path) is False  # Sunday

    def test_holiday_is_not_trading(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        assert ist.is_trading_day(date(2024, 1, 26), path) is False

    def test_special_session_overrides_weekend_and_holiday(self, tmp_path, monkeypatch):
        path = _write_holiday_csv(tmp_path)
        monkeypatch.setitem(
            ist.SPECIAL_TRADING_DAYS,
            "2024-01-27",
            (time(18, 15), time(19, 15), "Test Muhurat"),
        )
        assert ist.is_trading_day(date(2024, 1, 27), path) is True
        sess = ist.get_special_session(date(2024, 1, 27))
        assert sess == (time(18, 15), time(19, 15), "Test Muhurat")
        assert ist.get_special_session(date(2024, 1, 24)) is None

    def test_trading_days_in_range(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        days = ist.trading_days_in_range("2024-01-22", "2024-01-26", path)
        assert days == [
            date(2024, 1, 22),
            date(2024, 1, 23),
            date(2024, 1, 24),
            date(2024, 1, 25),
        ]


class TestHolidayStale:
    def test_missing_file_warns(self, tmp_path):
        missing = str(tmp_path / "nope.csv")
        assert ist.holiday_calendar_stale(missing, 30) is not None

    def test_fresh_file_ok(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        assert ist.holiday_calendar_stale(path, 30) is None


class TestExpectedBars:
    def test_daily_count_excludes_holiday(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        cfg = _config(path)
        expected = _calculate_expected_bars("2024-01-22", "2024-01-26", None, cfg)
        assert expected == 4

    def test_intraday_bars_exclude_holiday(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        cfg = _config(path)
        # 09:15-15:30 = 375 minutes -> 6 bars/day at 60m. 4 trading days -> 24.
        expected = _calculate_expected_bars("2024-01-22", "2024-01-26", 60, cfg)
        assert expected == 24

    def test_special_session_uses_special_hours(self, tmp_path, monkeypatch):
        path = _write_holiday_csv(tmp_path)
        monkeypatch.setitem(
            ist.SPECIAL_TRADING_DAYS,
            "2024-01-27",
            (time(18, 15), time(19, 15), "Test Muhurat"),
        )
        cfg = _config(path)
        expected = _calculate_expected_bars("2024-01-27", "2024-01-27", 60, cfg)
        assert expected == 1


class TestTradingChunkScheduling:
    def _repo(self):
        repo = DhanRepository.__new__(DhanRepository)
        repo._holiday_stale_checked = False
        return repo

    def test_intraday_splits_on_gaps(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        repo = self._repo()
        cfg = _config(path)
        chunks = repo._build_trading_chunks("2024-01-22", "2024-01-28", 7, cfg, break_on_gap=True)
        # Mon 22 .. Thu 25 trade; Fri 26 holiday; Sat/Sun weekend.
        assert chunks == [("2024-01-22", "2024-01-25")]

    def test_daily_keeps_contiguous_range(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        repo = self._repo()
        cfg = _config(path)
        chunks = repo._build_trading_chunks("2024-01-22", "2024-01-26", 365, cfg, break_on_gap=False)
        # Trim trailing holiday but keep a single range.
        assert chunks == [("2024-01-22", "2024-01-25")]

    def test_all_holiday_range_returns_empty(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        repo = self._repo()
        cfg = _config(path)
        chunks = repo._build_trading_chunks("2024-01-27", "2024-01-28", 7, cfg, break_on_gap=True)
        assert chunks == []

    def test_holiday_check_disabled_falls_back(self, tmp_path):
        path = _write_holiday_csv(tmp_path)
        repo = self._repo()
        cfg = _config(path, holiday_check_enabled=False)
        chunks = repo._build_trading_chunks("2024-01-22", "2024-01-28", 7, cfg, break_on_gap=True)
        # Plain calendar chunks of 7 days each (holidays not filtered).
        assert chunks == [("2024-01-22", "2024-01-28")]

    def test_empty_attempts_default(self):
        repo = self._repo()
        assert repo._empty_attempts(None) == 2
        assert repo._empty_attempts(_config("/tmp/x.csv", empty_response_max_retries=3)) == 3
