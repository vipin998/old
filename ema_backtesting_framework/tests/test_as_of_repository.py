"""Unit tests for the as-of historical repository used by scanner replay."""

import os
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.repositories.as_of_repository import AsOfHistoricalRepository
from src.services.ist_timezone import IST


class FakeHistorical:
    def __init__(self, intraday=None, daily=None):
        self.intraday = intraday if intraday is not None else pd.DataFrame()
        self.daily = daily if daily is not None else pd.DataFrame()
        self.intraday_calls = []
        self.daily_calls = []

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        self.intraday_calls.append((str(from_date), str(to_date), interval))
        return self.intraday.copy()

    def fetch_daily(self, from_date, to_date, config=None):
        self.daily_calls.append((str(from_date), str(to_date)))
        return self.daily.copy()


def _bars(day="2026-11-13", minutes=10):
    start = pd.Timestamp(f"{day} 09:15").tz_localize(IST)
    return pd.DataFrame([
        {
            "datetime": start + pd.Timedelta(minutes=m),
            "open": 100 + m, "high": 101 + m, "low": 99 + m,
            "close": 100.5 + m, "volume": 1000 + m,
        }
        for m in range(minutes)
    ])


def _config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-08",
        end_date="2026-11-13",
        replay_enabled=True,
        replay_date="2026-11-13",
        replay_now=datetime(2026, 11, 13, 9, 18, tzinfo=IST),
        nse_holidays_path="config/does_not_exist.csv",
    )
    values.update(overrides)
    return BacktestConfig(**values)


class TestIntradaySlice:
    def test_only_closed_bars_are_returned(self):
        repo = AsOfHistoricalRepository(FakeHistorical(intraday=_bars()), _config())
        out = repo.fetch_intraday("2026-11-13", "2026-11-13", 1, config=_config())
        assert len(out) == 3
        assert out["datetime"].max() == pd.Timestamp("2026-11-13 09:17").tz_localize(IST)

    def test_higher_timeframe_resample_uses_only_sliced_bars(self):
        repo = AsOfHistoricalRepository(FakeHistorical(intraday=_bars()), _config())
        out = repo.fetch_intraday("2026-11-13", "2026-11-13", 5, config=_config())
        assert not out.empty
        assert out["datetime"].max() <= pd.Timestamp("2026-11-13 09:18").tz_localize(IST)

    def test_non_replay_returns_full_frame(self):
        cfg = BacktestConfig(symbol="NIFTY", start_date="2026-11-08", end_date="2026-11-13")
        repo = AsOfHistoricalRepository(FakeHistorical(intraday=_bars()), cfg)
        out = repo.fetch_intraday("2026-11-13", "2026-11-13", 1, config=cfg)
        assert len(out) == 10

    def test_underlying_fetch_is_cached(self):
        hist = FakeHistorical(intraday=_bars())
        repo = AsOfHistoricalRepository(hist, _config())
        repo.fetch_intraday("2026-11-13", "2026-11-13", 1, config=_config())
        repo.fetch_intraday("2026-11-13", "2026-11-13", 5, config=_config())
        assert len(hist.intraday_calls) == 1


class TestDailySlice:
    def test_before_close_excludes_replay_day(self):
        hist = FakeHistorical(daily=_bars("2026-11-12", 1))
        repo = AsOfHistoricalRepository(hist, _config())
        repo.fetch_daily("2026-11-08", "2026-11-13", _config())
        assert len(hist.daily_calls) == 1
        start, end = hist.daily_calls[0]
        assert end == "2026-11-12"
        assert start <= "2026-11-08"

    def test_after_close_includes_replay_day(self):
        hist = FakeHistorical(daily=_bars("2026-11-13", 1))
        cfg = _config(replay_now=datetime(2026, 11, 13, 16, 0, tzinfo=IST))
        repo = AsOfHistoricalRepository(hist, cfg)
        repo.fetch_daily("2026-11-08", "2026-11-13", cfg)
        assert len(hist.daily_calls) == 1
        start, end = hist.daily_calls[0]
        assert end == "2026-11-13"
        assert start <= "2026-11-08"
