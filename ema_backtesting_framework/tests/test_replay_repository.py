"""Replay-specific tests for LiveFeedRepository (warm-up and as-of slicing)."""

import os
import sys
from datetime import datetime

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.repositories.live_feed_repository import LiveFeedRepository
from src.services.ist_timezone import IST
from src.services.live_bar_store import LiveBarStore


class FakeHistorical:
    def __init__(self, intraday=None):
        self.intraday = intraday if intraday is not None else pd.DataFrame()
        self.intraday_calls = []

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        self.intraday_calls.append((str(from_date), str(to_date), int(interval)))
        return self.intraday.copy()

    def fetch_daily(self, from_date, to_date, config=None):
        return pd.DataFrame()


def _bars(day="2026-11-13", minutes=12, start_hour=9, start_minute=15):
    start = pd.Timestamp(f"{day} {start_hour:02d}:{start_minute:02d}").tz_localize(IST)
    return pd.DataFrame([
        {
            "datetime": start + pd.Timedelta(minutes=m),
            "open": 100 + m, "high": 101 + m, "low": 99 + m,
            "close": 100.5 + m, "volume": 1000 + m, "volume_quality": 1.0,
        }
        for m in range(minutes)
    ])


def _config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-08",
        end_date="2026-11-13",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
        live_feed_max_memory_bars=1000,
        live_feed_use_rest_reconcile=True,
        replay_enabled=True,
        replay_date="2026-11-13",
        replay_now=datetime(2026, 11, 13, 9, 20, tzinfo=IST),
        nse_holidays_path="config/does_not_exist.csv",
    )
    values.update(overrides)
    return BacktestConfig(**values)


@pytest.fixture()
def store(tmp_path):
    cfg = type("C", (), {
        "live_feed_persist_ticks": False,
        "live_feed_persist_bars": False,
        "live_feed_max_memory_bars": 1000,
    })()
    s = LiveBarStore(str(tmp_path), config=cfg)
    yield s
    s.close()


def test_replay_warm_up_ends_before_replay_date(store):
    hist = FakeHistorical(intraday=_bars("2026-11-12", 5))
    cfg = _config()
    repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=cfg)
    repo.warm_up(cfg)

    assert hist.intraday_calls
    assert hist.intraday_calls[0] == ("2026-11-08", "2026-11-12", 1)


def test_replay_warm_up_falls_back_to_prior_trading_day(store):
    class EmptyForRange(FakeHistorical):
        def fetch_intraday(self, from_date, to_date, interval, config=None):
            self.intraday_calls.append((str(from_date), str(to_date), int(interval)))
            if str(from_date) == str(to_date):
                return _bars(str(from_date), 5)
            return pd.DataFrame()

    hist = EmptyForRange()
    cfg = _config()
    repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=cfg)
    warm = repo.warm_up(cfg)

    assert not warm.empty
    assert hist.intraday_calls[0] == ("2026-11-08", "2026-11-12", 1)
    assert hist.intraday_calls[1] == ("2026-11-12", "2026-11-12", 1)


def test_replay_fetch_hides_future_bars(store):
    cfg = _config()
    repo = LiveFeedRepository(
        historical_repo=FakeHistorical(), bar_store=store, config=cfg
    )
    repo.warm_up(cfg)
    for row in _bars().to_dict("records"):
        store.append_bar(row)
    repo.configure(cfg)

    out = repo.fetch_intraday("2026-11-13", "2026-11-13", 1, config=cfg)
    assert not out.empty
    assert out["datetime"].max() == pd.Timestamp("2026-11-13 09:19").tz_localize(IST)

    out5 = repo.fetch_intraday("2026-11-13", "2026-11-13", 5, config=cfg)
    assert not out5.empty
    assert out5["datetime"].max() <= pd.Timestamp("2026-11-13 09:20").tz_localize(IST)

    later = _config(replay_now=datetime(2026, 11, 13, 9, 25, tzinfo=IST))
    repo.configure(later)
    out_later = repo.fetch_intraday("2026-11-13", "2026-11-13", 1, config=later)
    assert out_later["datetime"].max() == pd.Timestamp("2026-11-13 09:24").tz_localize(IST)
