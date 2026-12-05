"""Unit tests for the live feed repository (warm-up merge / resample / daily)."""

import os
import sys
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.repositories.live_feed_repository import LiveFeedRepository
from src.services.ist_timezone import IST
from src.services.live_bar_store import LiveBarStore
from src.services.timeframe_optimizer import TimeframeOptimizer


def _bars(rows):
    return pd.DataFrame([
        {
            "datetime": pd.Timestamp(ts).tz_localize(IST),
            "open": o, "high": h, "low": l, "close": c, "volume": v,
            "volume_quality": 1.0,
        }
        for ts, o, h, l, c, v in rows
    ])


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


def _config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-09",
        end_date="2026-11-10",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
        live_feed_max_memory_bars=1000,
        live_feed_use_rest_reconcile=True,
        live_feed_rest_reconcile_retries=0,
        live_feed_reconcile_tolerance_pts=0.05,
        cache_max_age_minutes=5,
        nse_holidays_path="config/does_not_exist.csv",
        session_close_time="15:30",
    )
    values.update(overrides)
    return BacktestConfig(**values)


@pytest.fixture()
def store(tmp_path):
    cfg = SimpleNamespace(
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
        live_feed_max_memory_bars=1000,
    )
    s = LiveBarStore(str(tmp_path), config=cfg)
    yield s
    s.close()


class TestWarmUpAndMerge:
    def test_warm_up_stores_rest_bars(self, store):
        warm = _bars([
            ("2026-11-10 09:15", 100, 101, 99, 100.5, 1000),
            ("2026-11-10 09:16", 100.5, 102, 100, 101.5, 1100),
        ])
        hist = FakeHistorical(intraday=warm)
        repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=_config())
        out = repo.warm_up(_config())

        assert len(out) == 2
        assert store.warmup_bar_count() == 2
        assert os.path.isfile(store.warmup_path)

    def test_seed_warmup_skips_rest_fetch(self, store):
        warm = _bars([
            ("2026-11-08 14:20", 100, 101, 99, 100.5, 1000),
            ("2026-11-08 14:21", 100.5, 102, 100, 101.5, 1100),
        ])
        hist = FakeHistorical(intraday=_bars([
            ("2026-11-10 09:15", 1, 1, 1, 1, 1),
        ]))
        repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=_config())

        out = repo.seed_warmup(warm)

        assert len(out) == 2
        assert store.warmup_bar_count() == 2
        assert hist.intraday_calls == []
        merged = repo.fetch_intraday("2026-11-08", "2026-11-08", 1)
        assert len(merged) == 2
        assert hist.intraday_calls == []

    def test_live_merge_prefers_warmup_for_overlap(self, store):
        warm = _bars([
            ("2026-11-10 09:15", 100, 101, 99, 100.5, 1000),
            ("2026-11-10 09:16", 100.5, 102, 100, 101.5, 1100),
        ])
        repo = LiveFeedRepository(
            historical_repo=FakeHistorical(intraday=warm), bar_store=store, config=_config()
        )
        repo.warm_up(_config())
        store.append_bar({
            "datetime": pd.Timestamp("2026-11-10 09:16").tz_localize(IST),
            "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1,
        })
        store.append_bar({
            "datetime": pd.Timestamp("2026-11-10 09:17").tz_localize(IST),
            "open": 102, "high": 103, "low": 101, "close": 102.5, "volume": 1200,
        })

        merged = repo.fetch_intraday("2026-11-10", "2026-11-10", 1)
        assert len(merged) == 3
        row_0916 = merged[merged["datetime"] == pd.Timestamp("2026-11-10 09:16").tz_localize(IST)]
        assert float(row_0916.iloc[0]["close"]) == 101.5
        assert merged["datetime"].is_monotonic_increasing

    def test_merge_keeps_warmup_for_every_overlapping_minute(self, store):
        """Stress the warmup-first dedup across many overlapping minutes.

        The merged frame sorts warmup + live bars and dedups with keep="first".
        An unstable sort (quicksort) scrambles equal-key rows, so a tick-built
        bar can silently win over the REST warm-up bar for some minutes (this
        caused replay-vs-live EMA drift on 2026-11-11). The store must sort
        stably so the warm-up row always wins.
        """
        overlap = 127  # minutes where warmup and live bars coincide
        warm = _bars([
            (f"2026-11-10 {9 + (i // 60):02d}:{i % 60:02d}",
             100 + i, 101 + i, 99 + i, 100.5 + i, 1000)
            for i in range(overlap + 40)
        ])
        repo = LiveFeedRepository(
            historical_repo=FakeHistorical(intraday=warm), bar_store=store, config=_config()
        )
        repo.warm_up(_config())
        for i in range(overlap):
            store.append_bar({
                "datetime": pd.Timestamp(
                    f"2026-11-10 {9 + (i // 60):02d}:{i % 60:02d}"
                ).tz_localize(IST),
                # Deliberately wrong values: must never surface in the merge.
                "open": -1, "high": -1, "low": -1, "close": -1, "volume": -1,
            })
        merged = repo.fetch_intraday("2026-11-10", "2026-11-10", 1)
        assert len(merged) == overlap + 40
        assert (merged["close"] != -1).all()
        assert merged["datetime"].is_monotonic_increasing

    def test_resample_matches_optimizer(self, store):
        warm = _bars([
            (f"2026-11-10 09:1{i}", 100 + i, 101 + i, 99 + i, 100.5 + i, 1000)
            for i in range(6)
        ])
        repo = LiveFeedRepository(
            historical_repo=FakeHistorical(intraday=warm), bar_store=store, config=_config()
        )
        repo.warm_up(_config())
        merged = repo.fetch_intraday("2026-11-10", "2026-11-10", 1)
        actual = repo.fetch_intraday("2026-11-10", "2026-11-10", 5)
        expected = TimeframeOptimizer(None, None)._resample(merged, "5min")

        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True), expected.reset_index(drop=True)
        )

    def test_forming_bar_not_exposed(self, store):
        from src.services.live_bar_builder import LiveBarBuilder
        from src.repositories.live_feed_client import LiveTick

        hist = FakeHistorical(intraday=_bars([("2026-11-10 09:15", 100, 100, 100, 100, 0)]))
        repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=_config())
        repo.warm_up(_config())
        b = LiveBarBuilder(_config(), store)

        def tick(ts, ltp):
            return LiveTick(
                recv_ts_ist=pd.Timestamp(ts).tz_localize(IST),
                exchange_ts=pd.Timestamp(ts).tz_localize(IST),
                ltp=ltp, volume_cum=None, ltq=None, open_day=None,
                high_day=None, low_day=None, close_prev=None,
                packet_type="Quote Data",
            )

        b.on_tick(tick("2026-11-10 09:17:05", 101))
        out = repo.fetch_intraday("2026-11-10", "2026-11-10", 1)
        assert out["datetime"].max() == pd.Timestamp("2026-11-10 09:15").tz_localize(IST)

        b.on_tick(tick("2026-11-10 09:18:05", 102))
        out = repo.fetch_intraday("2026-11-10", "2026-11-10", 1)
        assert out["datetime"].max() == pd.Timestamp("2026-11-10 09:17").tz_localize(IST)


class TestDailyAndReconcile:
    def test_daily_before_close_does_not_include_today(self, store, monkeypatch):
        fixed_now = pd.Timestamp("2026-11-10 12:00:00").tz_localize(IST)
        monkeypatch.setattr(
            "src.repositories.live_feed_repository.ist_now", lambda: fixed_now
        )
        monkeypatch.setattr(
            "src.repositories.live_feed_repository.ist_today", lambda: date(2026, 11, 10)
        )
        hist = FakeHistorical(daily=_bars([("2026-11-09 00:00", 1, 2, 1, 2, 10)]))
        repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=_config())

        repo.fetch_daily("2026-11-09", "2026-11-10", _config())
        assert hist.daily_calls == [("2026-11-09", "2026-11-09")]

    def test_daily_after_close_includes_today(self, store, monkeypatch):
        fixed_now = pd.Timestamp("2026-11-10 16:00:00").tz_localize(IST)
        monkeypatch.setattr(
            "src.repositories.live_feed_repository.ist_now", lambda: fixed_now
        )
        monkeypatch.setattr(
            "src.repositories.live_feed_repository.ist_today", lambda: date(2026, 11, 10)
        )
        intraday = _bars([
            ("2026-11-10 09:15", 100, 101, 99, 100.5, 10),
            ("2026-11-10 09:16", 100.5, 102, 100, 101, 20),
        ])
        hist = FakeHistorical(
            intraday=intraday,
            daily=_bars([("2026-11-09 00:00", 1, 2, 1, 2, 10)]),
        )
        cfg = _config()
        repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=cfg)
        repo.warm_up(cfg)

        out = repo.fetch_daily("2026-11-09", "2026-11-10", cfg)

        assert ("2026-11-09", "2026-11-09") in hist.daily_calls
        # Today's daily bar is built from 1m data, never requested from the
        # daily REST endpoint (which cannot serve the current session).
        assert ("2026-11-10", "2026-11-10") not in hist.daily_calls
        today_rows = out[out["datetime"].dt.date == date(2026, 11, 10)]
        assert len(today_rows) == 1
        row = today_rows.iloc[0]
        assert row["open"] == 100
        assert row["high"] == 102
        assert row["low"] == 99
        assert row["close"] == 101
        assert row["volume"] == 30

    def test_today_only_daily_skips_rest(self, store, monkeypatch):
        fixed_now = pd.Timestamp("2026-11-10 16:00:00").tz_localize(IST)
        monkeypatch.setattr(
            "src.repositories.live_feed_repository.ist_now", lambda: fixed_now
        )
        monkeypatch.setattr(
            "src.repositories.live_feed_repository.ist_today", lambda: date(2026, 11, 10)
        )
        hist = FakeHistorical(daily=_bars([("2026-11-10 00:00", 1, 2, 1, 2, 10)]))
        repo = LiveFeedRepository(historical_repo=hist, bar_store=store, config=_config())

        out = repo.fetch_daily("2026-11-10", "2026-11-10", _config())

        assert hist.daily_calls == []
        assert out.empty

    def test_reconcile_within_tolerance_replaces_bar(self, store):
        official = _bars([("2026-11-10 09:20", 100, 102, 99, 101, 5000)])
        repo = LiveFeedRepository(
            historical_repo=FakeHistorical(intraday=official), bar_store=store, config=_config()
        )
        bar = {
            "datetime": pd.Timestamp("2026-11-10 09:20").tz_localize(IST),
            "open": 100.01, "high": 102.0, "low": 99.0, "close": 100.99, "volume": 4000,
        }
        out = repo.reconcile_bar(bar, _config())
        assert out is not None
        assert out["close"] == 101.0
        assert out["volume"] == 5000.0

    def test_reconcile_outside_tolerance_keeps_tick_bar(self, store):
        official = _bars([("2026-11-10 09:20", 100, 102, 99, 101, 5000)])
        repo = LiveFeedRepository(
            historical_repo=FakeHistorical(intraday=official), bar_store=store, config=_config()
        )
        bar = {
            "datetime": pd.Timestamp("2026-11-10 09:20").tz_localize(IST),
            "open": 100, "high": 102, "low": 99, "close": 110, "volume": 4000,
        }
        assert repo.reconcile_bar(bar, _config()) is None
