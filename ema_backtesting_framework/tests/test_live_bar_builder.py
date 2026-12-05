"""Unit tests for the live tick -> 1m bar builder."""

import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories.live_feed_client import LiveTick
from src.services.ist_timezone import IST
from src.services.live_bar_builder import LiveBarBuilder
from src.services.live_bar_store import LiveBarStore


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


def _tick(ts: str, ltp: float, volume=None, ltq=None) -> LiveTick:
    ts = pd.Timestamp(ts).tz_localize(IST)
    return LiveTick(
        recv_ts_ist=ts,
        exchange_ts=ts,
        ltp=ltp,
        volume_cum=volume,
        ltq=ltq,
        open_day=None,
        high_day=None,
        low_day=None,
        close_prev=None,
        packet_type="Quote Data",
    )


def _builder(store):
    return LiveBarBuilder(SimpleNamespace(), store)


class TestBarBuilding:
    def test_multiple_ticks_form_one_bar(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))
        b.on_tick(_tick("2026-11-11 09:15:20", 102.0, 1200))
        b.on_tick(_tick("2026-11-11 09:15:40", 99.0, 1300))
        b.on_tick(_tick("2026-11-11 09:16:01", 101.0, 1350))

        bars = store.live_bars_df()
        assert len(bars) == 1
        row = bars.iloc[0]
        assert pd.Timestamp(row["datetime"]) == pd.Timestamp("2026-11-11 09:15").tz_localize(IST)
        assert row["open"] == 100.0
        assert row["high"] == 102.0
        assert row["low"] == 99.0
        assert row["close"] == 99.0
        assert row["volume"] == 300.0

    def test_bucket_rollover_and_volume_delta(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))
        b.on_tick(_tick("2026-11-11 09:16:01", 105.0, 1500))
        b.on_tick(_tick("2026-11-11 09:17:01", 106.0, 1600))

        bars = store.live_bars_df()
        assert len(bars) == 2
        assert bars.iloc[0]["close"] == 100.0
        assert bars.iloc[0]["volume"] == 0.0
        assert bars.iloc[1]["datetime"] == pd.Timestamp("2026-11-11 09:16").tz_localize(IST)
        assert bars.iloc[1]["open"] == 105.0
        assert bars.iloc[1]["volume"] == 500.0

    def test_duplicate_tick_ignored(self, store):
        b = _builder(store)
        t = _tick("2026-11-11 09:15:05", 100.0, 1000)
        b.on_tick(t)
        b.on_tick(t)
        b.on_tick(t)
        assert b.duplicate_ticks == 2
        assert store.live_bar_count() == 0
        b.on_tick(_tick("2026-11-11 09:16:00", 100.0, 1000))
        assert store.live_bar_count() == 1

    def test_out_of_order_tick_dropped(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:16:05", 100.0, 1000))
        b.on_tick(_tick("2026-11-11 09:17:00", 101.0, 1100))
        b.on_tick(_tick("2026-11-11 09:15:30", 90.0, 900))

        assert b.out_of_order_ticks == 1
        bars = store.live_bars_df()
        assert len(bars) == 1
        assert bars.iloc[0]["datetime"] == pd.Timestamp("2026-11-11 09:16").tz_localize(IST)

    def test_volume_reset_uses_cumulative_once(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))
        b.on_tick(_tick("2026-11-11 09:15:10", 100.0, 1100))
        b.on_tick(_tick("2026-11-11 09:15:20", 100.0, 50))
        b.on_tick(_tick("2026-11-11 09:15:30", 100.0, 80))
        b.on_tick(_tick("2026-11-11 09:16:00", 100.0, 80))

        assert b.volume_resets == 1
        bars = store.live_bars_df()
        assert bars.iloc[0]["volume"] == 180.0

    def test_date_rollover_resets_volume(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 15:29:50", 100.0, 5000))
        b.on_tick(_tick("2026-11-12 09:15:10", 200.0, 100))
        b.on_tick(_tick("2026-11-12 09:15:20", 201.0, 300))
        b.on_tick(_tick("2026-11-12 09:16:00", 201.0, 300))

        bars = store.live_bars_df()
        assert len(bars) == 2
        assert bars.iloc[0]["datetime"] == pd.Timestamp("2026-11-11 15:29").tz_localize(IST)
        assert bars.iloc[1]["datetime"] == pd.Timestamp("2026-11-12 09:15").tz_localize(IST)
        assert bars.iloc[1]["volume"] == 200.0

    def test_flush_expired_finalizes_forming_bar(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))

        assert b.flush_expired(pd.Timestamp("2026-11-11 09:15:30").tz_localize(IST)) == 0
        assert store.live_bar_count() == 0
        assert b.flush_expired(pd.Timestamp("2026-11-11 09:16:00").tz_localize(IST)) == 1
        assert store.live_bar_count() == 1
        assert store.last_live_bar()["close"] == 100.0

    def test_no_trade_minute_does_not_create_bar(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))
        b.flush_expired(pd.Timestamp("2026-11-11 09:17:00").tz_localize(IST))
        b.on_tick(_tick("2026-11-11 09:18:05", 101.0, 2000))

        bars = store.live_bars_df()
        assert len(bars) == 1
        assert bars.iloc[0]["datetime"] == pd.Timestamp("2026-11-11 09:15").tz_localize(IST)

    def test_late_tick_after_flush_does_not_rewrite_finalized_bar(self, store):
        b = _builder(store)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))
        b.flush_expired(pd.Timestamp("2026-11-11 09:16:00").tz_localize(IST))
        b.on_tick(_tick("2026-11-11 09:15:45", 99.0, 1050))
        b.on_tick(_tick("2026-11-11 09:16:05", 101.0, 1100))
        b.on_tick(_tick("2026-11-11 09:17:00", 101.0, 1150))

        bars = store.live_bars_df()
        assert len(bars) == 2
        assert bars.iloc[0]["datetime"] == pd.Timestamp("2026-11-11 09:15").tz_localize(IST)
        assert bars.iloc[0]["close"] == 100.0
        assert b.out_of_order_ticks == 1

    def test_reconciliation_replacement(self, store):
        def reconcile(bar, cfg):
            return {**bar, "close": 123.0}

        b = LiveBarBuilder(SimpleNamespace(), store, reconcile_fn=reconcile)
        b.on_tick(_tick("2026-11-11 09:15:05", 100.0, 1000))
        b.on_tick(_tick("2026-11-11 09:16:00", 100.0, 1000))
        assert store.live_bars_df().iloc[0]["close"] == 123.0
