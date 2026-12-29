"""Section 18 integration: LiveFeedDriver with the opt-in runtime wired.

Verifies the driver keeps its legacy behaviour when no runtime is supplied
(existing contracts unchanged) and, with the runtime enabled, drops
invalid-exchange-time ticks BEFORE they reach the store/builder, forwards only
normalized ticks, passes finalized bars + the forming bar to the runtime, and
honours the injected session clock for the deadline.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from trading_engine.engine.section18_runtime import Section18Runtime
from trading_engine.market_data.feed_client import LiveTick
from trading_engine.models import BacktestConfig
from trading_engine.monitoring.driver import LiveFeedDriver
from trading_engine.utils.timezone import IST

TS = lambda h, m, s=0: pd.Timestamp(f"2026-12-21 {h:02d}:{m:02d}:{s:02d}").tz_localize(IST)


class FakeClock:
    def __init__(self):
        self._ts = TS(9, 30)

    def now(self):
        return self._ts

    def set_now(self, value):
        self._ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)


class FakeClient:
    def __init__(self, ticks):
        self._ticks = list(ticks)
        self._running = True

    @property
    def running(self):
        return self._running

    @property
    def fatal_error(self):
        return None

    def drain(self):
        out, self._ticks = self._ticks, []
        return out

    def start(self):
        pass

    def stop(self):
        self._running = False

    def join(self, timeout=None):
        return None


class FakeBuilder:
    def __init__(self, forming=None):
        self.ticks = []
        self.forming = forming

    def on_tick(self, tick):
        self.ticks.append(tick)

    def flush_expired(self, now=None):
        return 0

    def forming_bar(self):
        return self.forming


class FakeStore:
    def __init__(self):
        self.ticks = []
        self._bars = []

    def append_tick(self, tick):
        self.ticks.append(tick)

    def live_bars_since(self, count):
        return self._bars[count:]

    def live_bar_count(self):
        return len(self._bars)

    def append_bar(self, bar):
        self._bars.append(bar)


def _cfg() -> BacktestConfig:
    return replace(
        BacktestConfig(symbol="NIFTY", start_date="2026-12-01",
                       end_date="2026-12-21"),
        section18_enabled=True,
    )


def _tick(ts, ltp, valid=True):
    return LiveTick(recv_ts_ist=ts, exchange_ts=ts, ltp=ltp,
                    volume_cum=1000.0, ltq=10.0, open_day=None, high_day=None,
                    low_day=None, close_prev=None, packet_type="Quote Data",
                    exchange_ts_valid=valid)


class TestLegacyPathUnchanged:
    def test_no_runtime_behaves_as_before(self):
        client = FakeClient([_tick(TS(9, 30, 1), 100.0)])
        builder = FakeBuilder()
        store = FakeStore()
        driver = LiveFeedDriver(client, builder, store, deadline=None,
                                logger=None)
        bars = driver.poll()
        assert bars == []
        assert len(builder.ticks) == 1  # legacy: every tick reaches builder
        assert len(store.ticks) == 1
        assert driver._runtime is None
        assert driver.deadline_reached() is False


class TestSection18Driver:
    def test_invalid_tick_dropped_before_builder(self, tmp_path):
        clock = FakeClock()
        client = FakeClient([
            _tick(TS(9, 30, 1), 100.0, valid=False),
            _tick(TS(9, 30, 2), 100.5, valid=True),
        ])
        builder = FakeBuilder(forming={
            "datetime": TS(9, 31), "open": 100.5, "high": 101.0,
            "low": 100.0, "close": 100.8, "volume": 50.0,
            "volume_quality": 1.0, "provisional": True,
        })
        store = FakeStore()
        runtime = Section18Runtime(_cfg(), str(tmp_path / "s"), clock)
        driver = LiveFeedDriver(client, builder, store, deadline=None,
                                logger=None, runtime=runtime, clock=clock)
        driver.poll()
        # Only the exchange-time-valid tick reached the shared store/builder.
        assert len(builder.ticks) == 1
        assert builder.ticks[0].ltp == 100.5
        assert len(store.ticks) == 1
        assert runtime.tick_guard.rejected == 1
        # The runtime observed the poll (bars + forming bar).
        assert runtime.last_update is not None
        assert runtime.last_update["finalized_bars"] == 0

    def test_finalized_bars_forwarded_to_runtime(self, tmp_path):
        clock = FakeClock()
        bar = {"datetime": TS(9, 55), "open": 25000.0, "high": 25001.0,
               "low": 24999.0, "close": 25000.5, "volume": 100.0,
               "volume_quality": 1.0}
        client = FakeClient([])
        builder = FakeBuilder()
        store = FakeStore()
        store.append_bar(bar)
        runtime = Section18Runtime(_cfg(), str(tmp_path / "s"), clock)
        driver = LiveFeedDriver(client, builder, store, deadline=None,
                                logger=None, runtime=runtime, clock=clock)
        driver.poll()
        assert runtime.last_update["finalized_bars"] == 1

    def test_deadline_uses_injected_clock(self, tmp_path):
        clock = FakeClock()
        deadline = clock.now() + pd.Timedelta(minutes=5)
        runtime = Section18Runtime(_cfg(), str(tmp_path / "s"), clock)
        driver = LiveFeedDriver(FakeClient([]), FakeBuilder(), FakeStore(),
                                deadline=deadline, logger=None,
                                runtime=runtime, clock=clock)
        assert driver.deadline_reached() is False
        clock.set_now(deadline + pd.Timedelta(seconds=1))
        assert driver.deadline_reached() is True
