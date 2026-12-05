"""Feed drivers shared by the live-feed backtest and its historical replay.

The backtest orchestration loop is identical for both modes. A driver only
answers three questions:

* what new finalized 1-minute bars are available?
* is the feed still running / has it failed?
* has the session deadline been reached?

Live mode drains WebSocket ticks through :class:`LiveBarBuilder`; replay mode
emits already-closed REST bars through :class:`HistoricalReplayFeed` and a
simulated clock.
"""

from __future__ import annotations

import time
from typing import List, Optional

from .ist_timezone import ist_now


class LiveFeedDriver:
    """Drive the live WebSocket feed through the shared backtest loop."""

    def __init__(self, client, builder, store, deadline=None, logger=None):
        self._client = client
        self._builder = builder
        self._store = store
        self._deadline = deadline
        self._logger = logger
        self._last_seen_count = 0

    @property
    def running(self) -> bool:
        return bool(self._client.running)

    @property
    def fatal_error(self) -> Optional[str]:
        return self._client.fatal_error

    @property
    def finished(self) -> bool:
        # Live mode terminates on the deadline or a stopped/failed client.
        return False

    def start(self) -> None:
        self._client.start()

    def poll(self) -> List[dict]:
        for tick in self._client.drain():
            self._store.append_tick(tick)
            self._builder.on_tick(tick)
        self._builder.flush_expired()

        new_bars = self._store.live_bars_since(self._last_seen_count)
        self._last_seen_count = self._store.live_bar_count()
        return new_bars

    def deadline_reached(self) -> bool:
        return self._deadline is not None and ist_now() >= self._deadline

    def now_marker(self):
        return time.monotonic()

    def elapsed_seconds(self, marker) -> float:
        return time.monotonic() - marker

    def pace(self) -> None:
        time.sleep(0.5)

    def stop(self) -> None:
        try:
            self._client.stop()
            self._client.join(timeout=5.0)
        except Exception:
            pass
        try:
            for tick in self._client.drain():
                self._store.append_tick(tick)
                self._builder.on_tick(tick)
        except Exception:
            pass
        try:
            self._builder.flush_expired()
        except Exception:
            pass


class ReplayFeedDriver:
    """Drive the historical replay feed through the same shared backtest loop."""

    def __init__(self, feed, clock, store, logger=None):
        self._feed = feed
        self._clock = clock
        self._store = store
        self._logger = logger

    @property
    def running(self) -> bool:
        return bool(self._feed.running)

    @property
    def fatal_error(self) -> Optional[str]:
        return self._feed.fatal_error

    @property
    def finished(self) -> bool:
        due = self._feed.next_due_time()
        return due is None or due > self._clock.deadline

    def start(self) -> None:
        self._feed.start()

    def poll(self) -> List[dict]:
        due = self._feed.next_due_time()
        if due is None or due > self._clock.deadline:
            return []

        self._clock.pace_until(due)
        self._clock.set_now(due)
        bars = self._feed.next_bars(self._clock.now())
        for bar in bars:
            self._store.append_bar(bar)
        return bars

    def deadline_reached(self) -> bool:
        return self._clock.now() >= self._clock.deadline

    def now_marker(self):
        return self._clock.now()

    def elapsed_seconds(self, marker) -> float:
        return (self._clock.now() - marker).total_seconds()

    def pace(self) -> None:
        # Replay pacing is handled inside poll() by ReplayClock.pace_until().
        return None

    def stop(self) -> None:
        try:
            self._feed.stop()
        except Exception:
            pass
