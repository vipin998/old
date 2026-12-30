"""Feed driver for the live-feed backtest.

Extracted from the original project's ``src/services/live_feed_driver.py``
(the replay driver was not extracted).

The session loop asks a driver only three questions:

* what new finalized 1-minute bars are available?
* is the feed still running / has it failed?
* has the session deadline been reached?

Live mode drains WebSocket ticks through :class:`~trading_engine.candles.builder.LiveBarBuilder`.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

from trading_engine.utils.timezone import ist_now

_driver_log = logging.getLogger(__name__)


class LiveFeedDriver:
    """Drive the live WebSocket feed through the backtest loop.

    Section 18 opt-in: with ``runtime`` supplied, every drained tick passes
    the runtime's exchange-time guard BEFORE reaching the store/builder
    (invalid ticks are dropped there, never silently forwarded), finalized
    bars + the forming bar are reported through ``runtime.on_poll``, and the
    deadline honours the injected session ``clock``.  Without a runtime the
    legacy behaviour is byte-for-byte unchanged.
    """

    def __init__(self, client, builder, store, deadline=None, logger=None,
                 runtime=None, clock=None):
        self._client = client
        self._builder = builder
        self._store = store
        self._deadline = deadline
        self._logger = logger
        self._runtime = runtime
        self._clock = clock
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
        _driver_log.debug("[driver] starting feed client")
        self._client.start()

    def _tick_forwarded(self, tick) -> bool:
        """Section-18 gate: an invalid-exchange-time tick is dropped BEFORE
        the shared store/builder; without a runtime every tick is forwarded
        (legacy behaviour)."""
        if self._runtime is None:
            return True
        decision = self._runtime.accept_tick(tick)
        return bool(getattr(decision, "accepted", False))

    def poll(self) -> List[dict]:
        ticks = self._client.drain()
        if ticks:
            _driver_log.debug("[driver] poll: drained %d tick(s)", len(ticks))
        for tick in ticks:
            if not self._tick_forwarded(tick):
                _driver_log.debug("[driver] poll: dropped invalid tick %s",
                                  getattr(tick, "exchange_ts", "?"))
                continue
            self._store.append_tick(tick)
            self._builder.on_tick(tick)
        self._builder.flush_expired()

        new_bars = self._store.live_bars_since(self._last_seen_count)
        self._last_seen_count = self._store.live_bar_count()
        if new_bars:
            _driver_log.debug("[driver] poll: %d new finalized bar(s)", len(new_bars))

        if self._runtime is not None:
            forming = None
            try:
                forming = self._builder.forming_bar()
            except Exception:
                forming = None
            self._runtime.on_poll(new_bars, forming_bar=forming)
        return new_bars

    def deadline_reached(self) -> bool:
        if self._deadline is None:
            return False
        if self._clock is not None:
            return self._clock.now() >= self._deadline
        return ist_now() >= self._deadline

    def now_marker(self):
        return time.monotonic()

    def elapsed_seconds(self, marker) -> float:
        return time.monotonic() - marker

    def pace(self) -> None:
        time.sleep(0.5)

    def stop(self) -> None:
        _driver_log.debug("[driver] stopping feed client")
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
