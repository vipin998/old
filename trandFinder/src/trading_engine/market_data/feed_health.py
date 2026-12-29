"""Feed health + stale-feed degradation state machine (Section 18).

Health is evaluated against the *session clock* (``ReplayClock`` in replay,
``RealClock`` in live) so a historical replay is never marked stale by the
wall clock and LIVE never uses a recorded exchange timestamp to decide that
the connection is dead.

Degradation contract (shared by LIVE, HISTORICAL replay and PAPER):

* ``HEALTHY``    - fresh ticks, new signals allowed.
* ``DEGRADED``   - approaching the stale threshold, new signals allowed but
                   flagged; operational metrics record the condition.
* ``STALE``      - no tick for ``stale_timeout_sec``: new signals are
                   BLOCKED, existing positions are preserved (nothing in the
                   execution ledger is closed/removed), reconnect is expected.
* ``RECOVERING`` - fresh ticks resumed after a stale episode; new signals stay
                   blocked until reconciliation completes (``resume()``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, Optional

from trading_engine.utils.timezone import ist_now


class FeedState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    RECOVERING = "RECOVERING"


@dataclass(frozen=True)
class FeedHealthSnapshot:
    state: str
    allow_new_signals: bool
    positions_preserved: bool
    seconds_since_last_tick: Optional[float]
    last_tick_recv_ts: str
    last_tick_exchange_ts: str
    stale_episodes: int
    reconnects: int
    resumed_episodes: int
    invalid_ticks: int
    stale_timeout_sec: float


class FeedHealthMonitor:
    """Clock-aware feed health tracker shared by all execution modes."""

    def __init__(self, stale_timeout_sec: float = 30.0,
                 clock: Optional[Callable[[], datetime]] = None,
                 degraded_fraction: float = 0.5,
                 on_state_change: Optional[Callable[[str, str], None]] = None):
        self.stale_timeout_sec = max(1.0, float(stale_timeout_sec or 30.0))
        self.degraded_fraction = min(0.95, max(0.05, float(degraded_fraction or 0.5)))
        self._clock = clock or ist_now
        self._on_state_change = on_state_change
        self.state = FeedState.HEALTHY
        self.last_tick_recv: Optional[datetime] = None
        self.last_tick_exchange: Optional[datetime] = None
        self._last_monotonic: Optional[float] = None
        self._stale_active = False
        self.stale_episodes = 0
        self.reconnects = 0
        self.resumed_episodes = 0
        self.invalid_ticks = 0
        self.tick_count = 0
        self._started_at = self._now()

    def _now(self) -> datetime:
        try:
            now = self._clock()
        except Exception:
            now = ist_now()
        return now

    def _set_state(self, new_state: FeedState) -> None:
        if new_state != self.state:
            old = self.state.value
            self.state = new_state
            if self._on_state_change is not None:
                try:
                    self._on_state_change(old, new_state.value)
                except Exception:
                    pass

    def observe_tick(self, tick_or_ts: Any, now: Optional[datetime] = None,
                     exchange_ts: Any = None) -> FeedState:
        """Record a tick. Accepts a tick object, a receive timestamp, or both."""
        when = now
        if when is None:
            when = getattr(tick_or_ts, "recv_ts_ist", None)
            if when is None and isinstance(tick_or_ts, datetime):
                when = tick_or_ts
        if when is None:
            when = self._now()
        if getattr(when, "tzinfo", None) is not None:
            when = when.astimezone(self._now().tzinfo) if self._now().tzinfo else when
        if exchange_ts is None:
            exchange_ts = getattr(tick_or_ts, "exchange_ts", None)
        self.tick_count += 1
        self.last_tick_recv = when
        if exchange_ts is not None:
            self.last_tick_exchange = exchange_ts

        if self.state in (FeedState.STALE, FeedState.RECOVERING):
            self._set_state(FeedState.RECOVERING)
        elif self.state == FeedState.DEGRADED:
            self._set_state(FeedState.HEALTHY)
        elif self.state == FeedState.HEALTHY:
            # stay healthy; evaluate() handles degradation between ticks
            pass
        return self.state

    def observe_invalid(self, now: Optional[datetime] = None) -> None:
        self.invalid_ticks += 1

    def on_disconnect(self, code: Any = None, now: Optional[datetime] = None) -> None:
        self.reconnects += 1
        self._last_monotonic = None
        if self.state != FeedState.STALE:
            self._enter_stale(now=now)

    def _enter_stale(self, now: Optional[datetime] = None) -> None:
        self._stale_active = True
        self.stale_episodes += 1
        self._set_state(FeedState.STALE)

    def evaluate(self, now: Optional[datetime] = None) -> FeedState:
        """Advance the health state from the current session clock."""
        if now is None:
            now = self._now()
        if getattr(now, "tzinfo", None) is not None and getattr(self._now(), "tzinfo", None) is not None:
            now = now.astimezone(self._now().tzinfo)
        if self.state == FeedState.STALE:
            return self.state
        if self.state == FeedState.RECOVERING:
            return self.state
        reference = self.last_tick_recv or self._started_at
        try:
            elapsed = (now - reference).total_seconds()
        except Exception:
            elapsed = 0.0
        if elapsed >= self.stale_timeout_sec:
            self._enter_stale(now=now)
        elif elapsed >= self.stale_timeout_sec * self.degraded_fraction:
            self._set_state(FeedState.DEGRADED)
        elif self.state == FeedState.DEGRADED and elapsed < self.stale_timeout_sec * self.degraded_fraction:
            self._set_state(FeedState.HEALTHY)
        return self.state

    def can_open_new_signals(self, now: Optional[datetime] = None) -> bool:
        # DEGRADED only *flags* the feed (approaching the stale threshold) but
        # still allows signals; STALE / RECOVERING block new signals until
        # reconciliation completes. Positions are never touched by this flag.
        state = self.evaluate(now)
        return state in (FeedState.HEALTHY, FeedState.DEGRADED)

    def resume(self, reconciled: bool = True) -> bool:
        """Finish recovery after reconnect/reconciliation; returns True if
        the feed was recovering and is now healthy."""
        if reconciled and self.state == FeedState.RECOVERING:
            self.resumed_episodes += 1
            self._stale_active = False
            self._set_state(FeedState.HEALTHY)
            return True
        return False

    def force_reconnect_pending(self) -> None:
        if self.state == FeedState.HEALTHY:
            self._set_state(FeedState.DEGRADED)

    def snapshot(self, now: Optional[datetime] = None) -> FeedHealthSnapshot:
        if now is None:
            now = self._now()
        if getattr(now, "tzinfo", None) is not None and getattr(self._now(), "tzinfo", None) is not None:
            now = now.astimezone(self._now().tzinfo)
        reference = self.last_tick_recv or self._started_at
        try:
            elapsed = max(0.0, (now - reference).total_seconds())
        except Exception:
            elapsed = None
        return FeedHealthSnapshot(
            state=self.state.value,
            allow_new_signals=self.state in (FeedState.HEALTHY, FeedState.DEGRADED),
            positions_preserved=True,
            seconds_since_last_tick=elapsed,
            last_tick_recv_ts=str(self.last_tick_recv) if self.last_tick_recv else "",
            last_tick_exchange_ts=str(self.last_tick_exchange) if self.last_tick_exchange else "",
            stale_episodes=self.stale_episodes,
            reconnects=self.reconnects,
            resumed_episodes=self.resumed_episodes,
            invalid_ticks=self.invalid_ticks,
            stale_timeout_sec=self.stale_timeout_sec,
        )
