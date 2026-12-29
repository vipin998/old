"""Operational monitoring facade for Section 18.

Combines feed health, latency percentiles, counters and execution-mode
metadata into one JSON snapshot + structured log line. Purely additive: it
never changes strategy decisions and never sends orders.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from trading_engine.market_data.feed_health import (
    FeedHealthMonitor,
    FeedState,
)
from trading_engine.monitoring.latency import LatencyMonitor
from trading_engine.utils.timezone import ist_now

_log = logging.getLogger(__name__)


class OperationalMonitor:
    def __init__(self, *, mode: str = "PAPER", data_mode: str = "LIVE",
                 execution_mode: str = "paper", paper_trading: bool = True,
                 live_orders_enabled: bool = False,
                 stale_timeout_sec: float = 30.0,
                 clock: Optional[Callable[[], datetime]] = None,
                 logger: Optional[Callable[[str], None]] = None):
        self.mode = str(mode)
        self.data_mode = str(data_mode)
        self.execution_mode = str(execution_mode)
        self.paper_trading = bool(paper_trading)
        self.live_orders_enabled = bool(live_orders_enabled)
        self._clock = clock or ist_now
        self._logger_cb = logger
        self.latency = LatencyMonitor()
        self.health = FeedHealthMonitor(
            stale_timeout_sec=stale_timeout_sec,
            clock=self._clock,
            on_state_change=self._on_feed_state_change,
        )
        self._lock = threading.RLock()
        self._counters: Dict[str, int] = {}
        self._started = time.monotonic()
        self._state_log: list = []

    def _on_feed_state_change(self, old: str, new: str) -> None:
        self.increment("feed_state_transitions")
        self._state_log.append({
            "at": str(self._now()), "from": old, "to": new,
        })
        msg = f"feed state {old} -> {new} | new_signals_allowed={new == FeedState.HEALTHY.value} | positions_preserved=True"
        self._emit(msg)

    def _now(self) -> datetime:
        try:
            return self._clock()
        except Exception:
            return ist_now()

    def _emit(self, message: str) -> None:
        _log.info("[ops] %s", message)
        if self._logger_cb is not None:
            try:
                self._logger_cb(message)
            except Exception:
                pass

    def increment(self, key: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + int(amount)

    def set_counter(self, key: str, value: int) -> None:
        with self._lock:
            self._counters[key] = int(value)

    def counter(self, key: str) -> int:
        with self._lock:
            return int(self._counters.get(key, 0))

    def record_latency(self, stage: str, ms: Optional[float]) -> None:
        self.latency.record(stage, ms)

    def observe_tick(self, tick, now=None, exchange_ts=None) -> FeedState:
        self.increment("ticks_seen")
        return self.health.observe_tick(tick, now=now, exchange_ts=exchange_ts)

    def observe_invalid_tick(self, reason: str = "") -> None:
        self.health.observe_invalid()
        self.increment("ticks_rejected")
        if reason:
            self.increment(f"ticks_rejected_{reason}")

    def evaluate_health(self, now=None) -> FeedState:
        return self.health.evaluate(now)

    def can_open_new_signals(self, now=None) -> bool:
        return self.health.can_open_new_signals(now)

    def snapshot(self) -> Dict[str, Any]:
        now = self._now()
        with self._lock:
            counters = dict(self._counters)
            states = list(self._state_log[-50:])
        health = self.health.snapshot(now)
        return {
            "timestamp": str(now),
            "mode": self.mode,
            "data_mode": self.data_mode,
            "execution_mode": self.execution_mode,
            "paper_trading": self.paper_trading,
            "live_orders_enabled": self.live_orders_enabled,
            "uptime_sec": round(time.monotonic() - self._started, 3),
            "feed_health": {
                "state": health.state,
                "allow_new_signals": health.allow_new_signals,
                "positions_preserved": health.positions_preserved,
                "seconds_since_last_tick": health.seconds_since_last_tick,
                "last_tick_recv_ts": health.last_tick_recv_ts,
                "last_tick_exchange_ts": health.last_tick_exchange_ts,
                "stale_episodes": health.stale_episodes,
                "reconnects": health.reconnects,
                "resumed_episodes": health.resumed_episodes,
                "invalid_ticks": health.invalid_ticks,
                "stale_timeout_sec": health.stale_timeout_sec,
            },
            "latency": self.latency.snapshot(),
            "counters": counters,
            "recent_feed_transitions": states,
        }

    def write_snapshot(self, path: str) -> None:
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(self.snapshot(), handle, indent=2, default=str)
            os.replace(tmp, path)
        except Exception as exc:
            _log.warning("[ops] snapshot write failed: %s", exc)

    def log_summary(self) -> Dict[str, Any]:
        snap = self.snapshot()
        lat = snap["latency"]
        parts = []
        for stage, stats in lat.items():
            parts.append(
                f"{stage}[n={stats.get('samples', 0)} "
                f"p50={_fmt(stats.get('p50'))} p95={_fmt(stats.get('p95'))} "
                f"p99={_fmt(stats.get('p99'))}]"
            )
        self._emit(
            "summary | data_mode=%s execution_mode=%s paper=%s live_orders=%s "
            "feed=%s counters=%s latency=%s"
            % (
                self.data_mode, self.execution_mode, self.paper_trading,
                self.live_orders_enabled, snap["feed_health"]["state"],
                json.dumps(snap["counters"], sort_keys=True),
                " ".join(parts) if parts else "none",
            )
        )
        return snap


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}ms"
