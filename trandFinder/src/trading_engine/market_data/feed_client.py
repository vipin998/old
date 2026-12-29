"""DhanHQ MarketFeed v2 WebSocket client for live-fed backtesting.

The client only receives and normalizes ticks. It never runs the backtest; the
orchestrator drains :attr:`LiveFeedClient.queue` on its own loop.
"""

from __future__ import annotations

import logging
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
from dhanhq import DhanContext, MarketFeed

from trading_engine.config import Config
from trading_engine.utils.timezone import IST, ist_now

_client_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveTick:
    recv_ts_ist: pd.Timestamp
    exchange_ts: pd.Timestamp
    ltp: float
    volume_cum: Optional[float]
    ltq: Optional[float]
    open_day: Optional[float]
    high_day: Optional[float]
    low_day: Optional[float]
    close_prev: Optional[float]
    packet_type: str
    exchange_ts_valid: bool = True


class _TrackedMarketFeed(MarketFeed):
    """MarketFeed subclass that exposes server disconnection codes."""

    def __init__(self, *args, owner=None, **kwargs):
        self._owner = owner
        super().__init__(*args, **kwargs)

    def server_disconnection(self, data):
        code = None
        try:
            code = struct.unpack("<BHBIH", data[0:10])[0][4]
        except Exception:
            pass
        if self._owner is not None:
            self._owner._on_disconnection(code)
        return super().server_disconnection(data)


class LiveFeedClient:
    """Daemon-thread wrapper around DhanHQ MarketFeed v2 with reconnect logic."""

    FATAL_CODES = {
        806: "Data API subscription required - enable Dhan market data APIs",
        807: "Access token expired - refresh DHAN_ACCESS_TOKEN and restart",
        808: "Invalid client ID - check DHAN_CLIENT_ID",
        809: "Authentication failed - check Dhan credentials",
    }

    SEGMENT_CODES = {
        "IDX_I": MarketFeed.IDX,
        "NSE_EQ": MarketFeed.NSE,
        "NSE_FNO": MarketFeed.NSE_FNO,
        "NSE_CURRENCY": MarketFeed.NSE_CURR,
        "BSE_EQ": MarketFeed.BSE,
        "MCX_COMM": MarketFeed.MCX,
        "BSE_CURRENCY": MarketFeed.BSE_CURR,
        "BSE_FNO": MarketFeed.BSE_FNO,
    }

    REQUEST_CODES = {
        "ticker": MarketFeed.Ticker,
        "quote": MarketFeed.Quote,
        "full": MarketFeed.Full,
        "depth": MarketFeed.Quote,  # v2 does not support Depth (19)
    }

    def __init__(self, config, logger=None):
        cfg = Config.load()
        self.client_id = cfg.client_id
        self.access_token = cfg.access_token
        self.security_id = str(cfg.security_id)
        self.exchange_segment = str(cfg.exchange_segment or "IDX_I").strip().upper()
        self.feed_mode = str(getattr(config, "live_feed_feed_mode", "quote") or "quote").lower()

        self._config = config
        self._logger = logger
        self._segment = self._segment_code()
        try:
            queue_max = int(os.getenv("LIVE_FEED_QUEUE_MAX", "200000"))
        except (TypeError, ValueError):
            queue_max = 200000
        self._queue: "queue.Queue[LiveTick]" = queue.Queue(maxsize=max(1000, queue_max))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._feed = None
        self._feed_thread = None

        self._state_lock = threading.Lock()
        self._last_tick_ts: Optional[pd.Timestamp] = None
        self._connect_started: Optional[float] = None
        self._reconnect_attempts = 0
        self._needs_reconnect = False
        self._closing = False
        self._fatal_error: Optional[str] = None
        self._last_disconnect_code: Optional[int] = None
        self._dropped_ticks = 0
        self._received_ticks = 0

        if self.feed_mode == "depth":
            self._log("v2 feed does not support Depth; using Quote instead")
            self.feed_mode = "quote"
        # Dhan v2 never streams Full packets for the index segment; subscribe to
        # Quote instead, otherwise the socket stays open but no data arrives.
        if self.feed_mode == "full" and self._segment == MarketFeed.IDX:
            self._log("index segment has no Full packets; falling back to Quote")
            self.feed_mode = "quote"

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._manager_loop, name="LiveFeedClient", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: Optional[float] = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    @property
    def fatal_error(self) -> Optional[str]:
        with self._state_lock:
            return self._fatal_error

    @property
    def queue(self) -> "queue.Queue[LiveTick]":
        return self._queue

    def drain(self, max_items: Optional[int] = None) -> List[LiveTick]:
        ticks: List[LiveTick] = []
        while max_items is None or len(ticks) < max_items:
            try:
                ticks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return ticks

    def status(self) -> Dict:
        with self._state_lock:
            return {
                "running": self.running,
                "fatal_error": self._fatal_error,
                "last_tick": str(self._last_tick_ts) if self._last_tick_ts else "",
                "received_ticks": self._received_ticks,
                "dropped_ticks": self._dropped_ticks,
                "reconnect_attempts": self._reconnect_attempts,
                "last_disconnect_code": self._last_disconnect_code,
            }

    # ------------------------------------------------------------------
    # manager / reconnect
    # ------------------------------------------------------------------
    def _manager_loop(self) -> None:
        max_attempts = int(getattr(self._config, "live_feed_reconnect_max_attempts", 10) or 10)
        backoff = float(getattr(self._config, "live_feed_reconnect_backoff_sec", 2.0) or 2.0)
        backoff_max = float(getattr(self._config, "live_feed_reconnect_backoff_max_sec", 60.0) or 60.0)

        while not self._stop.is_set():
            with self._state_lock:
                self._needs_reconnect = False
                self._connect_started = time.monotonic()
                self._last_tick_ts = None
            try:
                feed = self._build_feed()
            except Exception as exc:
                message = f"feed construction failed: {exc}"
                self._log(message)
                with self._state_lock:
                    self._fatal_error = message
                feed = None

            if feed is not None:
                self._feed = feed
                try:
                    self._feed_thread = feed.start()
                except Exception as exc:
                    self._log(f"feed start failed: {exc}")
                    self._feed_thread = None

            while not self._stop.is_set():
                if self.fatal_error:
                    break
                if self._needs_reconnect:
                    self._log("disconnect detected; reconnecting")
                    break
                if self._feed_thread is not None and not self._feed_thread.is_alive():
                    self._log("feed thread stopped; reconnecting")
                    break
                if self._is_stale():
                    self._log(
                        f"no ticks for {int(getattr(self._config, 'live_feed_stale_tick_timeout_sec', 30))}s; reconnecting"
                    )
                    break
                self._stop.wait(1.0)

            self._close_feed()

            if self._stop.is_set() or self.fatal_error:
                break

            with self._state_lock:
                self._reconnect_attempts += 1
                attempt = self._reconnect_attempts
            if attempt > max_attempts:
                with self._state_lock:
                    self._fatal_error = f"reconnect attempts exhausted ({max_attempts})"
                self._log(self._fatal_error)
                break
            delay = min(backoff * (2 ** max(0, attempt - 1)), backoff_max)
            self._log(f"reconnect attempt {attempt}/{max_attempts} in {delay:.1f}s")
            self._stop.wait(delay)

        self._close_feed()
        self._log("feed client stopped")

    def _is_stale(self) -> bool:
        timeout = float(getattr(self._config, "live_feed_stale_tick_timeout_sec", 30) or 30)
        with self._state_lock:
            last = self._last_tick_ts
            started = self._connect_started
        now = datetime.now(tz=IST)
        if last is not None:
            return (now - last).total_seconds() > timeout
        if started is None:
            return False
        return (time.monotonic() - started) > timeout

    def _close_feed(self) -> None:
        feed = self._feed
        self._feed = None
        self._feed_thread = None
        if feed is None:
            return
        self._closing = True
        try:
            feed.close_connection()
        except Exception as exc:
            self._log(f"feed close failed: {exc}")
        finally:
            self._closing = False

    # ------------------------------------------------------------------
    # callbacks (SDK thread)
    # ------------------------------------------------------------------
    def _on_connect(self, feed) -> None:
        with self._state_lock:
            self._needs_reconnect = False
            self._connect_started = time.monotonic()
        _client_log.debug("[feed] connected | segment=%s security_id=%s feed_mode=%s",
                          self.exchange_segment, self.security_id, self.feed_mode)
        self._log("connected to Dhan market feed v2")

    def _on_message(self, feed, message) -> None:
        tick = self._normalize(message)
        if tick is None:
            return
        with self._state_lock:
            self._last_tick_ts = tick.recv_ts_ist
            self._received_ticks += 1
            self._reconnect_attempts = 0
            received = self._received_ticks
        if received == 1 or received % 500 == 0:
            _client_log.debug("[feed] ticks received=%d | ltp=%s", received, tick.ltp)
        try:
            self._queue.put_nowait(tick)
        except queue.Full:
            with self._state_lock:
                self._dropped_ticks += 1
            if self._dropped_ticks == 1 or self._dropped_ticks % 500 == 0:
                _client_log.debug("[feed] tick queue full - dropped=%d", self._dropped_ticks)

    def _on_error(self, feed, error) -> None:
        if self._closing:
            return
        self._log(f"feed error: {type(error).__name__}: {error}")
        with self._state_lock:
            self._needs_reconnect = True

    def _on_close(self, feed) -> None:
        if self._closing or self._stop.is_set():
            return
        with self._state_lock:
            self._needs_reconnect = True

    def _on_disconnection(self, code: Optional[int]) -> None:
        with self._state_lock:
            self._last_disconnect_code = code
        _client_log.debug("[feed] disconnected | code=%s fatal=%s", code,
                          code in self.FATAL_CODES)
        if code in self.FATAL_CODES:
            message = f"feed disconnected [{code}]: {self.FATAL_CODES[code]}"
            with self._state_lock:
                self._fatal_error = message
            self._log(message)
        elif code == 805:
            self._log("feed disconnected [805]: active websocket connection limit exceeded")
            with self._state_lock:
                self._needs_reconnect = True
        elif code is not None:
            self._log(f"feed disconnected [{code}]")
            with self._state_lock:
                self._needs_reconnect = True

    # ------------------------------------------------------------------
    # normalization
    # ------------------------------------------------------------------
    def _normalize(self, message) -> Optional[LiveTick]:
        if not isinstance(message, dict):
            return None
        packet_type = str(message.get("type", ""))
        if packet_type not in ("Quote Data", "Full Data", "Ticker Data"):
            return None

        security_id = message.get("security_id")
        if security_id is not None and str(security_id) != self.security_id:
            return None

        try:
            ltp = float(message.get("LTP"))
        except (TypeError, ValueError):
            return None

        recv = pd.Timestamp(ist_now())
        exchange_ts = self._parse_exchange_ts(message.get("LTT"), recv)

        def _float(key):
            value = message.get(key)
            if value is None:
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        def _int(key):
            value = message.get(key)
            if value is None:
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        volume_cum = _int("volume")
        ltq = _int("LTQ")
        if ltq is None and packet_type == "Ticker Data":
            ltq = None

        return LiveTick(
            recv_ts_ist=recv,
            exchange_ts=exchange_ts,
            ltp=ltp,
            volume_cum=volume_cum,
            ltq=ltq,
            open_day=_float("open"),
            high_day=_float("high"),
            low_day=_float("low"),
            close_prev=_float("close"),
            packet_type=packet_type,
        )

    @staticmethod
    def _parse_exchange_ts(ltt, recv: pd.Timestamp) -> pd.Timestamp:
        """Resolve Dhan's time-only ``LTT`` field to a timezone-aware timestamp.

        Different DhanHQ SDK / feed versions render ``LTT`` either as IST
        wall-clock time or as UTC wall-clock time (the plan doc specifies UTC;
        older captures contain IST). Build both interpretations and keep the
        one closest to the receive timestamp, rejecting anything more than six
        hours away so a stale/duplicate tick falls back to ``recv``.
        """
        if not ltt:
            return recv
        try:
            t = datetime.strptime(str(ltt), "%H:%M:%S").time()
            base = datetime.combine(recv.date(), t)
            ist_candidate = pd.Timestamp(base).tz_localize(IST)
            utc_candidate = pd.Timestamp(base).tz_localize("UTC").tz_convert(IST)
            candidates = [
                candidate
                for candidate in (ist_candidate, utc_candidate)
                if abs((candidate - recv).total_seconds()) <= 6 * 3600
            ]
            if candidates:
                return min(
                    candidates,
                    key=lambda candidate: abs((candidate - recv).total_seconds()),
                )
        except Exception:
            pass
        return recv

    # ------------------------------------------------------------------
    # feed construction
    # ------------------------------------------------------------------
    def _build_feed(self):
        segment_code = self._segment
        request_code = self.REQUEST_CODES.get(self.feed_mode, MarketFeed.Quote)
        context = DhanContext(self.client_id, self.access_token)
        return _TrackedMarketFeed(
            context,
            [(segment_code, self.security_id, request_code)],
            version="v2",
            owner=self,
            on_connect=self._on_connect,
            on_message=self._on_message,
            on_close=self._on_close,
            on_error=self._on_error,
        )

    def _segment_code(self) -> int:
        if self.exchange_segment.isdigit():
            return int(self.exchange_segment)
        code = self.SEGMENT_CODES.get(self.exchange_segment)
        if code is None:
            raise ValueError(f"Unsupported DHAN_EXCHANGE_SEGMENT: {self.exchange_segment}")
        return code

    def _log(self, message: str) -> None:
        if self._logger is not None:
            try:
                self._logger(message)
                return
            except Exception:
                pass
        print(f"  [LIVE-FEED] {message}")
