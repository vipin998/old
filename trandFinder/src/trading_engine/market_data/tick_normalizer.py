"""Unified tick normalization and stream hygiene (Section 18).

LIVE (Dhan WebSocket) and HISTORICAL replay both feed the SAME downstream
pipeline. This module is the single place where incoming ticks become a
canonical, timezone-aware event:

* ``recv_ts_ist``   - local receive time (transport metadata only),
* ``exchange_ts``   - exchange event time (never silently replaced by the
                      local computer clock; when the exchange time is missing
                      or unresolvable ``exchange_ts_valid=False`` and the
                      stream guard rejects the tick in Section 18 mode),
* ``ltp`` / ``volume_cum`` / ``ltq`` - validated numbers,
* dedup + out-of-order + stale-timestamp classification.

No strategy logic lives here. The legacy ``LiveFeedClient._normalize`` keeps
its return type (``LiveTick``) and now additionally stamps
``exchange_ts_valid`` so callers can distinguish fallback timestamps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Set, Tuple

import math

import pandas as pd

from trading_engine.utils.timezone import IST


@dataclass(frozen=True)
class NormalizedTick:
    """Canonical tick event shared by live and replay transports."""

    recv_ts_ist: pd.Timestamp
    exchange_ts: Optional[pd.Timestamp]
    exchange_ts_valid: bool
    ltp: float
    volume_cum: Optional[float]
    ltq: Optional[float]
    packet_type: str
    source: str
    ingest_latency_ms: Optional[float] = None

    def as_live_tick(self):
        """Return a ``LiveTick``-compatible object without losing validity."""
        from trading_engine.market_data.feed_client import LiveTick

        return LiveTick(
            recv_ts_ist=self.recv_ts_ist,
            exchange_ts=self.exchange_ts if self.exchange_ts is not None else self.recv_ts_ist,
            ltp=self.ltp,
            volume_cum=self.volume_cum,
            ltq=self.ltq,
            open_day=None,
            high_day=None,
            low_day=None,
            close_prev=None,
            packet_type=self.packet_type,
            exchange_ts_valid=self.exchange_ts_valid,
        )


@dataclass(frozen=True)
class TickDecision:
    accepted: bool
    reason: str
    tick: Optional[NormalizedTick] = None


def _to_ist(value: Any) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return None
        ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            return ts.tz_localize(IST)
        return ts.tz_convert(IST)
    except Exception:
        return None


def _finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def resolve_exchange_ts(ltt: Any, recv: pd.Timestamp) -> Tuple[pd.Timestamp, bool]:
    """Resolve Dhan's time-only ``LTT`` field to an aware IST timestamp.

    Returns ``(timestamp, valid)``. Different DhanHQ SDK / feed versions render
    ``LTT`` either as IST wall-clock time or as UTC wall-clock time. Both
    interpretations are built and the candidate closest to ``recv`` within a
    six-hour window wins. When no interpretation is plausible the function
    returns ``(recv, False)``: the caller MUST treat ``valid=False`` as
    "exchange time unknown" and never use the local clock as the event time.
    """
    text = str(ltt or "").strip()
    if not text:
        return recv, False
    try:
        from datetime import datetime, timedelta

        parsed = None
        for fmt in (
            "%H:%M:%S", "%H:%M:%S.%f", "%H:%M",
            "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%d",
        ):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                parsed = None
        if parsed is None:
            return recv, False

        window = 6 * 3600
        if parsed.tzinfo is not None:
            # Explicit offset in the string: trust it (converted to IST).
            ts = pd.Timestamp(parsed).tz_convert(IST)
            candidates = [ts] if abs((ts - recv).total_seconds()) <= window else []
        elif parsed.year == 1900 and parsed.month == 1 and parsed.day == 1:
            # Time-only string. Different DhanHQ SDK / feed versions render
            # LTT either as IST wall-clock time or as UTC wall-clock time:
            # build both interpretations (and neighbouring dates so a tick
            # around midnight still resolves) and keep the candidates within
            # the six-hour sanity window of the receive time.
            candidates = []
            for offset in (-1, 0, 1):
                day = recv.date() + timedelta(days=offset)
                base = datetime.combine(day, parsed.time())
                for candidate in (
                    pd.Timestamp(base).tz_localize(IST),
                    pd.Timestamp(base).tz_localize("UTC").tz_convert(IST),
                ):
                    if abs((candidate - recv).total_seconds()) <= window:
                        candidates.append(candidate)
        else:
            # Full naive datetime: same IST-vs-UTC wall-clock ambiguity.
            naive = parsed.replace(tzinfo=None)
            candidates = []
            for candidate in (
                pd.Timestamp(naive).tz_localize(IST),
                pd.Timestamp(naive).tz_localize("UTC").tz_convert(IST),
            ):
                if abs((candidate - recv).total_seconds()) <= window:
                    candidates.append(candidate)
        if candidates:
            best = min(candidates, key=lambda c: abs((c - recv).total_seconds()))
            return best, True
    except Exception:
        pass
    return recv, False


class TickNormalizer:
    """Stateless conversion from transport ticks/dicts to ``NormalizedTick``."""

    def __init__(self, strict_exchange_time: bool = True):
        self.strict_exchange_time = bool(strict_exchange_time)

    def normalize(self, raw: Any, *, recv_ts: Any = None,
                  source: str = "live") -> TickDecision:
        if raw is None:
            return TickDecision(False, "empty")

        if isinstance(raw, dict):
            recv = _to_ist(recv_ts or raw.get("recv_ts_ist") or raw.get("recv_ts"))
            ltp = _finite_float(raw.get("ltp", raw.get("LTP")))
            volume_cum = _finite_float(raw.get("volume_cum", raw.get("volume")))
            ltq = _finite_float(raw.get("ltq", raw.get("LTQ")))
            packet_type = str(raw.get("packet_type") or raw.get("type") or "Quote Data")
            exchange_raw = raw.get("exchange_ts")
            ltt = raw.get("LTT")
            has_exchange_ts = exchange_raw is not None
        else:
            recv = _to_ist(recv_ts if recv_ts is not None else getattr(raw, "recv_ts_ist", None))
            ltp = _finite_float(getattr(raw, "ltp", None))
            volume_cum = _finite_float(getattr(raw, "volume_cum", None))
            ltq = _finite_float(getattr(raw, "ltq", None))
            packet_type = str(getattr(raw, "packet_type", "Quote Data") or "Quote Data")
            exchange_raw = getattr(raw, "exchange_ts", None)
            ltt = None
            has_exchange_ts = exchange_raw is not None

        if ltp is None or ltp <= 0:
            return TickDecision(False, "invalid_ltp")

        exchange_valid = getattr(raw, "exchange_ts_valid", None) if not isinstance(raw, dict) else raw.get("exchange_ts_valid")
        exchange_ts = None
        if has_exchange_ts:
            exchange_ts = _to_ist(exchange_raw)
            if exchange_ts is not None:
                if exchange_valid is None:
                    exchange_valid = True
            else:
                exchange_valid = False
        else:
            exchange_valid = False

        if exchange_ts is None and ltt is not None:
            if recv is None:
                return TickDecision(False, "missing_recv_ts")
            exchange_ts, exchange_valid = resolve_exchange_ts(ltt, recv)
        elif exchange_ts is not None and exchange_valid is None:
            exchange_valid = True

        if recv is None:
            # In live transport recv is always generated at packet arrival; for
            # replay it is present in the recorded CSV. Missing receive time is
            # transport failure, not an excuse to fabricate event time.
            return TickDecision(False, "missing_recv_ts")

        if exchange_ts is None:
            exchange_ts = recv
            exchange_valid = False

        if self.strict_exchange_time and not exchange_valid:
            return TickDecision(False, "exchange_ts_invalid")

        latency_ms = None
        if exchange_valid:
            latency_ms = (recv - exchange_ts).total_seconds() * 1000.0

        return TickDecision(
            True,
            "ok",
            NormalizedTick(
                recv_ts_ist=recv,
                exchange_ts=exchange_ts,
                exchange_ts_valid=bool(exchange_valid),
                ltp=float(ltp),
                volume_cum=volume_cum,
                ltq=ltq,
                packet_type=packet_type,
                source=str(source),
                ingest_latency_ms=latency_ms,
            ),
        )


class TickStreamGuard:
    """Stateful dedup + ordering + exchange-time validity guard.

    Both LIVE and HISTORICAL replay drive ticks through this guard before the
    bar builder/strategy see them. The guard is deterministic given the same
    input sequence (wall-clock receive timestamps are carried as metadata and
    never used for decision ordering).
    """

    def __init__(self, max_recent: int = 8192, strict_exchange_time: bool = True):
        self.normalizer = TickNormalizer(strict_exchange_time=strict_exchange_time)
        self._seen: Set[Tuple] = set()
        self._order: Deque[Tuple] = deque()
        self._max_recent = max(256, int(max_recent))
        self.last_exchange_ts: Optional[pd.Timestamp] = None
        self.last_recv_ts: Optional[pd.Timestamp] = None
        self.accepted = 0
        self.duplicates = 0
        self.out_of_order = 0
        self.rejected = 0
        self.invalid_exchange_time = 0
        self.invalid_ltp = 0
        self.last_reject_reason = ""
        self.latency_samples_ms: list[float] = []

    def observe(self, raw: Any, *, recv_ts: Any = None,
                source: str = "live") -> TickDecision:
        decision = self.normalizer.normalize(raw, recv_ts=recv_ts, source=source)
        if not decision.accepted or decision.tick is None:
            self.rejected += 1
            self.last_reject_reason = decision.reason
            if decision.reason == "exchange_ts_invalid":
                self.invalid_exchange_time += 1
            elif decision.reason == "invalid_ltp":
                self.invalid_ltp += 1
            return decision

        tick = decision.tick
        key = (tick.source, tick.exchange_ts.value, tick.ltp, tick.volume_cum)
        if key in self._seen:
            self.duplicates += 1
            self.last_reject_reason = "duplicate"
            return TickDecision(False, "duplicate", tick)

        if self.last_exchange_ts is not None and tick.exchange_ts < self.last_exchange_ts:
            self.out_of_order += 1
            self.last_reject_reason = "out_of_order"
            return TickDecision(False, "out_of_order", tick)
        if self.last_exchange_ts is not None and tick.exchange_ts == self.last_exchange_ts:
            # Same timestamp with different price/volume: deterministic tie-break
            # keeping arrival order only if the tick is not already seen. It is
            # not "out of order" (equal instant), so accept it.
            pass

        self._seen.add(key)
        self._order.append(key)
        if len(self._order) > self._max_recent:
            self._seen.discard(self._order.popleft())

        if self.last_exchange_ts is None or tick.exchange_ts > self.last_exchange_ts:
            self.last_exchange_ts = tick.exchange_ts
        self.last_recv_ts = tick.recv_ts_ist
        self.accepted += 1
        self.last_reject_reason = ""
        if tick.ingest_latency_ms is not None and tick.ingest_latency_ms >= 0:
            self.latency_samples_ms.append(tick.ingest_latency_ms)
            if len(self.latency_samples_ms) > 10000:
                del self.latency_samples_ms[:5000]
        return decision

    def stats(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "out_of_order": self.out_of_order,
            "rejected": self.rejected,
            "invalid_exchange_time": self.invalid_exchange_time,
            "invalid_ltp": self.invalid_ltp,
            "last_reject_reason": self.last_reject_reason,
            "last_exchange_ts": str(self.last_exchange_ts) if self.last_exchange_ts is not None else "",
        }
