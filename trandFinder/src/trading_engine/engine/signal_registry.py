"""Persistent signal identity, dedup and lifecycle registry (Section 18).

Signals get a deterministic identity derived from
``(symbol, timeframe, direction, bar timestamp, trigger/entry price, kind)``
so the same market event can never be minted twice - not by retries, not by
reconnects and not after a process restart. The registry stores lifecycle
history in a single atomically-replaced JSON file in the session directory.

It is additive state: the optionChain bridge still reads only
``execution_state_<date>.json``; this registry never sends orders.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

_log = logging.getLogger(__name__)

REGISTRY_VERSION = 1


def deterministic_signal_id(symbol: str, timeframe: str, direction: str,
                            bar_ts: Any, price: Any = None,
                            kind: str = "signal") -> str:
    payload = "|".join([
        str(kind), str(symbol or ""), str(timeframe or ""),
        str(direction or "").upper(),
        str(bar_ts or ""), "" if price is None else f"{float(price):.6f}",
    ])
    return "SIG-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


LIFECYCLE_TRANSITIONS: Dict[str, set] = {
    "WATCH": {"READY", "REJECTED", "EXPIRED"},
    "READY": {"TRIGGERED", "REJECTED", "EXPIRED"},
    "TRIGGERED": {"CONFIRMED", "REJECTED", "EXPIRED"},
    "CONFIRMED": {"OPEN", "CLOSED", "REJECTED", "EXPIRED"},
    "OPEN": {"CLOSED"},
    "REJECTED": set(),
    "EXPIRED": set(),
    "CLOSED": set(),
}


@dataclass
class SignalRecord:
    signal_id: str
    symbol: str
    timeframe: str
    direction: str
    bar_ts: str
    state: str
    source: str = "confirmed"
    mode: str = "paper"
    trigger_price: Optional[float] = None
    entry_price: Optional[float] = None
    exit_price: Optional[float] = None
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    created_at: str = ""
    updated_at: str = ""
    fingerprint: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SignalRegistry:
    """Thread-safe atomically-persisted signal lifecycle store."""

    def __init__(self, path: str, *, mode: str = "paper", symbol: str = "",
                 clock=None):
        self.path = str(path)
        self.mode = str(mode or "paper")
        self.symbol = str(symbol or "")
        self._clock = clock
        self._lock = threading.RLock()
        self.signals: Dict[str, SignalRecord] = {}
        self.duplicates_suppressed = 0
        self.invalid_transitions = 0
        self.load_errors = 0
        self._load()

    def _now(self) -> str:
        if self._clock is not None:
            try:
                return str(self._clock())
            except Exception:
                pass
        return _now_iso()

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            raw = data.get("signals", {}) if isinstance(data, dict) else {}
            for sid, rec in raw.items():
                try:
                    self.signals[sid] = SignalRecord(**rec)
                except Exception:
                    continue
        except Exception as exc:
            self.load_errors += 1
            _log.warning("[signal-registry] cannot load %s: %s", self.path, exc)

    def save(self) -> None:
        with self._lock:
            payload = {
                "version": REGISTRY_VERSION,
                "mode": self.mode,
                "updated_at": self._now(),
                "duplicates_suppressed": self.duplicates_suppressed,
                "invalid_transitions": self.invalid_transitions,
                "signals": {sid: rec.to_dict() for sid, rec in self.signals.items()},
            }
            parent = os.path.dirname(self.path) or "."
            os.makedirs(parent, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".signal_registry_", suffix=".tmp", dir=parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2, default=str)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

    # ------------------------------------------------------------------
    # registration / lifecycle
    # ------------------------------------------------------------------
    @staticmethod
    def _fingerprint(symbol: str, timeframe: str, direction: str, bar_ts: Any,
                     price: Any, state: str) -> str:
        raw = f"{symbol}|{timeframe}|{direction}|{bar_ts}|{price}|{state}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def register(self, *, signal_id: Optional[str] = None, symbol: Optional[str] = None,
                 timeframe: str = "1min", direction: str = "", bar_ts: Any = "",
                 state: str = "CONFIRMED", source: str = "confirmed",
                 trigger_price: Any = None, entry_price: Any = None,
                 stop_loss: Any = None, target: Any = None,
                 metadata: Optional[Dict[str, Any]] = None) -> Tuple[SignalRecord, bool]:
        """Idempotently register a signal. Returns ``(record, created)``.

        A second registration with the same identity returns the existing
        record unchanged (``created=False``) and increments
        ``duplicates_suppressed`` - this is what makes restarts/retries safe.
        """
        with self._lock:
            direction_u = str(direction or "").upper()
            sid = signal_id or deterministic_signal_id(
                symbol or self.symbol, timeframe, direction_u, bar_ts,
                trigger_price if trigger_price is not None else entry_price,
            )
            existing = self.signals.get(sid)
            if existing is not None:
                self.duplicates_suppressed += 1
                return existing, False

            now = self._now()
            rec = SignalRecord(
                signal_id=sid,
                symbol=str(symbol or self.symbol),
                timeframe=str(timeframe),
                direction=direction_u,
                bar_ts=str(bar_ts),
                state=str(state).upper(),
                source=str(source),
                mode=self.mode,
                trigger_price=_opt_float(trigger_price),
                entry_price=_opt_float(entry_price),
                stop_loss=_opt_float(stop_loss),
                target=_opt_float(target),
                created_at=now,
                updated_at=now,
                fingerprint=self._fingerprint(
                    symbol or self.symbol, timeframe, direction_u, bar_ts,
                    trigger_price if trigger_price is not None else entry_price,
                    str(state).upper()),
                history=[{"state": str(state).upper(), "at": now, "reason": "registered"}],
                metadata=dict(metadata or {}),
            )
            self.signals[sid] = rec
            return rec, True

    def transition(self, signal_id: str, state: str, *, price: Any = None,
                   timestamp: Any = None, reason: str = "",
                   entry_price: Any = None, exit_price: Any = None,
                   stop_loss: Any = None, target: Any = None,
                   metadata: Optional[Dict[str, Any]] = None) -> Tuple[Optional[SignalRecord], bool]:
        """Apply a lifecycle transition; duplicates are no-ops."""
        next_state = str(state or "").upper()
        with self._lock:
            rec = self.signals.get(signal_id)
            if rec is None:
                return None, False
            current = rec.state
            if next_state == current:
                self.duplicates_suppressed += 1
                return rec, False
            allowed = LIFECYCLE_TRANSITIONS.get(current, set())
            if next_state not in allowed:
                # A duplicate/replayed older event must not corrupt lifecycle.
                earlier_states = {"WATCH", "READY", "TRIGGERED", "CONFIRMED", "OPEN"}
                if next_state in earlier_states and _state_rank(next_state) < _state_rank(current):
                    self.duplicates_suppressed += 1
                    return rec, False
                self.invalid_transitions += 1
                _log.warning("[signal-registry] invalid transition %s: %s -> %s",
                             signal_id, current, next_state)
                return rec, False

            when = str(timestamp) if timestamp is not None else self._now()
            rec.state = next_state
            rec.updated_at = self._now()
            if entry_price is not None:
                rec.entry_price = _opt_float(entry_price)
            if exit_price is not None:
                rec.exit_price = _opt_float(exit_price)
            if stop_loss is not None:
                rec.stop_loss = _opt_float(stop_loss)
            if target is not None:
                rec.target = _opt_float(target)
            if metadata:
                rec.metadata.update(metadata)
            rec.history.append({
                "state": next_state, "at": when, "price": _opt_float(price),
                "reason": str(reason or ""),
            })
            return rec, True

    def ingest_early_entry_events(self, events: Iterable[Any]) -> int:
        """Ingest ``EarlyEntryEvent`` objects/dicts; returns changed count."""
        changed = 0
        with self._lock:
            for ev in events or []:
                if hasattr(ev, "to_dict"):
                    data = ev.to_dict()
                elif isinstance(ev, dict):
                    data = dict(ev)
                else:
                    continue
                sid = str(data.get("signal_id") or "")
                if not sid:
                    continue
                state = str(data.get("state") or "").upper()
                direction = str(data.get("direction") or "").upper()
                if sid not in self.signals:
                    if state not in ("WATCH", "READY"):
                        # A CONFIRMED/TRIGGERED event that arrives without
                        # earlier history (e.g. restart mid-episode) can be
                        # registered directly at its current state.
                        pass
                    self.register(
                        signal_id=sid, timeframe=str(data.get("timeframe") or ""),
                        direction=direction, bar_ts=str(data.get("timestamp") or ""),
                        state=state, source="early",
                        trigger_price=data.get("trigger_price"),
                        entry_price=data.get("price") if state in ("TRIGGERED", "CONFIRMED") else None,
                        stop_loss=data.get("stop_loss"), target=data.get("target"),
                        metadata={"completed_candle": data.get("completed_candle"),
                                  "provisional": data.get("provisional"),
                                  "reason": data.get("reason")},
                    )
                    changed += 1
                else:
                    _, did = self.transition(
                        sid, state, price=data.get("price"),
                        timestamp=data.get("timestamp"), reason=str(data.get("reason") or ""),
                        entry_price=data.get("price") if state in ("TRIGGERED", "CONFIRMED") else None,
                    )
                    changed += int(did)
            if changed:
                self.save()
        return changed

    def sync_execution_state(self, state: Dict[str, Any]) -> int:
        """Track positions/signals published to execution_state.

        Identity is deterministic on position/signal keys, so re-reading the
        same ledger after a restart cannot duplicate or reopen them.
        """
        changed = 0
        with self._lock:
            for pos in state.get("open_positions") or []:
                sid = _position_signal_id(pos, closed=False)
                if sid in self.signals:
                    rec = self.signals[sid]
                    if rec.state not in ("OPEN", "CLOSED"):
                        _, did = self.transition(
                            sid, "OPEN", entry_price=pos.get("entry_price"),
                            reason="ledger_published", metadata={"preset": pos.get("preset", "")})
                        changed += int(did)
                    else:
                        self.duplicates_suppressed += 1
                    if rec.state == "OPEN":
                        rec.metadata["unrealized_pnl"] = pos.get("unrealized_pnl")
                        rec.metadata["preset"] = pos.get("preset", "")
                    continue
                _, created = self.register(
                    signal_id=sid, timeframe=str(pos.get("best_tf", "")),
                    direction=str(pos.get("direction", "")),
                    bar_ts=str(pos.get("entry_time", "")), state="OPEN",
                    source="execution_state",
                    entry_price=pos.get("entry_price"),
                    metadata={
                        "preset": pos.get("preset", ""),
                        "label": pos.get("label", ""),
                        "pattern": pos.get("pattern", ""),
                        "unrealized_pnl": pos.get("unrealized_pnl"),
                    },
                )
                changed += int(created)

            for pos in state.get("closed_positions") or []:
                sid = _position_signal_id(pos, closed=False)
                if sid not in self.signals:
                    self.register(
                        signal_id=sid, timeframe=str(pos.get("best_tf", "")),
                        direction=str(pos.get("direction", "")),
                        bar_ts=str(pos.get("entry_time", "")), state="OPEN",
                        source="execution_state",
                        entry_price=pos.get("entry_price"),
                        metadata={"preset": pos.get("preset", "")},
                    )
                    changed += 1
                rec = self.signals[sid]
                if rec.state != "CLOSED":
                    _, did = self.transition(
                        sid, "CLOSED", exit_price=pos.get("exit_price"),
                        timestamp=pos.get("exit_time"),
                        reason=str(pos.get("exit_reason", "ledger_close")),
                        metadata={
                            "realized_pnl": pos.get("realized_pnl"),
                            "preset": pos.get("preset", ""),
                        },
                    )
                    changed += int(did)
                else:
                    self.duplicates_suppressed += 1

            for sig in state.get("executed_signals") or []:
                key = str(sig.get("key") or "")
                if not key:
                    continue
                sid = "SIG-" + hashlib.sha256(
                    ("exec:" + key).encode("utf-8")).hexdigest()[:20]
                if sid in self.signals:
                    self.duplicates_suppressed += 1
                    continue
                self.register(
                    signal_id=sid,
                    timeframe=str(sig.get("best_tf", "")),
                    direction="",
                    bar_ts=key.split("|")[0] if "|" in key else key,
                    state="CONFIRMED", source="execution_state",
                    entry_price=None,
                    metadata={"preset": sig.get("preset", ""), "key": key,
                              "total_pnl": sig.get("total_pnl")},
                )
                changed += 1
            if changed:
                self.save()
        return changed

    def get(self, signal_id: str) -> Optional[SignalRecord]:
        with self._lock:
            return self.signals.get(signal_id)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for r in self.signals.values()
                       if r.state in ("WATCH", "READY", "TRIGGERED", "CONFIRMED", "OPEN"))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "path": self.path,
                "mode": self.mode,
                "count": len(self.signals),
                "active": self.active_count(),
                "duplicates_suppressed": self.duplicates_suppressed,
                "invalid_transitions": self.invalid_transitions,
                "states": {
                    state: sum(1 for r in self.signals.values() if r.state == state)
                    for state in ("WATCH", "READY", "TRIGGERED", "CONFIRMED",
                                  "REJECTED", "EXPIRED", "OPEN", "CLOSED")
                },
            }


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    return out


def _state_rank(state: str) -> int:
    order = ["WATCH", "READY", "TRIGGERED", "CONFIRMED", "OPEN", "CLOSED"]
    try:
        return order.index(state)
    except ValueError:
        return 99


def _position_signal_id(pos: Dict[str, Any], closed: bool = False) -> str:
    entry_time = str(pos.get("entry_time") or pos.get("created_at") or "")
    entry_price = pos.get("entry_price")
    direction = str(pos.get("direction") or "").upper()
    return deterministic_signal_id(
        pos.get("symbol", ""), str(pos.get("best_tf", "")), direction,
        entry_time, entry_price, kind="position",
    )
