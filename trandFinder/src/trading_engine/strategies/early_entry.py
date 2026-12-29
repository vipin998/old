"""Event-driven early-entry state machine (Section 18).

States: ``WATCH`` -> ``READY`` -> ``TRIGGERED`` -> ``CONFIRMED`` with
``REJECTED`` / ``EXPIRED`` terminal outcomes.

Rules enforced by this single shared implementation (LIVE, HISTORICAL replay
and PAPER all call the same object):

* confirmed-entry decisions use COMPLETED candles only (``completed=True``);
* early-entry may trigger on forming/provisional state
  (``completed=False``) when ``allow_provisional`` is enabled;
* a provisional trigger is NEVER ``CONFIRMED`` until a completed candle
  confirms it; if the completed candle fails confirmation it is ``REJECTED``;
* warm-up readiness gates arming (``ready_confirmed`` for completed path,
  ``ready_early`` for provisional path);
* every transition has a deterministic event id derived from the candidate
  (symbol/timeframe/direction/ready-bar timestamp), so a reconnect or process
  restart cannot mint duplicate signal identities.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd


class EarlyEntryState(str, Enum):
    WATCH = "WATCH"
    READY = "READY"
    TRIGGERED = "TRIGGERED"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


TERMINAL_STATES = {
    EarlyEntryState.CONFIRMED,
    EarlyEntryState.REJECTED,
    EarlyEntryState.EXPIRED,
}

ALLOWED_TRANSITIONS = {
    None: {EarlyEntryState.WATCH, EarlyEntryState.READY},
    EarlyEntryState.WATCH: {
        EarlyEntryState.READY, EarlyEntryState.WATCH,
        EarlyEntryState.REJECTED, EarlyEntryState.EXPIRED,
    },
    EarlyEntryState.READY: {
        EarlyEntryState.READY, EarlyEntryState.TRIGGERED,
        EarlyEntryState.REJECTED, EarlyEntryState.EXPIRED,
    },
    EarlyEntryState.TRIGGERED: {
        EarlyEntryState.TRIGGERED, EarlyEntryState.CONFIRMED,
        EarlyEntryState.REJECTED, EarlyEntryState.EXPIRED,
    },
}


@dataclass
class EarlyEntryEvent:
    signal_id: str
    symbol: str
    timeframe: str
    direction: str
    state: str
    previous_state: str
    timestamp: Any
    price: float
    trigger_price: float
    stop_loss: Optional[float]
    target: Optional[float]
    completed_candle: bool
    provisional: bool
    reason: str
    sequence: int

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["timestamp"] = str(self.timestamp)
        return out


@dataclass
class _Candidate:
    signal_id: str
    direction: str
    trigger_price: float
    stop_loss: float
    target: float
    ready_ts: Any
    state: str = "READY"
    age_completed_bars: int = 0
    triggered_provisional: bool = False
    created_snapshot: Dict[str, Any] = field(default_factory=dict)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default


def _candidate_id(symbol: str, timeframe: str, direction: str,
                  ready_ts: Any, trigger_price: float) -> str:
    payload = "|".join([
        "early", str(symbol), str(timeframe), str(direction),
        str(ready_ts), f"{float(trigger_price):.6f}",
    ])
    return "EE-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class EarlyEntryStateMachine:
    def __init__(self, symbol: str = "NIFTY", timeframe: str = "1min", *,
                 allow_provisional: bool = True,
                 expiry_bars: int = 3,
                 watch_score: float = 0.15,
                 ready_score: float = 0.25,
                 reject_score: float = 0.05,
                 trigger_buffer_atr: float = 0.05,
                 stop_atr: float = 1.5,
                 target_atr: float = 2.0,
                 enabled: bool = True):
        self.symbol = str(symbol)
        self.timeframe = str(timeframe)
        self.allow_provisional = bool(allow_provisional)
        self.expiry_bars = max(1, int(expiry_bars or 3))
        self.watch_score = float(watch_score)
        self.ready_score = float(ready_score)
        self.reject_score = float(reject_score)
        self.trigger_buffer_atr = float(trigger_buffer_atr)
        self.stop_atr = float(stop_atr)
        self.target_atr = float(target_atr)
        self.enabled = bool(enabled)
        self.candidate: Optional[_Candidate] = None
        self.last_state: Optional[str] = None
        self._watch_direction: Optional[str] = None
        self._watch_since: Any = None
        self._watch_signal_id: Optional[str] = None
        self._last_completed_ts: Optional[str] = None
        self.history: List[EarlyEntryEvent] = []
        self._sequence = 0
        self.transition_counts: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _emit(self, state: str, prev: Optional[str],
              snapshot: Dict[str, Any], *, signal_id: str, direction: str,
              price: float, trigger: float, sl: Optional[float],
              target: Optional[float], completed: bool,
              reason: str) -> EarlyEntryEvent:
        self._sequence += 1
        event = EarlyEntryEvent(
            signal_id=signal_id,
            symbol=self.symbol,
            timeframe=self.timeframe,
            direction=direction,
            state=state,
            previous_state=prev or "",
            timestamp=snapshot.get("datetime"),
            price=float(price),
            trigger_price=float(trigger),
            stop_loss=sl,
            target=target,
            completed_candle=bool(completed),
            provisional=not bool(completed),
            reason=reason,
            sequence=self._sequence,
        )
        self.history.append(event)
        self.last_state = state
        self.transition_counts[state] = self.transition_counts.get(state, 0) + 1
        return event

    def _setup_direction(self, snap: Dict[str, Any]):
        score = _safe_float(snap.get("early_score"))
        direction = int(snap.get("direction_bias", 0) or 0)
        if direction == 0:
            if score > 0:
                direction = 1
            elif score < 0:
                direction = -1
        ema_fast = _safe_float(snap.get("ema_fast"))
        ema_slow = _safe_float(snap.get("ema_slow"))
        if direction > 0 and ema_fast < ema_slow:
            direction = 0
        if direction < 0 and ema_fast > ema_slow:
            direction = 0
        return direction, score

    def _ready_level(self, snap: Dict[str, Any], direction: int):
        close = _safe_float(snap.get("close"))
        atr = max(_safe_float(snap.get("atr")), 0.01)
        prior_high = _safe_float(snap.get("prior_high"), close)
        prior_low = _safe_float(snap.get("prior_low"), close)
        buffer = max(0.0, self.trigger_buffer_atr * atr)
        if direction > 0:
            trigger = (prior_high if prior_high > 0 else close) + buffer
            if trigger <= close:
                trigger = close + buffer
            stop = trigger - atr * self.stop_atr
            target = trigger + atr * self.target_atr
        else:
            trigger = (prior_low if prior_low > 0 else close) - buffer
            if trigger >= close:
                trigger = close - buffer
            stop = trigger + atr * self.stop_atr
            target = trigger - atr * self.target_atr
        return float(trigger), float(stop), float(target)

    def _invalidation_reason(self, snap: Dict[str, Any], cand: _Candidate,
                             completed: bool) -> Optional[str]:
        direction, score = self._setup_direction(snap)
        if cand.direction == "LONG" and direction < 0:
            return "direction_flip"
        if cand.direction == "SHORT" and direction > 0:
            return "direction_flip"
        signed_score = score if cand.direction == "LONG" else -score
        if signed_score < self.reject_score:
            return "score_invalidated"
        if completed and snap.get("regime") == "RANGE":
            return "range_regime"
        return None

    def _crossed(self, cand: _Candidate, close: float) -> bool:
        if cand.direction == "LONG":
            return close >= cand.trigger_price
        return close <= cand.trigger_price

    def _clear_watch(self) -> None:
        self._watch_direction = None
        self._watch_since = None
        self._watch_signal_id = None

    def _create_candidate(self, snapshot: Dict[str, Any], direction: int,
                          close: float, *, completed: bool,
                          prev_state: Optional[str]) -> List[EarlyEntryEvent]:
        direction_text = "LONG" if direction > 0 else "SHORT"
        trigger, sl, target = self._ready_level(snapshot, direction)
        reuse_watch = (
            prev_state == EarlyEntryState.WATCH.value
            and self._watch_direction == direction_text
            and self._watch_signal_id
        )
        if reuse_watch:
            # Keep the WATCH identity so the persistent registry observes
            # WATCH -> READY for the same signal rather than two orphans.
            signal_id = self._watch_signal_id
        else:
            signal_id = _candidate_id(self.symbol, self.timeframe, direction_text,
                                      snapshot.get("datetime"), trigger)
        cand = _Candidate(
            signal_id=signal_id, direction=direction_text,
            trigger_price=trigger, stop_loss=sl, target=target,
            ready_ts=snapshot.get("datetime"),
            created_snapshot=dict(snapshot),
        )
        self.candidate = cand
        events = [self._emit(
            EarlyEntryState.READY.value, prev_state, snapshot,
            signal_id=signal_id, direction=direction_text, price=close,
            trigger=trigger, sl=sl, target=target, completed=completed,
            reason="setup_armed_completed" if completed else "setup_armed_provisional",
        )]
        self._clear_watch()
        if self._crossed(cand, close):
            if completed:
                cand.state = EarlyEntryState.TRIGGERED.value
                events.append(self._emit(
                    EarlyEntryState.TRIGGERED.value, EarlyEntryState.READY.value,
                    snapshot, signal_id=signal_id, direction=direction_text,
                    price=close, trigger=trigger, sl=sl, target=target,
                    completed=True, reason="completed_trigger",
                ))
                events.append(self._confirm(cand, snapshot, close))
                self.candidate = None
            elif self.allow_provisional:
                cand.state = EarlyEntryState.TRIGGERED.value
                cand.triggered_provisional = True
                events.append(self._emit(
                    EarlyEntryState.TRIGGERED.value, EarlyEntryState.READY.value,
                    snapshot, signal_id=signal_id, direction=direction_text,
                    price=close, trigger=trigger, sl=sl, target=target,
                    completed=False, reason="provisional_trigger",
                ))
        return events

    def _confirm(self, cand: _Candidate, snapshot: Dict[str, Any],
                 close: float) -> EarlyEntryEvent:
        prev = cand.state
        cand.state = EarlyEntryState.CONFIRMED.value
        return self._emit(
            EarlyEntryState.CONFIRMED.value, prev, snapshot,
            signal_id=cand.signal_id, direction=cand.direction, price=close,
            trigger=cand.trigger_price, sl=cand.stop_loss, target=cand.target,
            completed=True, reason="completed_candle_confirmed",
        )

    def _terminate(self, cand: _Candidate, state: EarlyEntryState,
                   snapshot: Dict[str, Any], close: float, *,
                   completed: bool, reason: str) -> EarlyEntryEvent:
        prev = cand.state
        cand.state = state.value
        return self._emit(
            state.value, prev, snapshot,
            signal_id=cand.signal_id, direction=cand.direction, price=close,
            trigger=cand.trigger_price, sl=cand.stop_loss, target=cand.target,
            completed=completed, reason=reason,
        )

    # ------------------------------------------------------------------
    # public event feed
    # ------------------------------------------------------------------
    def on_update(self, snapshot: Dict[str, Any], *,
                  completed: bool = True) -> List[EarlyEntryEvent]:
        """Feed one confirmed candle (``completed=True``) or a provisional
        forming-bar snapshot (``completed=False``). Returns emitted events."""
        if not self.enabled or not snapshot:
            return []
        completed = bool(completed)
        if completed:
            ts_key = snapshot.get("datetime")
            ts_key = str(ts_key) if ts_key is not None else None
            if ts_key is not None and ts_key == self._last_completed_ts:
                # Same completed candle fed twice: never age or emit twice.
                return []
            self._last_completed_ts = ts_key
            ready_ok = bool(snapshot.get("ready_confirmed", snapshot.get("ready", False)))
        else:
            ready_ok = bool(snapshot.get("ready_early", snapshot.get("ready", False)))
        if not ready_ok:
            return []
        if not completed and not self.allow_provisional:
            return []

        close = _safe_float(snapshot.get("close"))
        direction, score = self._setup_direction(snapshot)
        cand = self.candidate

        if cand is not None:
            if completed:
                cand.age_completed_bars += 1

            if cand.state == EarlyEntryState.READY.value:
                invalidation = self._invalidation_reason(snapshot, cand, completed)
                if invalidation:
                    event = self._terminate(cand, EarlyEntryState.REJECTED, snapshot,
                                            close, completed=completed,
                                            reason=invalidation)
                    self.candidate = None
                    return [event]
                if completed and cand.age_completed_bars >= self.expiry_bars:
                    event = self._terminate(cand, EarlyEntryState.EXPIRED, snapshot,
                                            close, completed=True,
                                            reason="expiry_without_trigger")
                    self.candidate = None
                    return [event]
                if self._crossed(cand, close):
                    cand.state = EarlyEntryState.TRIGGERED.value
                    events = [self._emit(
                        EarlyEntryState.TRIGGERED.value, EarlyEntryState.READY.value,
                        snapshot, signal_id=cand.signal_id, direction=cand.direction,
                        price=close, trigger=cand.trigger_price,
                        sl=cand.stop_loss, target=cand.target,
                        completed=completed,
                        reason="completed_trigger" if completed else "provisional_trigger",
                    )]
                    if completed:
                        events.append(self._confirm(cand, snapshot, close))
                        self.candidate = None
                    else:
                        cand.triggered_provisional = True
                    return events
                return []

            if cand.state == EarlyEntryState.TRIGGERED.value:
                if completed:
                    invalidation = self._invalidation_reason(snapshot, cand, True)
                    if not invalidation and not self._crossed(cand, close):
                        invalidation = "failed_confirmation"
                    if invalidation:
                        event = self._terminate(cand, EarlyEntryState.REJECTED, snapshot,
                                                close, completed=True, reason=invalidation)
                        self.candidate = None
                        return [event]
                    event = self._confirm(cand, snapshot, close)
                    self.candidate = None
                    return [event]
                invalidation = self._invalidation_reason(snapshot, cand, False)
                if invalidation:
                    event = self._terminate(cand, EarlyEntryState.REJECTED, snapshot,
                                            close, completed=False, reason=invalidation)
                    self.candidate = None
                    return [event]
                return []

        # ---- no active candidate --------------------------------------
        if direction == 0:
            self._clear_watch()
            return []
        signed_score = score * direction
        if signed_score < self.watch_score:
            self._clear_watch()
            return []
        direction_text = "LONG" if direction > 0 else "SHORT"

        if signed_score >= self.ready_score:
            prev = (
                EarlyEntryState.WATCH.value
                if (self._watch_direction == direction_text and self._watch_signal_id)
                else None
            )
            return self._create_candidate(snapshot, direction, close,
                                          completed=completed, prev_state=prev)

        # Watch: completed candles only; one WATCH event per watch episode
        # (repeated bars keep the same deterministic WATCH identity and are
        # not re-emitted). READY later reuses that identity.
        if completed:
            if (self._watch_direction == direction_text
                    and self._watch_signal_id):
                return []
            trigger, sl, target = self._ready_level(snapshot, direction)
            signal_id = _candidate_id(self.symbol, self.timeframe,
                                      direction_text, snapshot.get("datetime"), trigger)
            prev = (EarlyEntryState.WATCH.value
                    if self._watch_direction is not None else None)
            self._watch_direction = direction_text
            self._watch_since = snapshot.get("datetime")
            self._watch_signal_id = signal_id
            return [self._emit(
                EarlyEntryState.WATCH.value, prev, snapshot,
                signal_id=signal_id, direction=direction_text, price=close,
                trigger=trigger, sl=sl, target=target, completed=True,
                reason="watch_setup_detected",
            )]
        return []

    def snapshot(self) -> Dict[str, Any]:
        cand = self.candidate
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "state": cand.state if cand is not None else (self.last_state or "IDLE"),
            "active": cand is not None,
            "signal_id": cand.signal_id if cand is not None else "",
            "watch_signal_id": self._watch_signal_id or "",
            "direction": cand.direction if cand is not None else "",
            "trigger_price": cand.trigger_price if cand is not None else None,
            "stop_loss": cand.stop_loss if cand is not None else None,
            "target": cand.target if cand is not None else None,
            "age_completed_bars": cand.age_completed_bars if cand is not None else 0,
            "transition_counts": dict(self.transition_counts),
            "events": [e.to_dict() for e in self.history],
        }
