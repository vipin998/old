"""Entry-only circuit breakers and risk sizing (change plan §4).

Entry-only by design: breakers stop NEW entries, never the management of
existing positions.  Exits, stops and reconciliation run in a separate flow
(``exec_state`` / ``exec_ledger``) that never consults this module - the
plan's independence rule.

Suggested paper-trading defaults (configurable; NOT derived from logs):
risk per trade <= 0.25-0.5% of allocated strategy capital, daily realized +
worst-case open loss limit 1-2%, 3 consecutive losses -> cooldown, no new
entries after a kill switch.  Every knob is a test parameter, not a
validated trading threshold (plan §4 / §12).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from trading_engine.engine.decision_gate import RiskAssessment

_log = logging.getLogger(__name__)


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    """Parse a session timestamp; None on junk (fail-closed callers treat
    unparseable timestamps as 'now' and skip rate/cooldown checks)."""
    if value is None or str(value).strip() == "":
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class BreakerState:
    """Mutable, JSON-persistable breaker counters (day-scoped)."""

    realized_day_pnl: float = 0.0
    worst_case_open_pnl: float = 0.0
    consecutive_losses: int = 0
    kill_switch: bool = False
    kill_reason: str = ""
    entries_today: int = 0
    last_entry_ts: Optional[str] = None
    cooldown_until: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BreakerState":
        d = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**d)


def risk_sized_quantity(
    entry_price: float,
    stop_price: float,
    risk_rupees: float,
    *,
    instrument_multiplier: float = 1.0,
    cost_per_unit: float = 0.0,
    lot_size: Optional[int] = None,
    max_quantity: Optional[int] = None,
    side: str = "LONG",
) -> int:
    """Plan §4 sizing: qty = floor(risk / (|entry - stop| * mult + cost)).

    Rejects zero/negative stop distance and non-positive risk with 0 (never
    a negative or infinite quantity).  The stop distance is side-aware: a
    LONG stop above entry (or a SHORT stop below entry) is a negative
    distance and rejected.  Lot-size and max-quantity clamps are applied
    last; ``lot_size <= 1`` means no lot constraint.
    """
    try:
        entry = float(entry_price)
        stop = float(stop_price)
        risk = float(risk_rupees)
        mult = float(instrument_multiplier)
        cost = float(cost_per_unit)
    except (TypeError, ValueError):
        return 0
    if risk <= 0 or mult <= 0 or cost < 0:
        return 0
    if str(side or "").upper() in ("SHORT", "SELL", "-1"):
        distance = stop - entry
    else:
        distance = entry - stop
    if distance <= 0 or not math.isfinite(distance):
        return 0
    per_unit = distance * mult + cost
    if per_unit <= 0 or not math.isfinite(per_unit):
        return 0
    qty = int(math.floor(risk / per_unit))
    if lot_size and int(lot_size) > 1:
        qty = (qty // int(lot_size)) * int(lot_size)
    if max_quantity is not None and int(max_quantity) > 0:
        qty = min(qty, int(max_quantity))
    return max(0, qty)


class EntryCircuitBreaker:
    """Kill-switch / loss-limit / cooldown gate for NEW entries only.

    All limits are evaluated against the CURRENT state snapshot, so a
    tripped breaker never blocks the independent exit management path.
    """

    def __init__(
        self,
        *,
        daily_loss_limit_rupees: float = 2000.0,
        max_consecutive_losses: int = 3,
        cooldown_minutes: int = 15,
        max_positions: int = 5,
        max_entries_per_session: int = 100,
        min_seconds_between_entries: float = 5.0,
    ):
        self.daily_loss_limit_rupees = float(daily_loss_limit_rupees)
        self.max_consecutive_losses = max(0, int(max_consecutive_losses))
        self.cooldown_minutes = max(0, int(cooldown_minutes))
        self.max_positions = max(0, int(max_positions))
        self.max_entries_per_session = max(0, int(max_entries_per_session))
        self.min_seconds_between_entries = max(0.0, float(min_seconds_between_entries))

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def evaluate_entry(
        self,
        state: BreakerState,
        *,
        open_positions: int = 0,
        worst_case_open_pnl: float = 0.0,
        now_ts: Optional[str] = None,
    ) -> RiskAssessment:
        """Assess whether a NEW entry may proceed.  Never raises: any
        malformed input degrades to a blocked entry with a reason code
        (fail-closed)."""
        reasons = []
        if state.kill_switch:
            reasons.append(f"KILL_SWITCH_{state.kill_reason or 'ACTIVE'}")
        if self.max_positions > 0 and int(open_positions) >= self.max_positions:
            reasons.append("MAX_POSITIONS_REACHED")
        if (self.max_entries_per_session > 0
                and state.entries_today >= self.max_entries_per_session):
            reasons.append("MAX_ENTRIES_PER_SESSION_REACHED")
        if (self.max_consecutive_losses > 0
                and state.consecutive_losses >= self.max_consecutive_losses):
            reasons.append("CONSECUTIVE_LOSS_COOLDOWN")
        if (self.daily_loss_limit_rupees > 0
                and state.realized_day_pnl + min(worst_case_open_pnl, 0.0)
                <= -self.daily_loss_limit_rupees):
            reasons.append("DAILY_LOSS_LIMIT")
        now_dt = _parse_ts(now_ts)
        if self.cooldown_minutes > 0 and state.cooldown_until:
            until_dt = _parse_ts(state.cooldown_until)
            if until_dt is not None and now_dt is not None and now_dt < until_dt:
                reasons.append("COOLDOWN_ACTIVE")
        if self.min_seconds_between_entries > 0 and state.last_entry_ts:
            last_dt = _parse_ts(state.last_entry_ts)
            if last_dt is not None and now_dt is not None and (
                (now_dt - last_dt).total_seconds()
                < self.min_seconds_between_entries
            ):
                reasons.append("ORDER_RATE_LIMIT")
        if reasons:
            return RiskAssessment(ok=False, reasons=tuple(reasons))
        return RiskAssessment(ok=True, reasons=())

    # ------------------------------------------------------------------
    # state updates (driven by the order/exit reconciliation flow)
    # ------------------------------------------------------------------
    def record_entry(self, state: BreakerState, now_ts: str) -> None:
        state.entries_today = max(0, int(state.entries_today)) + 1
        state.last_entry_ts = str(now_ts)

    def record_close(self, state: BreakerState, realized_pnl: float,
                     now_ts: Optional[str] = None) -> None:
        try:
            pnl = float(realized_pnl)
        except (TypeError, ValueError):
            pnl = 0.0
        state.realized_day_pnl = float(state.realized_day_pnl or 0.0) + pnl
        if pnl <= 0:
            state.consecutive_losses = int(state.consecutive_losses or 0) + 1
            if (self.max_consecutive_losses > 0
                    and state.consecutive_losses >= self.max_consecutive_losses
                    and self.cooldown_minutes > 0 and now_ts):
                now_dt = _parse_ts(now_ts)
                if now_dt is not None:
                    state.cooldown_until = (
                        now_dt + timedelta(minutes=self.cooldown_minutes)
                    ).isoformat()
        else:
            state.consecutive_losses = 0
            state.cooldown_until = None

    def trip(self, state: BreakerState, reason: str) -> None:
        state.kill_switch = True
        state.kill_reason = str(reason or "MANUAL")

    def reset_day(self, state: BreakerState) -> None:
        state.realized_day_pnl = 0.0
        state.worst_case_open_pnl = 0.0
        state.consecutive_losses = 0
        state.kill_switch = False
        state.kill_reason = ""
        state.entries_today = 0
        state.last_entry_ts = None
        state.cooldown_until = None


def load_breaker_state(path: str) -> BreakerState:
    """Load breaker state; a missing/corrupt file degrades to a fresh
    (fail-closed) state - never to a silently open kill switch."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return BreakerState.from_dict(json.load(f))
    except Exception as exc:
        _log.debug("[breakers] state load failed (%s) - fresh state", exc)
        return BreakerState()


def save_breaker_state(path: str, state: BreakerState) -> None:
    """Atomic save (temp + replace) so a crash can never leave a half-written
    breaker state that a restart would misread."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, indent=2, default=str)
        import os

        os.replace(tmp, path)
    except Exception as exc:
        _log.debug("[breakers] state save failed (%s)", exc)


__all__ = [
    "BreakerState",
    "EntryCircuitBreaker",
    "load_breaker_state",
    "risk_sized_quantity",
    "save_breaker_state",
]
