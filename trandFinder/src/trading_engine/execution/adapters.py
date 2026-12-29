"""Execution adapters and pre-order safety for Section 18.

PAPER is the default. No adapter in this module (or anywhere in trandFinder)
places a broker order directly: the only LIVE order path remains the existing
risk-controlled ``optionChain`` bridge, which consumes
``execution_state_<date>.json``. ``LiveBridgeAdapter`` therefore returns a
bridge-routing intent only and refuses unless ALL of the following are
explicitly configured:

* ``execution_mode == "live_bridge"``
* ``live_order_execution_enabled == True``
* ``paper_trading == False``

Any other combination resolves to PAPER and the requested live route is
reported as disabled (never auto-enabled). Fill differences are always
explicit: paper outcomes carry ``simulated=True`` and their fill model;
bridge outcomes carry ``simulated=False`` and remain awaiting the bridge's
actual fill.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from trading_engine.market_data.feed_health import FeedHealthMonitor
from trading_engine.utils.timezone import (
    SESSION_CLOSE,
    SESSION_OPEN,
    get_special_session,
    is_trading_day,
    ist_now,
    parse_session_time,
)


class ExecutionMode(str, Enum):
    PAPER = "paper"
    LIVE_BRIDGE = "live_bridge"


@dataclass
class SafetyResult:
    allowed: bool
    mode: str
    live_orders_enabled: bool
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionOutcome:
    status: str
    signal_id: str
    mode: str
    broker_order_sent: bool
    simulated: bool
    market_price: Optional[float] = None
    fill_price: Optional[float] = None
    simulated_fill_delta_points: Optional[float] = None
    fill_model: str = ""
    reasons: List[str] = field(default_factory=list)
    bridge_route: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_execution_mode(config) -> tuple[ExecutionMode, bool]:
    """Return ``(mode, live_orders_enabled)``; live is triple-locked off."""
    requested = str(getattr(config, "execution_mode", "paper") or "paper").strip().lower()
    paper = bool(getattr(config, "paper_trading", True))
    live_flag = bool(getattr(config, "live_order_execution_enabled", False))
    if requested == ExecutionMode.LIVE_BRIDGE.value and live_flag and not paper:
        return ExecutionMode.LIVE_BRIDGE, True
    return ExecutionMode.PAPER, False


class PreOrderSafetyChecks:
    """Shared pre-order/pre-fill safety checks (never calls a broker)."""

    def __init__(self, config, *, registry=None,
                 health: Optional[FeedHealthMonitor] = None, clock=None):
        self.config = config
        self.registry = registry
        self.health = health
        self._clock = clock

    def _now(self) -> datetime:
        if self._clock is not None:
            try:
                return self._clock()
            except Exception:
                pass
        return ist_now()

    def _session_open_at(self, now: datetime) -> bool:
        try:
            date_value = now.date()
            if not is_trading_day(date_value, getattr(self.config, "nse_holidays_path", None)):
                return False
            special = get_special_session(date_value)
            if special is not None:
                open_t, close_t = special[0], special[1]
            else:
                open_t = parse_session_time(
                    getattr(self.config, "session_open_time", "09:15"), "09:15")
                close_t = parse_session_time(
                    getattr(self.config, "session_close_time", "15:30"), "15:30")
            t = now.timetz().replace(tzinfo=None)
            return open_t <= t < close_t
        except Exception:
            return False

    def validate(self, signal: Dict[str, Any], *, market_price: Any,
                 now: Optional[datetime] = None,
                 allow_provisional: bool = False,
                 for_live: bool = False) -> SafetyResult:
        mode, live_enabled = resolve_execution_mode(self.config)
        reasons: List[str] = []
        if for_live and mode is not ExecutionMode.LIVE_BRIDGE:
            reasons.append("live_execution_not_explicitly_enabled")
        try:
            price = float(market_price)
            if not math.isfinite(price) or price <= 0:
                reasons.append("invalid_market_price")
        except (TypeError, ValueError):
            reasons.append("invalid_market_price")
        state = str(signal.get("state", "")).upper()
        if state != "CONFIRMED":
            reasons.append("signal_not_confirmed")
        if signal.get("provisional") and not allow_provisional:
            reasons.append("provisional_signal_not_allowed")
        sid = str(signal.get("signal_id", ""))
        direction = str(signal.get("direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            reasons.append("invalid_direction")
        if self.registry is not None and sid:
            rec = self.registry.get(sid)
            if rec is not None and rec.state in ("OPEN", "CLOSED"):
                reasons.append("duplicate_signal")
        sl = signal.get("stop_loss")
        tp = signal.get("target")
        if sl is not None and tp is not None and price:
            try:
                sl_f, tp_f, px = float(sl), float(tp), float(market_price)
                if direction == "LONG" and not (sl_f < px < tp_f):
                    reasons.append("invalid_long_risk_levels")
                if direction == "SHORT" and not (sl_f > px > tp_f):
                    reasons.append("invalid_short_risk_levels")
            except (TypeError, ValueError):
                reasons.append("invalid_risk_levels")
        else:
            reasons.append("missing_risk_levels")
        try:
            qty = int(getattr(self.config, "quantity", 1) or 0)
            if qty <= 0:
                reasons.append("invalid_quantity")
        except (TypeError, ValueError):
            reasons.append("invalid_quantity")
        if self.health is not None:
            check_now = now
            if check_now is None:
                check_now = self._now()
            try:
                if not self.health.can_open_new_signals(check_now):
                    reasons.append("stale_feed_new_signals_blocked")
            except Exception:
                reasons.append("feed_health_unavailable")
        check_now = now if now is not None else self._now()
        if not self._session_open_at(check_now):
            reasons.append("outside_trading_session")
        return SafetyResult(
            allowed=not reasons,
            mode=(ExecutionMode.LIVE_BRIDGE if for_live else mode).value,
            live_orders_enabled=bool(for_live and live_enabled),
            reasons=reasons,
        )


class PaperExecutionAdapter:
    """Simulated execution adapter: never touches a broker or the bridge."""

    FILL_MODEL = "paper_market_plus_adverse_slippage"

    def __init__(self, config, *, registry=None, safety: Optional[PreOrderSafetyChecks] = None):
        self.config = config
        self.registry = registry
        self.safety = safety or PreOrderSafetyChecks(config, registry=registry)
        self.fills: List[Dict[str, Any]] = []

    def submit(self, signal: Dict[str, Any], market_price: float, *,
               now: Optional[datetime] = None) -> ExecutionOutcome:
        sid = str(signal.get("signal_id", ""))
        result = self.safety.validate(signal, market_price=market_price, now=now,
                                      allow_provisional=False, for_live=False)
        if not result.allowed:
            return ExecutionOutcome(
                status="REJECTED", signal_id=sid, mode=ExecutionMode.PAPER.value,
                broker_order_sent=False, simulated=True, market_price=_opt(market_price),
                fill_model=self.FILL_MODEL, reasons=result.reasons,
            )
        direction = str(signal.get("direction", "")).upper()
        try:
            slippage = abs(float(getattr(self.config, "section18_paper_slippage_points", 0.0) or 0.0))
        except (TypeError, ValueError):
            slippage = 0.0
        market = float(market_price)
        fill = market + slippage if direction == "LONG" else market - slippage
        delta = fill - market
        if self.registry is not None and sid:
            self.registry.transition(
                sid, "OPEN", price=fill, timestamp=now, entry_price=fill,
                reason="paper_fill", metadata={
                    "simulated": True, "fill_model": self.FILL_MODEL,
                    "broker_order_sent": False,
                },
            )
            if self.registry.get(sid) is None:
                self.registry.register(
                    signal_id=sid, timeframe=str(signal.get("timeframe", "")),
                    direction=direction, bar_ts=str(signal.get("datetime", "")),
                    state="OPEN", source="paper", entry_price=fill,
                    stop_loss=signal.get("stop_loss"), target=signal.get("target"),
                    trigger_price=signal.get("trigger_price"),
                    metadata={"simulated": True, "fill_model": self.FILL_MODEL},
                )
            self.registry.save()
        outcome = ExecutionOutcome(
            status="PAPER_FILLED", signal_id=sid, mode=ExecutionMode.PAPER.value,
            broker_order_sent=False, simulated=True, market_price=market,
            fill_price=fill, simulated_fill_delta_points=delta,
            fill_model=self.FILL_MODEL,
        )
        self.fills.append({**outcome.to_dict(), "time": str(now)})
        return outcome

    def close(self, signal_id: str, market_price: float, *, reason: str = "exit",
              now: Optional[datetime] = None) -> ExecutionOutcome:
        direction = ""
        entry_price = None
        if self.registry is not None:
            rec = self.registry.get(signal_id)
            if rec is not None:
                direction = rec.direction
                entry_price = rec.entry_price
                if rec.state != "OPEN":
                    return ExecutionOutcome(
                        status="REJECTED", signal_id=signal_id,
                        mode=ExecutionMode.PAPER.value, broker_order_sent=False,
                        simulated=True, reasons=[f"signal_not_open:{rec.state}"],
                        fill_model=self.FILL_MODEL,
                    )
        try:
            slippage = abs(float(getattr(self.config, "section18_paper_slippage_points", 0.0) or 0.0))
        except (TypeError, ValueError):
            slippage = 0.0
        market = float(market_price)
        fill = market - slippage if direction == "LONG" else market + slippage
        if self.registry is not None:
            self.registry.transition(
                signal_id, "CLOSED", price=fill, timestamp=now, exit_price=fill,
                reason=reason, metadata={"simulated": True, "fill_model": self.FILL_MODEL},
            )
            self.registry.save()
        delta = fill - market
        outcome = ExecutionOutcome(
            status="PAPER_CLOSED", signal_id=signal_id, mode=ExecutionMode.PAPER.value,
            broker_order_sent=False, simulated=True, market_price=market,
            fill_price=fill, simulated_fill_delta_points=delta,
            fill_model=self.FILL_MODEL, reasons=[] if entry_price is not None else ["entry_unknown"],
        )
        self.fills.append({**outcome.to_dict(), "time": str(now), "reason": reason})
        return outcome


class LiveBridgeAdapter:
    """Routing-intent adapter for the optional existing optionChain bridge.

    Deliberately does NOT place orders. It validates the triple-lock flags
    and returns an intent that points at the existing execution_state ledger
    consumed by ``optionChain.bridge``; actual fills are reconciled from the
    ledger later so live-vs-simulated differences stay visible.
    """

    def __init__(self, config, *, registry=None, safety: Optional[PreOrderSafetyChecks] = None):
        self.config = config
        self.registry = registry
        self.safety = safety or PreOrderSafetyChecks(config, registry=registry)

    def submit(self, signal: Dict[str, Any], market_price: float, *,
               now: Optional[datetime] = None) -> ExecutionOutcome:
        sid = str(signal.get("signal_id", ""))
        result = self.safety.validate(signal, market_price=market_price, now=now,
                                      allow_provisional=False, for_live=True)
        if not result.allowed:
            return ExecutionOutcome(
                status="REJECTED", signal_id=sid, mode=ExecutionMode.LIVE_BRIDGE.value,
                broker_order_sent=False, simulated=False, market_price=_opt(market_price),
                reasons=result.reasons, bridge_route="optionChain",
            )
        if not result.live_orders_enabled:
            return ExecutionOutcome(
                status="REJECTED", signal_id=sid, mode=ExecutionMode.PAPER.value,
                broker_order_sent=False, simulated=False, market_price=_opt(market_price),
                reasons=["live_execution_not_explicitly_enabled"], bridge_route="",
            )
        return ExecutionOutcome(
            status="PENDING_BRIDGE", signal_id=sid, mode=ExecutionMode.LIVE_BRIDGE.value,
            broker_order_sent=False, simulated=False, market_price=float(market_price),
            fill_model="optionchain_bridge_actual_fill",
            bridge_route="optionChain",
            reasons=["awaiting_bridge_execution_state_fill"],
        )


def make_execution_adapter(config, *, registry=None,
                           health: Optional[FeedHealthMonitor] = None,
                           clock=None):
    """Factory returning the paper-safe adapter by default."""
    safety = PreOrderSafetyChecks(config, registry=registry, health=health, clock=clock)
    mode, _live = resolve_execution_mode(config)
    if mode is ExecutionMode.LIVE_BRIDGE:
        return LiveBridgeAdapter(config, registry=registry, safety=safety)
    return PaperExecutionAdapter(config, registry=registry, safety=safety)


def fill_difference(paper_fill: Any, live_fill: Any) -> Optional[float]:
    """Explicit paper-vs-live fill difference (live - paper); None if unknown."""
    try:
        if paper_fill is None or live_fill is None:
            return None
        return float(live_fill) - float(paper_fill)
    except (TypeError, ValueError):
        return None


def _opt(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None
