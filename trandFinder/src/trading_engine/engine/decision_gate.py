"""Decision gate v2 (change plan §3): separate ranking, stability, eligibility,
risk and authorization.

The corrective plan's central rule: a *ranked* winner is a reporting result,
not an execution permission.  ``Decision`` / ``Eligibility`` / ``authorize``
implement the independent checks that must ALL pass before an order entry:

* ``CONFIRMED`` (or stronger) signal stage
* ``ACTIVE`` stability status
* ``ELIGIBLE`` performance qualification (separate from the legacy ACTIVE
  semantics, which may reflect state history rather than current edge)
* fresh data (no stale bars)
* every hard gate passed
* risk assessment approved (plan §4 breakers)

Released behind the ``decision_gate_v2`` feature flag; with the flag off the
legacy read-only ranking/reporting behavior is untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_log = logging.getLogger(__name__)


class Eligibility(str, Enum):
    """Independent performance qualification (plan §3 data contract)."""

    ELIGIBLE = "ELIGIBLE"
    OBSERVE = "OBSERVE"
    OFF = "OFF"
    INSUFFICIENT = "INSUFFICIENT"


# Signal stages that satisfy the "CONFIRMED signal" requirement.  The legacy
# SignalDecisionEngine produces EARLY/CONFIRMED/STRONG/REJECTED/NO_SIGNAL;
# STRONG is a strict superset of CONFIRMED (higher ADX + secondary HTF
# alignment), so it also satisfies the gate.
_CONFIRMED_STAGES = ("CONFIRMED", "STRONG")

ACTION_ALLOW = "ALLOW"
ACTION_WAIT = "WAIT"
ACTION_BLOCK = "BLOCK"


@dataclass(frozen=True)
class Decision:
    """One authorization decision per (run, scan, preset, tf, candle close).

    Plan §3 data contract: ``ranked_winner_id`` is the RESEARCH ranking
    result; ``action`` is the independent authorization.  A ranked winner
    may legitimately carry ``OFF`` / ``OBSERVE`` / ``INSUFFICIENT`` and still
    be reported - the gate only controls new order entry.
    """

    run_id: str
    symbol: str
    candle_close_ts: str
    preset_id: Optional[int]
    timeframe: Optional[str]
    signal_id: Optional[str]
    side: Optional[str]
    signal_stage: str
    ranked_winner_id: Optional[int]
    stability_status: str
    performance_eligibility: Eligibility
    risk_approved: bool
    action: str  # ALLOW, WAIT, BLOCK
    reason_codes: Tuple[str, ...] = field(default_factory=tuple)

    def to_event(self, *, scan_id: Optional[int] = None) -> Dict[str, Any]:
        """Structured JSON event payload (plan §10 schema example)."""
        return {
            "run_id": self.run_id,
            "scan_id": scan_id,
            "preset_id": self.preset_id,
            "timeframe": self.timeframe,
            "symbol": self.symbol,
            "candle_close_ts": self.candle_close_ts,
            "signal_id": self.signal_id,
            "side": self.side,
            "signal_stage": self.signal_stage,
            "stability_status": self.stability_status,
            "performance_eligibility": (
                self.performance_eligibility.value
                if isinstance(self.performance_eligibility, Eligibility)
                else str(self.performance_eligibility)
            ),
            "ranked_winner": (
                self.ranked_winner_id is not None
                and self.preset_id is not None
                and int(self.ranked_winner_id) == int(self.preset_id)
            ),
            "authorized": self.action == ACTION_ALLOW,
            "decision": self.action,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class RiskAssessment:
    """Risk authorization result (plan §4 entry-only circuit breakers)."""

    ok: bool
    reasons: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FreshnessAssessment:
    """Data-freshness result: stale/missing data must never mean approval."""

    ok: bool
    reasons: Tuple[str, ...] = field(default_factory=tuple)


def performance_eligibility(
    metrics: Mapping[str, Any],
    *,
    min_closed_trades: int = 20,
    min_profit_factor: float = 1.0,
    min_expectancy: float = 0.0,
    max_loss_streak: int = 5,
    stability_status: Optional[str] = None,
) -> Tuple[Eligibility, Tuple[str, ...]]:
    """Independent performance qualification from closed-trade metrics.

    Plan §5: 0 closed trades make win rate / expectancy / profit factor
    UNDEFINED - they are never proof of a 0% win rate or of P&L superiority.
    Samples below ``min_closed_trades`` report ``INSUFFICIENT``.  ``OFF``
    stability always disqualifies (``OFF``).  This function never consults
    the legacy ``ACTIVE`` status on its own: eligibility is a separate axis
    (plan §3 invariant 5).
    """
    reasons: List[str] = []
    if stability_status is not None and str(stability_status or "").upper() == "OFF":
        return Eligibility.OFF, ("STABILITY_OFF",)

    def _num(key: str, default: float = 0.0) -> float:
        try:
            v = metrics.get(key, default)
            if v is None:
                return default
            f = float(v)
            return f if f == f else default  # NaN -> default (never "healthy")
        except (TypeError, ValueError):
            return default

    closed = int(_num("closed_trades"))
    if closed <= 0:
        return Eligibility.INSUFFICIENT, ("INSUFFICIENT_CLOSED_TRADES",)

    if closed < int(min_closed_trades):
        return Eligibility.INSUFFICIENT, (
            f"INSUFFICIENT_CLOSED_TRADES_{closed}_LT_{int(min_closed_trades)}",
        )

    pf = _num("pf_20", _num("profit_factor"))
    expectancy = _num("expectancy_20", _num("expectancy"))
    loss_streak = int(_num("loss_streak"))

    if pf < float(min_profit_factor):
        reasons.append("PF_BELOW_MINIMUM")
    if expectancy <= float(min_expectancy):
        reasons.append("EXPECTANCY_NOT_POSITIVE")
    if loss_streak >= int(max_loss_streak):
        reasons.append("LOSS_STREAK_HIGH")

    if reasons:
        return Eligibility.OBSERVE, tuple(reasons)
    return Eligibility.ELIGIBLE, ()


def authorize(
    signal_stage: str,
    stability_status: str,
    performance: Eligibility,
    risk: RiskAssessment,
    *,
    hard_gates: Sequence[str] = (),
    freshness: Optional[FreshnessAssessment] = None,
) -> Tuple[str, Tuple[str, ...]]:
    """Single authorization function (plan §3 data contract).

    ``ALLOW`` requires a confirmed signal, ACTIVE stability, ELIGIBLE
    performance, every hard gate, fresh data and risk approval.  Missing or
    stale data yields ``WAIT`` (retry later), definite rejections yield
    ``BLOCK``.  Reasons are ordered and de-duplicated.
    """
    reasons: List[str] = []

    stage = str(signal_stage or "").upper()
    if stage not in _CONFIRMED_STAGES:
        reasons.append("SIGNAL_NOT_CONFIRMED")
    if str(stability_status or "").upper() != "ACTIVE":
        reasons.append("STABILITY_NOT_ACTIVE")
    if performance != Eligibility.ELIGIBLE:
        perf_val = (
            performance.value if isinstance(performance, Eligibility)
            else str(performance)
        )
        reasons.append(f"PERFORMANCE_NOT_ELIGIBLE_{perf_val}")
    if not risk.ok:
        reasons.extend(risk.reasons)
    if hard_gates:
        reasons.extend(str(g) for g in hard_gates if str(g).strip())

    reasons = list(dict.fromkeys(reasons))

    if freshness is not None and not freshness.ok:
        reasons.extend(freshness.reasons)
        reasons = list(dict.fromkeys(reasons))
        return ACTION_WAIT, tuple(reasons)

    if reasons:
        return ACTION_BLOCK, tuple(reasons)
    return ACTION_ALLOW, ()


def build_decision(
    *,
    run_id: str,
    symbol: str,
    candle_close_ts: str,
    preset_id: Optional[int],
    timeframe: Optional[str],
    signal_id: Optional[str],
    side: Optional[str],
    signal_stage: str,
    ranked_winner_id: Optional[int],
    stability_status: str,
    performance_eligibility_result: Eligibility,
    risk_approved: bool,
    action: str,
    reason_codes: Sequence[str],
) -> Decision:
    """Assemble a full Decision record (single construction point)."""
    return Decision(
        run_id=run_id,
        symbol=symbol,
        candle_close_ts=str(candle_close_ts),
        preset_id=preset_id,
        timeframe=timeframe,
        signal_id=signal_id,
        side=side,
        signal_stage=str(signal_stage or ""),
        ranked_winner_id=ranked_winner_id,
        stability_status=str(stability_status or ""),
        performance_eligibility=performance_eligibility_result,
        risk_approved=bool(risk_approved),
        action=action,
        reason_codes=tuple(reason_codes),
    )


__all__ = [
    "ACTION_ALLOW",
    "ACTION_BLOCK",
    "ACTION_WAIT",
    "Decision",
    "Eligibility",
    "FreshnessAssessment",
    "RiskAssessment",
    "authorize",
    "build_decision",
    "performance_eligibility",
]
