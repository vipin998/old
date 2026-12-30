"""Stability switching hysteresis + challenger policy (change plan §7).

Released behind the ``stability_hysteresis_v2`` flag.  Explicit state
machine ``INSUFFICIENT -> OBSERVE -> ACTIVE -> COOLDOWN/OFF`` with
timestamps and reason codes, hysteresis so unchanged inputs cannot
flip-flop the selected preset, and a cooldown after demotion.

Anti-leakage rule: the tracker only ever reads a snapshot valid at or
before the replay timestamp - persistent state carries the ``as_of``
timestamp and ``apply`` refuses timestamps older than the stored one
(replay determinism).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

_log = logging.getLogger(__name__)

STATUS_INSUFFICIENT = "INSUFFICIENT"
STATUS_OBSERVE = "OBSERVE"
STATUS_ACTIVE = "ACTIVE"
STATUS_COOLDOWN = "COOLDOWN"
STATUS_OFF = "OFF"

_VALID_STATUSES = (
    STATUS_INSUFFICIENT, STATUS_OBSERVE, STATUS_ACTIVE,
    STATUS_COOLDOWN, STATUS_OFF,
)


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    if value is None or str(value).strip() == "":
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass(frozen=True)
class TransitionRecord:
    """One switch decision with full evidence (plan §7 reason codes)."""

    preset: str
    scan_ts: str
    previous_status: str
    new_status: str
    reason: str
    incumbent_kept: bool
    risk_adjusted_score: float
    challenger_score: Optional[float] = None
    eligible_scans: int = 0


@dataclass
class PresetTransitionState:
    """Persistent per-preset switch state (snapshot-able)."""

    preset: str
    status: str = STATUS_INSUFFICIENT
    status_reason: str = ""
    status_since: Optional[str] = None
    risk_adjusted_score: float = 0.0
    eligible_scans: int = 0
    demoted_at: Optional[str] = None
    as_of: Optional[str] = None  # snapshot validity timestamp (no leakage)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PresetTransitionState":
        d = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        state = cls(**d)
        if state.status not in _VALID_STATUSES:
            state.status = STATUS_INSUFFICIENT
        return state


class StabilityTransitionTracker:
    """Hysteresis + cooldown + promotion evidence counters.

    Proposed test parameters (plan §7 - NOT validated trading thresholds):
    10-20% improvement in risk-adjusted score, >=3 completed scans before
    promotion, 15-30 minute cooldown after demotion.
    """

    def __init__(
        self,
        *,
        promotion_improvement_pct: float = 10.0,
        min_scans_before_promotion: int = 3,
        cooldown_minutes: int = 15,
        risk_adjusted_score_fn=None,
    ):
        self.promotion_improvement_pct = float(promotion_improvement_pct)
        self.min_scans_before_promotion = max(1, int(min_scans_before_promotion))
        self.cooldown_minutes = max(0, int(cooldown_minutes))
        self._risk_adjusted_score_fn = risk_adjusted_score_fn or _default_score

    # ------------------------------------------------------------------
    # score helper
    # ------------------------------------------------------------------
    def risk_adjusted_score(self, metrics: Dict[str, Any]) -> float:
        return float(self._risk_adjusted_score_fn(metrics or {}))

    # ------------------------------------------------------------------
    # transitions
    # ------------------------------------------------------------------
    def apply(
        self,
        state: PresetTransitionState,
        *,
        status: str,
        metrics: Dict[str, Any],
        scan_ts: str,
        challenger_score: Optional[float] = None,
    ) -> TransitionRecord:
        """Evaluate one scan and update the switch state.

        Hysteresis rules:

        * A candidate scoring ``< promotion_improvement_pct`` better than
          the incumbent (``challenger_score``) never displaces it (no
          flip-flop on noise).
        * Promotion requires ``min_scans_before_promotion`` CONSECUTIVE
          eligible scans; a scan that fails the evidence check resets the
          counter to zero.
        * After a demotion the preset needs ``cooldown_minutes`` before a
          re-promotion can even begin accumulating evidence.
        * INSUFFICIENT is data-driven (zero evidence) and applies
          immediately - hysteresis protects against score noise, not
          against missing data.
        * Snapshots are monotonic: a scan_ts older than the stored ``as_of``
          is rejected (replay reproducibility - never mix sessions).
        """
        status = str(status or "").upper()
        if status not in _VALID_STATUSES:
            status = STATUS_INSUFFICIENT
        now_dt = _parse_ts(scan_ts)
        as_of_dt = _parse_ts(state.as_of)
        if as_of_dt is not None and now_dt is not None and now_dt < as_of_dt:
            raise ValueError(
                f"[hysteresis] stale snapshot rejected: scan={scan_ts} "
                f"before as_of={state.as_of} (replay leakage guard)"
            )

        prev_status = state.status
        score = self.risk_adjusted_score(metrics)
        incumbent_kept = False
        reason = "no_change"

        if status == STATUS_ACTIVE:
            if prev_status == STATUS_ACTIVE:
                state.eligible_scans = int(state.eligible_scans or 0) + 1
                reason = "still_active"
                incumbent_kept = True
            elif self._meets_promotion_evidence(
                state, score, challenger_score, now_dt,
            ):
                state.eligible_scans = int(state.eligible_scans or 0) + 1
                if state.eligible_scans < self.min_scans_before_promotion:
                    reason = f"promotion_evidence_{state.eligible_scans}_of_{self.min_scans_before_promotion}"
                    incumbent_kept = True
                else:
                    reason = "promoted"
            else:
                reason = "insufficient_promotion_evidence"
                incumbent_kept = True
                state.eligible_scans = 0  # streak broken: start over
        elif status == STATUS_OFF:
            reason = "demoted_to_off"
            if prev_status != STATUS_OFF:
                state.demoted_at = scan_ts
        elif status == STATUS_COOLDOWN:
            reason = "demoted_to_cooldown"
            if prev_status != STATUS_COOLDOWN:
                state.demoted_at = scan_ts
        elif status == STATUS_OBSERVE:
            if prev_status == STATUS_ACTIVE:
                # Downgrade from ACTIVE: demotion (cooldown applies to a
                # later re-promotion attempt).
                reason = "demoted_to_observe"
                state.demoted_at = scan_ts
            else:
                reason = "observe"
                incumbent_kept = False
        else:  # INSUFFICIENT is data-driven (zero evidence): immediate.
            reason = "insufficient_data"
            incumbent_kept = False

        if status != prev_status and not incumbent_kept:
            state.status = status
            state.status_reason = reason
            state.status_since = scan_ts
        elif status != prev_status and incumbent_kept:
            # Candidate asked for a switch but hysteresis kept the incumbent;
            # record the blocked switch attempt in the reason only.
            state.status_reason = f"hysteresis:{reason}"
        state.as_of = scan_ts
        state.risk_adjusted_score = float(score)

        return TransitionRecord(
            preset=state.preset,
            scan_ts=scan_ts,
            previous_status=prev_status,
            new_status=state.status,
            reason=reason,
            incumbent_kept=incumbent_kept,
            risk_adjusted_score=score,
            challenger_score=challenger_score,
            eligible_scans=state.eligible_scans,
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _cooldown_active(self, state: PresetTransitionState,
                         now_dt: Optional[datetime]) -> bool:
        if self.cooldown_minutes <= 0:
            return False
        demoted = _parse_ts(state.demoted_at)
        if demoted is None or now_dt is None:
            return False
        return now_dt < demoted + timedelta(minutes=self.cooldown_minutes)

    def _meets_promotion_evidence(
        self,
        state: PresetTransitionState,
        score: float,
        challenger_score: Optional[float],
        now_dt: Optional[datetime],
    ) -> bool:
        # Displacement margin: when the caller passes the incumbent
        # (selected preset's) score, this preset must beat it by more than
        # promotion_improvement_pct - unchanged inputs can never flip the
        # selection (plan §7 hysteresis).  The preset's OWN previous score
        # never gates its promotion.
        if challenger_score is not None:
            try:
                incumbent = float(challenger_score)
            except (TypeError, ValueError):
                incumbent = 0.0
            if incumbent > 0 and score <= incumbent * (
                1.0 + self.promotion_improvement_pct / 100.0
            ):
                return False
        return not self._cooldown_active(state, now_dt)


def _default_score(metrics: Dict[str, Any]) -> float:
    """Default risk-adjusted score: PF x sqrt(closed trades) shrunk by
    drawdown ratio - a tiny-sample PF can never outscore a proven one."""
    try:
        closed = max(0, int(float(metrics.get("closed_trades", 0) or 0)))
    except (TypeError, ValueError):
        closed = 0
    try:
        pf = float(metrics.get("pf_20", metrics.get("profit_factor", 0)) or 0)
    except (TypeError, ValueError):
        pf = 0.0
    try:
        max_dd = float(metrics.get("max_dd", 0) or 0)
    except (TypeError, ValueError):
        max_dd = 0.0
    if closed <= 0 or pf <= 0:
        return 0.0
    score = pf * math.sqrt(closed)
    if max_dd > 0:
        score *= 1.0 / (1.0 + max_dd / max(abs(pf), 1e-9) * 0.1)
    return score


def load_transition_states(path: str) -> Dict[str, PresetTransitionState]:
    """Load all per-preset switch states; corrupt file -> {} (fresh)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        _log.debug("[hysteresis] state load failed (%s)", exc)
        return {}
    out: Dict[str, PresetTransitionState] = {}
    for key, entry in (raw or {}).items():
        try:
            out[str(key)] = PresetTransitionState.from_dict(entry)
        except Exception as exc:
            _log.debug("[hysteresis] bad entry %s (%s)", key, exc)
    return out


def save_transition_states(
    path: str, states: Dict[str, PresetTransitionState]
) -> None:
    """Atomic save (temp + replace) so a crash never leaves a half-written
    snapshot that a restart could misread."""
    import os

    tmp = path + ".tmp"
    try:
        payload = {k: s.to_dict() for k, s in states.items()}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        os.replace(tmp, path)
    except Exception as exc:
        _log.debug("[hysteresis] state save failed (%s)", exc)


__all__ = [
    "PresetTransitionState",
    "STATUS_ACTIVE",
    "STATUS_COOLDOWN",
    "STATUS_INSUFFICIENT",
    "STATUS_OBSERVE",
    "STATUS_OFF",
    "StabilityTransitionTracker",
    "TransitionRecord",
    "load_transition_states",
    "save_transition_states",
]
