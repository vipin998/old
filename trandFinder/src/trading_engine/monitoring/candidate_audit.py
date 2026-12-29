"""Candidate-level shadow audit (JSONL).

The :class:`~trading_engine.monitoring.shadow.ShadowModeComparator` answers
"do legacy and proposed signals agree?".  This module is the additive "why"
channel required by the improvement plan (Phase 2.3 / improvment2.md §7):
one JSONL line per candidate with a deterministic ``CAND-`` identifier and the
exact evidence fields listed in the plan.

The writer is deliberately side-effect free until a shadow/audit consumer
provides an output directory.  The EMA strategy path only writes when
``signal_decision_engine_enabled`` is on and an output directory is configured;
the Section 18 runtime writes into its session ``section18`` directory when
shadow mode (or the decision engine) is active.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

_log = logging.getLogger(__name__)

# Exact field set/order from improvment2.md §7 / implementation plan 2.3.
CANDIDATE_AUDIT_FIELDS = (
    "candidate_id",
    "instrument",
    "timeframe",
    "bar_end",
    "entry_method",
    "candidate_direction",
    "raw_pattern",
    "pattern_eligible",
    "execution_alignment",
    "htf_alignment",
    "regime_alignment",
    "chop_veto",
    "market_state",
    "early_entry_state",
    "signal_stage",
    "hard_gate_passed",
    "signal_executable",
    "legacy_signal",
    "proposed_signal",
    "signal_block_reason",
    "feature_available_at",
)


def normalize_direction(direction: Any) -> str:
    """Canonical direction token used in deterministic candidate IDs."""
    if direction is None:
        return ""
    text = str(direction).strip()
    if text in ("1", "+1", "BUY", "LONG", "buy", "long"):
        return "1"
    if text in ("-1", "SELL", "SHORT", "sell", "short"):
        return "-1"
    return text.upper()


def _ts_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, pd.Timestamp):
        return str(value)
    return str(value)


def make_candidate_id(
    symbol: Any,
    timeframe: Any,
    bar_end: Any,
    direction: Any,
    method: Any,
    disambiguator: Any = None,
) -> str:
    """Deterministic ``CAND-`` id, distinct from early-entry ``EE-`` ids.

    ``candidate_id = "CAND-" + sha256(symbol|tf|bar_end|direction|method)[:16]``
    plus an optional stable disambiguator when two candidates share the same
    key (for example a direction-less method trigger on both sides).
    """
    parts = [
        str(symbol if symbol is not None else ""),
        str(timeframe if timeframe is not None else ""),
        _ts_text(bar_end),
        normalize_direction(direction),
        str(method if method is not None else ""),
    ]
    if disambiguator not in (None, ""):
        parts.append(str(disambiguator))
    payload = "|".join(parts)
    return "CAND-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return str(value)
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def build_audit_record(
    *,
    instrument: Any = "",
    timeframe: Any = "",
    bar_end: Any = None,
    entry_method: Any = "",
    candidate_direction: Any = None,
    raw_pattern: Any = "",
    pattern_eligible: Any = None,
    execution_alignment: Any = "",
    htf_alignment: Any = "",
    regime_alignment: Any = "",
    chop_veto: Any = False,
    market_state: Any = "",
    early_entry_state: Any = "",
    signal_stage: Any = "NO_SIGNAL",
    hard_gate_passed: Any = False,
    signal_executable: Any = False,
    legacy_signal: Any = 0,
    proposed_signal: Any = 0,
    signal_block_reason: Any = "",
    feature_available_at: Any = None,
    candidate_id: Optional[str] = None,
    disambiguator: Any = None,
) -> Dict[str, Any]:
    """Return a normalized audit record with the exact plan field set."""
    cid = candidate_id or make_candidate_id(
        instrument, timeframe, bar_end, candidate_direction, entry_method,
        disambiguator,
    )
    if feature_available_at is None:
        feature_available_at = bar_end
    raw = {
        "candidate_id": cid,
        "instrument": instrument,
        "timeframe": timeframe,
        "bar_end": bar_end,
        "entry_method": entry_method,
        "candidate_direction": candidate_direction,
        "raw_pattern": raw_pattern,
        "pattern_eligible": pattern_eligible,
        "execution_alignment": execution_alignment,
        "htf_alignment": htf_alignment,
        "regime_alignment": regime_alignment,
        "chop_veto": chop_veto,
        "market_state": market_state,
        "early_entry_state": early_entry_state,
        "signal_stage": signal_stage,
        "hard_gate_passed": hard_gate_passed,
        "signal_executable": signal_executable,
        "legacy_signal": legacy_signal,
        "proposed_signal": proposed_signal,
        "signal_block_reason": signal_block_reason,
        "feature_available_at": feature_available_at,
    }
    return {field: _jsonable(raw.get(field)) for field in CANDIDATE_AUDIT_FIELDS}


def join_early_entry_state(
    records: Iterable[Dict[str, Any]],
    history: Iterable[Any],
) -> List[Dict[str, Any]]:
    """Post-hoc join of ``EarlyEntryStateMachine.history`` onto audit rows.

    Lifecycle state is event-driven (Section 18); it is never written as a
    dataframe column by the EMA path.  Events are matched on timestamp (and
    optionally timeframe/direction) and the latest event at/before the bar end
    wins; records with no matching event keep ``""``.
    """
    events = []
    for ev in history or []:
        data = ev.to_dict() if hasattr(ev, "to_dict") else dict(ev)
        ts = data.get("timestamp")
        try:
            ts_val = pd.Timestamp(ts) if ts is not None and ts != "" else None
        except Exception:
            ts_val = None
        events.append((ts_val, data))
    out: List[Dict[str, Any]] = []
    for rec in records or []:
        r = {field: rec.get(field) for field in CANDIDATE_AUDIT_FIELDS}
        if not r.get("early_entry_state"):
            try:
                bar_ts = pd.Timestamp(r.get("bar_end")) if r.get("bar_end") else None
            except Exception:
                bar_ts = None
            if bar_ts is not None:
                best = None
                best_ts = None
                rec_dir = normalize_direction(r.get("candidate_direction"))
                for ts_val, data in events:
                    if ts_val is None:
                        continue
                    try:
                        ts_cmp = ts_val
                        bar_cmp = bar_ts
                        if ts_cmp.tzinfo is not None and bar_cmp.tzinfo is None:
                            bar_cmp = bar_cmp.tz_localize("Asia/Kolkata")
                        elif ts_cmp.tzinfo is None and bar_cmp.tzinfo is not None:
                            ts_cmp = ts_cmp.tz_localize("Asia/Kolkata")
                        if ts_cmp > bar_cmp:
                            continue
                        tf_ok = (
                            not r.get("timeframe")
                            or not data.get("timeframe")
                            or str(data.get("timeframe")) == str(r.get("timeframe"))
                        )
                        if not tf_ok:
                            continue
                        ev_dir = normalize_direction(data.get("direction"))
                        if rec_dir and ev_dir and rec_dir != ev_dir:
                            continue
                        if best_ts is None or ts_cmp >= best_ts:
                            best_ts = ts_cmp
                            best = data
                    except Exception:
                        continue
                if best is not None:
                    r["early_entry_state"] = str(best.get("state") or "")
        out.append(r)
    return out


class CandidateAuditWriter:
    """Append-only JSONL candidate audit writer."""

    def __init__(self, output_dir: str, *, filename: str = "candidate_audit.jsonl",
                 logger=None):
        self.output_dir = str(output_dir)
        self.logger = logger
        self.path = os.path.join(self.output_dir, filename)
        os.makedirs(self.output_dir, exist_ok=True)

    def write(self, record: Dict[str, Any]) -> Dict[str, Any]:
        rec = {field: _jsonable(record.get(field)) for field in CANDIDATE_AUDIT_FIELDS}
        if not rec.get("candidate_id"):
            rec["candidate_id"] = make_candidate_id(
                rec.get("instrument"), rec.get("timeframe"), rec.get("bar_end"),
                rec.get("candidate_direction"), rec.get("entry_method"),
            )
        if rec.get("feature_available_at") is None:
            rec["feature_available_at"] = _jsonable(rec.get("bar_end"))
        try:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, default=str) + "\n")
        except Exception as exc:
            _log.debug("[candidate-audit] write failed (%s)", exc)
            if self.logger is not None:
                try:
                    self.logger(f"candidate audit write failed: {exc}")
                except Exception:
                    pass
        return rec

    def write_many(self, records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.write(rec) for rec in (records or [])]

    def read_all(self) -> List[Dict[str, Any]]:
        if not os.path.isfile(self.path):
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        except Exception:
            pass
        return rows


__all__ = [
    "CANDIDATE_AUDIT_FIELDS",
    "CandidateAuditWriter",
    "build_audit_record",
    "join_early_entry_state",
    "make_candidate_id",
    "normalize_direction",
]
