"""Structured decision observability (change plan §10).

One JSON event per ``(run_id, scan_id, preset, tf, candle_close_ts)``
decision, appended to a JSONL stream.  Every event carries the exact
authorization outcome with reason codes so any later review can trace a
candidate from closed candle to signal, gates, stability, performance,
risk and the order decision (the plan's definition of done).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, Optional

from trading_engine.engine.decision_gate import Decision

_log = logging.getLogger(__name__)


class DecisionEventWriter:
    """Append-only JSONL writer for decision events (plan §10).

    Thread-safe (one lock per writer); flush-per-event so a crash loses at
    most the in-flight line; events are never updated in place.
    """

    def __init__(self, path: str, *, run_id: Optional[str] = None):
        self.path = str(path)
        self.run_id = run_id
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # emit
    # ------------------------------------------------------------------
    def emit(self, decision: Decision, *, scan_id: Optional[int] = None,
             extra: Optional[Dict[str, Any]] = None) -> None:
        event = decision.to_event(scan_id=scan_id)
        if self.run_id:
            event["run_id"] = self.run_id
        if extra:
            event.update({k: v for k, v in extra.items() if k not in event})
        with self._lock:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)),
                            exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, default=str, sort_keys=True))
                    f.write("\n")
                    f.flush()
            except Exception as exc:
                # Observability must never break the decision flow itself.
                _log.warning("[decision-events] emit failed (%s)", exc)

    # ------------------------------------------------------------------
    # read-back (tests / dashboards)
    # ------------------------------------------------------------------
    def read_all(self) -> list:
        with self._lock:
            out = []
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            out.append(json.loads(line))
                        except ValueError:
                            continue
            except FileNotFoundError:
                return []
            return out

    def read_last(self, n: int = 1) -> list:
        events = self.read_all()
        return events[-n:] if n > 0 else events[-n:]


def default_decision_events_path(session_dir: str, run_id: str) -> str:
    """Per-session JSONL path: never overwrites unrelated replay sessions
    (plan §8 archive rule applied to decision events)."""
    return os.path.join(str(session_dir), "decision_events", f"{run_id}.jsonl")


__all__ = ["DecisionEventWriter", "default_decision_events_path"]
