"""Structured ledger event logging for the execution-state pipeline.

Every meaningful ledger transition emits ONE machine-parseable line through
the standard application log so replay/live runs can be audited without
re-reading the JSON archives:

    EVENT         Emitted when
    ------------------------------------------------------------------
    SIGNAL_CREATED         a fresh in-window signal was published
    POSITION_OPENED        an open position was published
    POSITION_CLOSED        a simulated close was generated (the ledger
                           may still reject it - see PHANTOM_CLOSE_DETECTED)
    POSITION_CARRIED       an open position survived a winner flip
    POSITION_RECONCILED    a carried position was closed by its own rules
                           (or its entry price was drift-normalized)
    PHANTOM_CLOSE_DETECTED a fresh close was dropped by the A+B gates
                           (gate: never_published_open | pre_tradeable_entry)
    SIGNAL_STALE           a signal was not published (reason:
                           publish_window | pre_tradeable_entry)
    PRESET_PROMOTED        the winning preset changed between writes
    STATE_MISMATCH         the stability ranking's closed PnL differs from
                           the merged ledger's realized PnL (expected when
                           the phantom/stale filters ran - logged so the
                           difference is always traceable)
    LEDGER_UPDATED         the execution_state file was atomically rewritten

Repeated events for the SAME fact (a re-simulation re-emits historical
closes/signals every scan) are deduplicated per session, so each distinct
fact is reported once instead of every scan.

Log line shape (JSON after the marker):

    [ledger-event] {"event": "POSITION_CARRIED", "preset": "33", ...}
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

_log = logging.getLogger(__name__)


def ledger_event(event: str, **fields: Any) -> None:
    """Emit one structured ledger event line. Never raises."""
    try:
        payload: Dict[str, Any] = {"event": str(event)}
        payload.update(fields)
        _log.info("[ledger-event] %s", json.dumps(payload, default=str))
    except Exception:
        pass
