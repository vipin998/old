"""Read and diff the EMA framework's ``execution_state_*.json`` file.

The framework rewrites the file on every scan. Positions appear under
``open_positions`` and move to ``closed_positions`` when they exit. Identity
for a position is ``entry_time + entry_price`` (same convention as the
framework's signal keys).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Dict, Optional


def find_execution_state(exports_dir, today: Optional[date] = None) -> Optional[Path]:
    """Locate the execution_state JSON inside ``exports/live_feed_YYYYMMDD``.

    Prefers today's folder/file; falls back to the most recent one found
    (useful when running the bridge after market close or on a replay day).
    """
    exports = Path(exports_dir)
    if not exports.is_dir():
        return None
    today = today or date.today()
    day_folder = f"live_feed_{today:%Y%m%d}"
    file_name = f"execution_state_{today.isoformat()}.json"
    candidates = sorted(exports.glob("live_feed_*/execution_state_*.json"), reverse=True)
    for path in candidates:
        if path.parent.name == day_folder and path.name == file_name:
            return path
    return candidates[0] if candidates else None


def load_state(path) -> dict:
    with open(path, "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def position_key(entry_time, entry_price) -> str:
    """Stable identity for a position: ``entry_time|rounded_entry_price``.

    Timezone suffixes are stripped and the price is rounded to 2 decimals so
    the key stays identical when the framework re-rounds prices between the
    open and closed snapshots.
    """
    ts = str(entry_time or "").strip().split("+")[0]
    try:
        price = f"{float(entry_price):.2f}"
    except (TypeError, ValueError):
        price = str(entry_price or "").strip()
    return f"{ts}|{price}"


def position_map(state: dict, section: str) -> Dict[str, dict]:
    """Map position_key -> position dict for a state section."""
    out: Dict[str, dict] = {}
    for pos in state.get(section) or []:
        out[position_key(pos.get("entry_time"), pos.get("entry_price"))] = pos
    return out
