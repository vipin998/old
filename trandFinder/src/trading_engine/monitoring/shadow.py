"""Shadow-mode baseline-vs-improved comparison (Section 18).

Shadow mode runs the improved candidate logic alongside the existing baseline
without letting the candidate touch execution state or orders. The comparator
records both decision sets, reports matches / baseline-only / candidate-only
and writes a machine-readable JSONL + summary so any claimed improvement is
backed by an explicit side-by-side comparison.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def _norm_ts(value: Any) -> Optional[pd.Timestamp]:
    if value is None or value == "":
        return None
    try:
        ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(str(value))
        if ts.tzinfo is None:
            ts = ts.tz_localize("Asia/Kolkata")
        else:
            ts = ts.tz_convert("Asia/Kolkata")
        return ts.floor("min")
    except Exception:
        return None


def _norm_direction(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in ("BUY", "LONG", "1", "+1"):
        return "LONG"
    if text in ("SELL", "SHORT", "-1"):
        return "SHORT"
    return text


def _norm_signal(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "signal_id": str(item.get("signal_id") or item.get("key") or ""),
        "direction": _norm_direction(item.get("direction") or item.get("side") or item.get("trade_type")),
        "timeframe": str(item.get("timeframe") or item.get("best_tf") or item.get("tf") or ""),
        "timestamp": _norm_ts(item.get("timestamp") or item.get("datetime") or item.get("entry_time") or item.get("bar_ts")),
        "price": _opt_float(item.get("price") if item.get("price") is not None else
                            (item.get("entry_price") if item.get("entry_price") is not None else item.get("trigger_price"))),
        "state": str(item.get("state") or "").upper(),
    }


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _signature(sig: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        sig["direction"],
        sig["timeframe"],
        str(sig["timestamp"]) if sig["timestamp"] is not None else "",
    )


@dataclass
class ShadowSummary:
    baseline_count: int = 0
    candidate_count: int = 0
    matched: int = 0
    baseline_only: int = 0
    candidate_only: int = 0
    price_mismatches: int = 0
    parity_rate: float = 0.0
    matched_ids: List[str] = field(default_factory=list)
    baseline_only_ids: List[str] = field(default_factory=list)
    candidate_only_ids: List[str] = field(default_factory=list)
    price_mismatch_details: List[Dict[str, Any]] = field(default_factory=list)
    window: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ShadowModeComparator:
    def __init__(self, output_dir: str, *, price_tolerance: float = 0.01,
                 logger=None):
        self.output_dir = str(output_dir)
        self.price_tolerance = float(price_tolerance)
        self.logger = logger
        self.comparisons: List[Dict[str, Any]] = []
        os.makedirs(self.output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.output_dir, "shadow_comparison.jsonl")
        self.summary_path = os.path.join(self.output_dir, "shadow_summary.json")

    def compare(self, baseline: List[Dict[str, Any]],
                candidate: List[Dict[str, Any]], *, window: str = "") -> ShadowSummary:
        base = [_norm_signal(s) for s in (baseline or [])]
        cand = [_norm_signal(s) for s in (candidate or [])]
        base_by_sig: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for sig in base:
            base_by_sig.setdefault(_signature(sig), []).append(sig)
        used_base = set()
        summary = ShadowSummary(
            baseline_count=len(base), candidate_count=len(cand), window=window,
        )
        for sig in cand:
            key = _signature(sig)
            matches = base_by_sig.get(key) or []
            if not matches:
                summary.candidate_only += 1
                summary.candidate_only_ids.append(sig.get("signal_id", ""))
                continue
            match_idx = next((i for i in range(len(matches))
                              if id(matches[i]) not in used_base), None)
            if match_idx is None:
                summary.candidate_only += 1
                summary.candidate_only_ids.append(sig.get("signal_id", ""))
                continue
            base_sig = matches[match_idx]
            used_base.add(id(base_sig))
            summary.matched += 1
            summary.matched_ids.append(sig.get("signal_id", ""))
            if (sig["price"] is not None and base_sig["price"] is not None
                    and abs(sig["price"] - base_sig["price"]) > self.price_tolerance):
                summary.price_mismatches += 1
                summary.price_mismatch_details.append({
                    "baseline_price": base_sig["price"],
                    "candidate_price": sig["price"],
                    "delta": sig["price"] - base_sig["price"],
                    "direction": sig["direction"],
                    "timestamp": str(sig["timestamp"]),
                })
        for sig in base:
            if id(sig) not in used_base:
                summary.baseline_only += 1
                summary.baseline_only_ids.append(sig.get("signal_id", ""))
        denom = max(1, len(base), len(cand))
        summary.parity_rate = round(summary.matched / denom, 6)
        record = {
            "window": window,
            "summary": summary.to_dict(),
            "baseline": [_jsonable(s) for s in base],
            "candidate": [_jsonable(s) for s in cand],
        }
        self.comparisons.append(record)
        try:
            with open(self.jsonl_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
            with open(self.summary_path, "w", encoding="utf-8") as handle:
                json.dump(record["summary"], handle, indent=2, default=str)
        except Exception as exc:
            if self.logger is not None:
                try:
                    self.logger(f"shadow comparison write failed: {exc}")
                except Exception:
                    pass
        if self.logger is not None:
            try:
                self.logger(
                    "shadow comparison | baseline=%d candidate=%d matched=%d "
                    "baseline_only=%d candidate_only=%d parity=%.3f"
                    % (summary.baseline_count, summary.candidate_count,
                       summary.matched, summary.baseline_only,
                       summary.candidate_only, summary.parity_rate)
                )
            except Exception:
                pass
        return summary

    def latest_summary(self) -> Optional[Dict[str, Any]]:
        if not self.comparisons:
            return None
        return self.comparisons[-1]["summary"]


def _jsonable(sig: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(sig)
    out["timestamp"] = str(out["timestamp"]) if out["timestamp"] is not None else ""
    return out


def baseline_signals_from_state(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract baseline signal list from an execution_state dict."""
    out: List[Dict[str, Any]] = []
    for pos in state.get("open_positions") or []:
        out.append({
            "signal_id": "POS-OPEN-" + str(pos.get("entry_time", "")),
            "direction": _norm_direction(pos.get("direction")),
            "timeframe": pos.get("best_tf"),
            "timestamp": pos.get("entry_time"),
            "price": pos.get("entry_price"),
            "state": "OPEN",
        })
    for pos in state.get("closed_positions") or []:
        out.append({
            "signal_id": "POS-CLOSE-" + str(pos.get("entry_time", "")),
            "direction": _norm_direction(pos.get("direction")),
            "timeframe": pos.get("best_tf"),
            "timestamp": pos.get("entry_time"),
            "price": pos.get("entry_price"),
            "state": "CLOSED",
        })
    for sig in state.get("executed_signals") or []:
        key = str(sig.get("key") or "")
        parts = key.split("|")
        ts = parts[0] if len(parts) >= 3 else ""
        direction = "LONG" if parts[1].strip().startswith("-") is False and parts[1].strip() not in ("0", "") else "SHORT"
        out.append({
            "signal_id": "SIG-EXEC-" + key,
            "direction": direction,
            "timeframe": sig.get("best_tf"),
            "timestamp": ts,
            "price": parts[2] if len(parts) >= 3 else None,
            "state": "CONFIRMED",
        })
    return out
