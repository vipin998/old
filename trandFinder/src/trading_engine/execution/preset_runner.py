"""Pure preset-compute core shared by serial and worker execution.

75Seconds.md §4.5: the compute phase of ``_run_preset_row`` lives here so the
serial sweep and the parallel Windows-spawn workers run byte-identical code.
Parent-only work (history metrics, today filter, open-position collection,
reporting, stability row, early execution-state write) stays in
``PresetHelpersMixin`` in the main process.

Workers never touch the ledger, execution state, option bridge, LiveBarStore
or shared log files; they only compute on a frozen snapshot and return a
compact result DTO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import pandas as pd

from trading_engine.risk.presets import apply_preset_feature_overrides

__all__ = [
    "build_preset_config",
    "parse_preset_number",
    "run_preset_compute",
    "PresetComputeResult",
]


def parse_preset_number(raw, field: str) -> float:
    """Typed numeric boundary for preset SL/TP/RR values.

    Rejects booleans, non-numeric strings, NaN and +/-infinity with a
    ``CONFIG_INVALID``-class error before any strategy/backtest work starts.
    """
    if isinstance(raw, bool):
        raise ValueError(f"invalid preset config: {field} must be numeric (got bool)")
    try:
        value = float(raw.strip()) if isinstance(raw, str) else float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid preset config: {field}={raw!r} is not numeric"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"invalid preset config: {field}={raw!r} must be finite"
        )
    return value


def build_preset_config(
    base_config,
    key: str,
    label: str,
    desc: str,
    p_sl,
    p_tp,
    p_rr,
    p_use_atr,
    p_high_wr,
    live_mode: bool,
):
    """Derive a preset's effective config exactly as ``_run_preset_row``."""
    cfg = replace(
        base_config,
        use_atr_sl_tp=bool(p_use_atr),
        atr_sl_mult=parse_preset_number(p_sl, "p_sl"),
        atr_tp_mult=parse_preset_number(p_tp, "p_tp"),
        risk_reward_ratio=parse_preset_number(p_rr, "p_rr"),
        high_winrate_mode=bool(p_high_wr),
    )
    return apply_preset_feature_overrides(cfg, key, live=live_mode)


def run_preset_compute(
    cfg,
    optimizer,
    export_dir: Optional[str],
    export_signals: bool = True,
    export_trades: bool = True,
    *,
    snapshot=None,
    feature_cache=None,
    perf=None,
    export_mode: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run one preset's optimizer sweep on a snapshot.

    Mirrors the original ``optimizer.optimize`` call inside
    ``_run_preset_row`` (same positional export flags, plus the shared
    snapshot/cache/perf context).
    """
    return optimizer.optimize(
        cfg,
        export_dir=export_dir,
        export_signals=export_signals,
        export_trades=export_trades,
        snapshot=snapshot,
        feature_cache=feature_cache,
        perf=perf,
        export_mode=export_mode,
    )


@dataclass
class PresetComputeResult:
    """Compact result DTO crossing the process boundary (worker -> parent)."""

    preset_key: str
    label: str
    summary_df: Optional[pd.DataFrame] = None
    top10: Optional[pd.DataFrame] = None
    trades_by_tf: Dict[str, pd.DataFrame] = field(default_factory=dict)
    error: str = ""
    timings: Dict[str, object] = field(default_factory=dict)
    # Typed failure outcome (contract §7). Defaults keep legacy payloads
    # (workers from an older revision) readable.
    status: str = "OK"
    error_code: str = ""
    traceback_id: str = ""

    def to_dict(self) -> dict:
        return {
            "preset_key": self.preset_key,
            "label": self.label,
            "summary_df": self.summary_df,
            "top10": self.top10,
            "trades_by_tf": dict(self.trades_by_tf),
            "error": self.error,
            "timings": dict(self.timings),
            "status": self.status,
            "error_code": self.error_code,
            "traceback_id": self.traceback_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PresetComputeResult":
        return cls(
            preset_key=str(data.get("preset_key", "")),
            label=str(data.get("label", "")),
            summary_df=data.get("summary_df"),
            top10=data.get("top10"),
            trades_by_tf=dict(data.get("trades_by_tf") or {}),
            error=str(data.get("error", "") or ""),
            timings=dict(data.get("timings") or {}),
            status=str(data.get("status", "OK") or "OK"),
            error_code=str(data.get("error_code", "") or ""),
            traceback_id=str(data.get("traceback_id", "") or ""),
        )
