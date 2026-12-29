"""SweepContext: shared state threaded through the signal-pipeline classes.

``generate_signals`` builds one context per sweep; each pipeline class
(TrendFilters, EntryAssembler, EntryGates, SignalBuilder, ExitPlanner)
reads from it and writes its results back, so the orchestrator stays a
short sequence of calls instead of a 1400-line method.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

_log = logging.getLogger(__name__)


@dataclass
class SweepContext:
    """Everything a sweep's pipeline classes need, in one place."""

    df: pd.DataFrame
    config: Any
    tf_name: str
    fast: int
    slow: int
    atr_period: int
    warmup_bars: int
    handling: str
    partial_summary: dict

    # Thresholds computed up-front in generate_signals.
    min_slope: float = 30.0
    rr: float = 2.0
    big_body_mult: float = 1.5
    use_dag: bool = False

    # Active slope measure (filled by TrendFilters): mode, threshold and
    # the dataframe columns that carry the per-bar slope values.
    slope_mode: str = "angle"
    slope_thresh: float = 30.0
    slope_f_col: str = "ema_fast_slope_deg"
    slope_s_col: str = "ema_slow_slope_deg"

    # Funnel (filter-stage snapshots + trace masks).
    funnel: Any = None

    # Thresholds discovered by TrendFilters (needed later by the trace ctx
    # and the exit planner).
    trend_strength: float = 1.0
    abs_min_slope: float = 0.0
    slope_accel_bars: int = 3
    min_trend_bars: int = 0

    # Entry masks (filled by TrendFilters -> EntryAssembler -> EntryGates).
    up: Any = None
    down: Any = None
    long_entry: Any = None
    short_entry: Any = None
    trend_long: Any = None
    trend_short: Any = None
    trend_kind: Any = None
    regime_on: bool = False

    # Per-method entry masks, kept for the pattern-name overrides in
    # SignalBuilder.
    entry_methods: dict = field(default_factory=dict)

    # Raw per-method candidates extracted BEFORE TrendFilters' restrictive
    # chain (Phase 2). Empty when raw_candidates_enabled is off and no shadow
    # consumer is active.
    raw_methods: dict = field(default_factory=dict)
    raw_long: Any = None
    raw_short: Any = None
    raw_pattern_long: Any = None
    raw_pattern_short: Any = None
    raw_status: dict = field(default_factory=dict)

    # EntryAssembler restriction audit: reason code -> bars whose entry was
    # removed by that restriction, plus condition masks where direction-
    # agnostic (e.g. CHOP_VETO).
    veto_reasons: dict = field(default_factory=dict)
    veto_conditions: dict = field(default_factory=dict)

    # SignalDecisionEngine output (Phase 3; shadow only).
    decision_candidates: list = field(default_factory=list)
    decision_summary: dict = field(default_factory=dict)

    # Gate locals needed by the trace diagnostics context.
    win_start: str = ""
    win_end: str = ""
    chop_max: float = 0.0
    vol_ctx: Optional[dict] = None
    min_range_atr: float = 0.0

    def vol_filter_active(self) -> bool:
        """True when the volume-confirmation filter ran this sweep."""
        return bool(self.vol_ctx)

    def __post_init__(self):
        _log.debug("[sweep] context created | tf=%s bars=%d fast=%d slow=%d "
                   "atr=%d warmup=%d handling=%s",
                   self.tf_name, len(self.df), self.fast, self.slow,
                   self.atr_period, self.warmup_bars, self.handling)
