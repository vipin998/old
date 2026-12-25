"""BarLoopContext / Bar - loop state for the split backtest run.

``run`` orchestrates; each phase mutates the context. Mutable loop state
(open trade, pending confirmation, counters) lives here so phase mixins
stay stateless apart from the context.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional

_log = logging.getLogger(__name__)


@dataclass
class Bar:
    """The per-iteration bar snapshot read by ``BacktestSetupMixin._read_bar``."""
    i: int
    close: float
    high: float
    low: float
    open_price: float
    now: Any
    sig_val: float = 0.0
    entry_val: Optional[float] = None
    sl_val: Optional[float] = None
    tgt_val: Optional[float] = None
    pat_val: str = ""
    reason_val: str = ""
    warmup_val: bool = False
    engine_val: str = "scalp"


class BarLoopContext:
    """All mutable loop state + per-run settings for the split bar loop."""

    def __init__(self):
        # mutable loop state
        self.open_trade = None
        self.pending = None
        self.trades: List[Any] = []
        self.bars_since_entry = 0
        self.bars_since_last_trade = 0
        self.prev_dt = None
        self.prev_close = None
        self.prev_close_actual = None
        # settings (populated by BacktestSetupMixin._prepare_loop)
        self.tol = 0.05
        self.use_decimal = True
        self.live_mode = False
        self.eod_close = True
        self.confirm_next = False
        self.exit_resolution = "most_conservative"
        self.log_near_miss = True
        self.confirmation_entry_mode = "next_bar_open"
        self.confirmation_trigger_pct = 0.05
        self.confirmation_timeout = "one_bar"
        self.confirmation_parity = True
        self.multi_tp_gap_resolution = "fill_at_first_available"
        self.max_partial_exits_per_bar = 1
        self.tp_gap_alert_enabled = True
        self.tp_gap_threshold_pct = 0.003
        self.cooldown_enabled = False
        self.cooldown_bars = 0
        self.mtf_veto_min = 0.55
        self.mtf_neutral_pass = 0.0
        self.mtf_transition = False
        self.mtf_transition_gap = 0.20
        self.mtf_transition_adx = 25.0
        self.mtf_transition_size = 0.5
        self.loop_style = "numpy"
        self.eod_exit_mode = "bar_close"
        self.eod_bars_before_end = 0
        self.eod_validate_bars = True
        self.eod_time_obj = None
        self.n = 0
        self.iter = None
        self.eod_exit_mask = None
        # arrays / flags
        self.close_arr = None
        self.high_arr = None
        self.low_arr = None
        self.open_arr = None
        self.dt_arr = None
        self.root_cols = set()
        self.has_signal = False
        self.has_entry = False
        self.has_sl = False
        self.has_tgt = False
        self.has_pat = False
        self.has_reason = False
        self.has_warmup = False
        self.has_htf = False
        self.has_htf2 = False
        self.has_engine = False
        self.has_atr_col = False
        self.has_regime = False
        self.sig_arr = None
        self.entry_arr = None
        self.sl_arr = None
        self.tgt_arr = None
        self.pat_arr = None
        self.reason_arr = None
        self.warmup_arr = None
        self.htf_t_arr = None
        self.htf_s_arr = None
        self.htf2_t_arr = None
        self.htf2_s_arr = None
        self.engine_arr = None
        self.atr_arr = None
        self.regime_dir_arr = None
        self.regime_valid_arr = None
        self.regime_adx_arr = None
        self.regime_gap_arr = None

    def log_state(self):
        """DEBUG-dump the effective loop settings (call after _prepare_loop)."""
        _log.debug(
            "[loop-ctx] settings | live=%s eod_close=%s eod_mode=%s eod_bars_before_end=%d "
            "confirm_next=%s confirm_mode=%s confirm_timeout=%s confirm_parity=%s "
            "exit_resolution=%s loop_style=%s cooldown=%s(%d bars) tol=%.4f use_decimal=%s "
            "mtf_veto_min=%.2f mtf_neutral_pass=%.2f mtf_transition=%s "
            "multi_tp_gap=%s max_partial_exits=%d n=%d",
            self.live_mode, self.eod_close, self.eod_exit_mode, self.eod_bars_before_end,
            self.confirm_next, self.confirmation_entry_mode, self.confirmation_timeout,
            self.confirmation_parity, self.exit_resolution, self.loop_style,
            self.cooldown_enabled, self.cooldown_bars, self.tol, self.use_decimal,
            self.mtf_veto_min, self.mtf_neutral_pass, self.mtf_transition,
            self.multi_tp_gap_resolution, self.max_partial_exits_per_bar, self.n,
        )
