"""BacktestSetupMixin - bar-loop preparation for the split backtester.

``_prepare_loop`` builds the BarLoopContext (settings, numpy arrays, EOD
exit mask) from the validated signals frame; ``_read_bar`` extracts one
bar snapshot per iteration. Extracted verbatim from backtester.py ``run``.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .backtest_context import Bar, BarLoopContext
from .backtest_helpers import (
    _build_eod_exit_mask,
    _expected_bars_per_session,
    _parse_hhmm,
    _timeframe_minutes,
    _validate_session_bar_counts,
)

_log = logging.getLogger(__name__)


class BacktestSetupMixin:
    def _prepare_loop(self, signals, config, total_bars, warmup_bars, tradeable_bars):
        ctx = BarLoopContext()
        _log.debug(
            "[setup] prepare loop | bars=%d warmup=%d tradeable=%d cols=%s",
            total_bars, warmup_bars, tradeable_bars, sorted(signals.columns),
        )

        if warmup_bars > 0 and bool(getattr(config, "warmup_enforcement_enabled", True)):
            min_trade = int(getattr(config, "warmup_min_trade_bars", 100))
            ctx.live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
            if tradeable_bars < min_trade:
                msg = (
                    f"[WARMUP] Insufficient trade bars: {tradeable_bars} trade bars "
                    f"(total={total_bars}, warmup={warmup_bars}) < minimum {min_trade}. "
                    f"Extend date range or reduce indicator periods."
                )
                if ctx.live_mode:
                    print(f"  {msg}  (Warning only in live mode)")
                    _log.warning(
                        "[backtest] insufficient trade bars: %d < %d "
                        "(total=%d warmup=%d) - live warning only",
                        tradeable_bars, min_trade, total_bars, warmup_bars,
                    )
                else:
                    raise ValueError(msg)
            else:
                _log.debug(
                    "[setup] warmup ok | warmup=%d tradeable=%d min=%d",
                    warmup_bars, tradeable_bars, min_trade,
                )
                print(f"  [WARMUP] {warmup_bars} warm-up bars -> {tradeable_bars} trade bars "
                      f"(min required: {min_trade})")

        ctx.confirm_next = bool(getattr(config, "confirm_next_bar", False))
        ctx.eod_close = bool(getattr(config, "eod_close", True))
        ctx.eod_exit_mode = str(getattr(config, "eod_exit_mode", "bar_close") or "bar_close")
        ctx.eod_bars_before_end = int(getattr(config, "eod_exit_bars_before_end", 0) or 0)
        ctx.eod_validate_bars = bool(getattr(config, "eod_session_bar_count_validation", True))
        ctx.eod_time_obj = _parse_hhmm(getattr(config, "eod_time", "15:20"), "15:20")
        ctx.live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
        ctx.tol = float(getattr(config, "price_comparison_tolerance", 0.05) or 0.05)
        ctx.use_decimal = bool(getattr(config, "use_decimal_for_prices", True))
        ctx.log_near_miss = bool(getattr(config, "log_near_miss_exits", True))
        ctx.exit_resolution = str(getattr(config, "exit_resolution_order", "most_conservative") or "most_conservative")

        ctx.confirmation_entry_mode = str(getattr(config, "confirmation_entry_mode", "next_bar_open") or "next_bar_open")
        ctx.confirmation_trigger_pct = float(getattr(config, "confirmation_trigger_pct", 0.05) or 0.05)
        ctx.confirmation_timeout = str(getattr(config, "confirmation_timeout", "one_bar") or "one_bar")
        ctx.confirmation_parity = bool(getattr(config, "confirmation_live_backtest_parity", True))

        ctx.multi_tp_gap_resolution = str(getattr(config, "multi_tp_gap_resolution", "fill_at_first_available") or "fill_at_first_available")
        ctx.max_partial_exits_per_bar = int(getattr(config, "max_partial_exits_per_bar", 1) or 1)
        ctx.tp_gap_alert_enabled = bool(getattr(config, "tp_gap_alert_enabled", True))
        ctx.tp_gap_threshold_pct = float(getattr(config, "tp_gap_threshold_pct", 0.003) or 0.003)

        ctx.cooldown_enabled = bool(getattr(config, "cooldown_enabled", False))
        ctx.cooldown_bars = int(getattr(config, "cooldown_bars", 0) or 0)
        cooldown_bars_by_tf = getattr(config, "cooldown_bars_by_tf", {}) or {}
        if ctx.cooldown_enabled and cooldown_bars_by_tf:
            tf_str = str(getattr(config, "timeframe", ""))
            if tf_str in cooldown_bars_by_tf:
                ctx.cooldown_bars = int(cooldown_bars_by_tf[tf_str])
                _log.debug(
                    "[setup] cooldown per-TF override | tf=%s bars=%d",
                    tf_str, ctx.cooldown_bars,
                )

        ctx.pending = None
        ctx.bars_since_entry = 0
        ctx.bars_since_last_trade = 0
        if ctx.cooldown_enabled and ctx.cooldown_bars > 0:
            ctx.bars_since_last_trade = ctx.cooldown_bars  # allow first trade without cooldown block

        # ---- Pre-extract columns as numpy arrays for fast access ----
        ctx.loop_style = str(getattr(config, "backtest_loop_style", "numpy") or "numpy")
        ctx.close_arr = signals["close"].values.astype(float)
        ctx.high_arr = signals["high"].values.astype(float)
        ctx.low_arr = signals["low"].values.astype(float)
        ctx.open_arr = signals["open"].values.astype(float)
        ctx.dt_arr = list(signals["datetime"])  # preserve Timestamp type incl. timezone
        ctx.root_cols = set(signals.columns)

        ctx.has_signal = "signal" in ctx.root_cols
        ctx.has_entry = "entry_price" in ctx.root_cols
        ctx.has_sl = "stop_loss" in ctx.root_cols
        ctx.has_tgt = "target" in ctx.root_cols
        ctx.has_pat = "pattern" in ctx.root_cols
        ctx.has_reason = "signal_reason" in ctx.root_cols
        ctx.has_warmup = "is_warmup" in ctx.root_cols
        ctx.has_htf = "htf_trend" in ctx.root_cols
        ctx.has_htf2 = "htf2_trend" in ctx.root_cols
        ctx.has_engine = "entry_engine" in ctx.root_cols
        ctx.has_atr_col = "atr" in ctx.root_cols
        ctx.has_regime = {"regime_dir", "regime_valid"}.issubset(ctx.root_cols)

        # MTF veto strength / neutral pass / transition pass (config-tunable;
        # defaults preserve the legacy 0.55 whole-range veto behaviour).
        ctx.mtf_veto_min = float(getattr(config, "mtf_veto_min_strength", 0.55) or 0.55)
        ctx.mtf_neutral_pass = float(getattr(config, "mtf_neutral_pass_strength", 0.0) or 0.0)
        ctx.mtf_transition = bool(getattr(config, "mtf_transition_pass_enabled", False))
        ctx.mtf_transition_gap = float(getattr(config, "mtf_transition_min_gap_atr", 0.20) or 0.20)
        ctx.mtf_transition_adx = float(getattr(config, "mtf_transition_min_adx", 25.0) or 25.0)
        ctx.mtf_transition_size = float(getattr(config, "mtf_transition_size_mult", 0.5) or 0.5)

        if ctx.has_signal:
            ctx.sig_arr = signals["signal"].values.astype(float)
        if ctx.has_entry:
            ctx.entry_arr = signals["entry_price"].values.astype(float)
        if ctx.has_sl:
            ctx.sl_arr = signals["stop_loss"].values.astype(float)
        if ctx.has_tgt:
            ctx.tgt_arr = signals["target"].values.astype(float)
        if ctx.has_pat:
            ctx.pat_arr = signals["pattern"].values
        if ctx.has_reason:
            ctx.reason_arr = signals["signal_reason"].values
        if ctx.has_warmup:
            ctx.warmup_arr = signals["is_warmup"].values.astype(bool)
        if ctx.has_htf:
            ctx.htf_t_arr = signals["htf_trend"].values.astype(int)
            ctx.htf_s_arr = signals["htf_strength"].values.astype(float) if "htf_strength" in ctx.root_cols else np.zeros(len(signals), dtype=float)
        if ctx.has_htf2:
            ctx.htf2_t_arr = signals["htf2_trend"].values.astype(int)
            ctx.htf2_s_arr = signals["htf2_strength"].values.astype(float) if "htf2_strength" in ctx.root_cols else np.zeros(len(signals), dtype=float)
        if ctx.has_engine:
            ctx.engine_arr = signals["entry_engine"].values
        if ctx.has_atr_col:
            ctx.atr_arr = signals["atr"].values.astype(float)
        if ctx.has_regime:
            ctx.regime_dir_arr = pd.to_numeric(
                signals["regime_dir"], errors="coerce").fillna(0).astype(int).values
            ctx.regime_valid_arr = signals["regime_valid"].fillna(False).astype(bool).values
            ctx.regime_adx_arr = (
                signals["regime_adx"].values.astype(float)
                if "regime_adx" in ctx.root_cols else np.zeros(len(signals), dtype=float))
            ctx.regime_gap_arr = (
                np.abs(signals["regime_gap_atr"].values.astype(float))
                if "regime_gap_atr" in ctx.root_cols else np.zeros(len(signals), dtype=float))

        ctx.prev_close = None  # replaces prev_row["close"]
        ctx.prev_dt = None     # replaces prev_row["datetime"]
        ctx.prev_close_actual = None  # for gap detection

        ctx.n = len(signals)
        # ---- EOD exit planning ----
        ctx.eod_exit_mask = np.zeros(ctx.n, dtype=bool)
        if ctx.eod_close and not ctx.live_mode:
            tf_minutes = _timeframe_minutes(config)
            ctx.eod_exit_mask = _build_eod_exit_mask(
                ctx.dt_arr, ctx.n, ctx.eod_exit_mode, ctx.eod_bars_before_end,
                tf_minutes,
                getattr(config, "session_open_time", "09:15"),
                getattr(config, "session_close_time", "15:30"),
                ctx.eod_time_obj,
            )
            if ctx.eod_validate_bars:
                expected = _expected_bars_per_session(config, tf_minutes)
                if expected is not None:
                    _validate_session_bar_counts(ctx.dt_arr, expected)
        if ctx.loop_style == "numpy":
            ctx.iter = range(ctx.n)
        elif ctx.loop_style == "itertuples":
            ctx.iter = enumerate(signals.itertuples(index=False))
        else:
            ctx.iter = enumerate(signals.iterrows())

        _log.debug(
            "[setup] loop ready | style=%s has_signal=%s has_entry=%s has_sl=%s "
            "has_tgt=%s has_htf=%s has_htf2=%s has_regime=%s has_atr=%s eod_marked=%s",
            ctx.loop_style, ctx.has_signal, ctx.has_entry, ctx.has_sl,
            ctx.has_tgt, ctx.has_htf, ctx.has_htf2, ctx.has_regime,
            ctx.has_atr_col, bool(ctx.eod_exit_mask.any()) if ctx.eod_exit_mask is not None else False,
        )
        ctx.log_state()
        return ctx

    def _read_bar(self, ctx, _i, _iter_val):
        if ctx.loop_style == "numpy":
            i = _iter_val
            close = float(ctx.close_arr[i])
            high = float(ctx.high_arr[i])
            low = float(ctx.low_arr[i])
            open_price = float(ctx.open_arr[i])
            now = ctx.dt_arr[i]
            _sig_val = float(ctx.sig_arr[i]) if ctx.has_signal else 0.0
            _entry_val = float(ctx.entry_arr[i]) if ctx.has_entry else None
            _sl_val = float(ctx.sl_arr[i]) if ctx.has_sl else None
            _tgt_val = float(ctx.tgt_arr[i]) if ctx.has_tgt else None
            _pat_val = str(ctx.pat_arr[i]) if ctx.has_pat else ""
            _reason_val = str(ctx.reason_arr[i]) if ctx.has_reason else ""
            _warmup_val = bool(ctx.warmup_arr[i]) if ctx.has_warmup else False
            _engine_val = str(ctx.engine_arr[i]) if ctx.has_engine else "scalp"
        elif ctx.loop_style == "itertuples":
            _i_idx, row = _iter_val
            i = _i_idx
            close = float(row.close)
            high = float(row.high)
            low = float(row.low)
            open_price = float(row.open)
            now = row.datetime
            _sig_val = float(row.signal) if ctx.has_signal else 0.0
            _entry_val = row.entry_price if ctx.has_entry else None
            _sl_val = row.stop_loss if ctx.has_sl else None
            _tgt_val = row.target if ctx.has_tgt else None
            _pat_val = str(row.pattern) if ctx.has_pat else ""
            _reason_val = str(row.signal_reason) if ctx.has_reason else ""
            _warmup_val = bool(row.is_warmup) if ctx.has_warmup else False
            _engine_val = str(row.entry_engine) if ctx.has_engine else "scalp"
        else:
            _i_idx, (_idx, row) = _iter_val
            i = _i_idx
            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])
            open_price = float(row["open"])
            now = row["datetime"]
            _sig_val = float(row.get("signal", 0)) if ctx.has_signal else 0.0
            _entry_val = row.get("entry_price") if ctx.has_entry else None
            _sl_val = row.get("stop_loss") if ctx.has_sl else None
            _tgt_val = row.get("target") if ctx.has_tgt else None
            _pat_val = str(row.get("pattern", "")) if ctx.has_pat else ""
            _reason_val = str(row.get("signal_reason", "")) if ctx.has_reason else ""
            _warmup_val = bool(row.get("is_warmup", False)) if ctx.has_warmup else False
            _engine_val = str(row.get("entry_engine", "scalp")) if ctx.has_engine else "scalp"

        return Bar(
            i=i, close=close, high=high, low=low, open_price=open_price,
            now=now, sig_val=_sig_val, entry_val=_entry_val, sl_val=_sl_val,
            tgt_val=_tgt_val, pat_val=_pat_val, reason_val=_reason_val,
            warmup_val=_warmup_val, engine_val=_engine_val,
        )
