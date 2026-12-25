"""BacktestService - the bar-by-bar backtest engine (orchestrator).

The bar loop is split across single-responsibility mixins: setup
(backtest_setup.py), exit guards (backtest_exits.py), SL/TP resolution
(backtest_sltp.py), pending confirmation (backtest_pending.py), entry
filter (backtest_entries.py), plus the trade-lifecycle mixins from the
phase-A split. Module helpers were extracted to backtest_helpers.py /
backtest_math.py and are re-exported here for backward compatibility.
"""
from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from trading_engine.models import Trade, TradeType
from ..utils.columns import validate_no_column_collisions
from ..utils.guards import validate_signals_dataframe, validate_no_nan
from ..storage.session import get_session_short

from .backtest_context import BarLoopContext
from .backtest_helpers import (MIN_MTF_STRENGTH, _TIMEFRAME_MINUTES, _timeframe_minutes,
                             _DEFAULT_TF_MIN_BARS, _normalize_tf_min_bar_key, _tf_min_bars,
                             _parse_hhmm, _expected_bars_per_session,
                             _build_eod_exit_mask, _expected_bars_per_session_from_times,
                             _validate_session_bar_counts)
from .backtest_math import (_is_nan, _crossed_below, _crossed_above, _near_miss,
                           _resolve_same_bar_sl_tp, _same_bar_sl_tp_warning, _safe_round,
                           apply_slippage, _is_gap_bar, _resolve_multi_tp_gap)
from .backtest_entries import BacktestEntriesMixin
from .backtest_exits import BacktestExitsMixin
from .backtest_pending import BacktestPendingMixin
from .backtest_setup import BacktestSetupMixin
from .backtest_sltp import BacktestSltpMixin
from .exit_trailing import ExitTrailingMixin
from .target_levels import TargetLevelsMixin
from .trade_costs import TradeCostsMixin
from .trade_management import TradeManagementMixin

_backtest_log = logging.getLogger(__name__)


class BacktestService(BacktestSetupMixin, BacktestExitsMixin, BacktestSltpMixin,
                      BacktestPendingMixin, BacktestEntriesMixin,
                      ExitTrailingMixin, TargetLevelsMixin, TradeCostsMixin,
                      TradeManagementMixin):
    def __init__(self, strategy):
        self.strategy = strategy
        self._lookahead_checked = False
        self._trade_counter = 0
        self._session_short = get_session_short() or "0000"


    def reset(self):
        self._lookahead_checked = False
        if hasattr(self, "_mtf_skip_count"):
            del self._mtf_skip_count

    def _validate_no_lookahead(self, df, config):
        if self._lookahead_checked:
            return
        if not bool(getattr(config, "lookahead_check_enabled", False)):
            return
        self._lookahead_checked = True

        htf_cols = [c for c in ("htf_trend", "htf2_trend") if c in df.columns]
        if not htf_cols:
            return

        parity = bool(getattr(config, "htf_backtest_live_parity", True))
        lag = int(getattr(config, "htf_lag_bars", 1)) if parity else 0
        lookahead_shift = -(lag + 1)

        threshold_pct = float(getattr(config, "lookahead_pnl_diff_threshold_pct", 1.0))
        shifted = df[htf_cols].shift(lookahead_shift)
        valid_mask = shifted.notna().all(axis=1) & df[htf_cols].notna().all(axis=1)
        valid_len = int(valid_mask.sum())
        if valid_len == 0:
            return
        diffs = {}
        for col in htf_cols:
            stale_count = int(((shifted.loc[valid_mask, col] != df.loc[valid_mask, col])).sum())
            diffs[col] = stale_count

        for col, stale_count in diffs.items():
            if stale_count > 0:
                pct = stale_count / len(df) * 100
                if pct >= threshold_pct:
                    _backtest_log.error(
                        "[backtest] lookahead bias detected | col=%s stale=%d/%d (%.1f%% >= %.1f%%)",
                        col, stale_count, len(df), pct, threshold_pct,
                    )
                    raise ValueError(
                        f"LOOKAHEAD BIAS DETECTED: '{col}' differs from its lagged value "
                        f"on {stale_count}/{len(df)} bars ({pct:.1f}%). "
                        f"Verify all .resample() calls use closed='right', label='right'."
                    )
                _backtest_log.debug(
                    "[backtest] lookahead check | col=%s stale=%d/%d (%.1f%%)",
                    col, stale_count, len(df), pct,
                )
                print(f"  [LOOKAHEAD-CHECK] '{col}': {stale_count}/{len(df)} bars affected ({pct:.1f}% < {threshold_pct}%)")

        if all(v == 0 for v in diffs.values()):
            _backtest_log.debug(
                "[backtest] lookahead check passed | cols=%s", htf_cols)
            print("  [LOOKAHEAD-CHECK] passed -- no lookahead bias detected in HTF columns")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def run(self, data, config, signals=None, signals_validated=False):
        self.reset()

        # Empty DataFrame guard: refuse to run instead of silently reporting
        # "0 trades" when a resample/range produced no bars.
        if data is None or len(data) == 0:
            status = str(getattr(config, "empty_df_result_status", "insufficient_data")
                         or "insufficient_data")
            _backtest_log.error(
                "[backtest] empty DataFrame -> abort | status=%s", status)
            raise ValueError(
                f"[{status}] No data to backtest: received an empty DataFrame. "
                f"The date range may be too short for this timeframe."
            )

        _backtest_log.debug(
            "[backtest] run start | bars=%d cols=%s timeframe=%s",
            len(data), sorted(data.columns),
            str(getattr(config, "timeframe", "?")),
        )

        # Callers that already generated and validated signals (e.g.
        # TimeframeOptimizer) pass them in so the strategy is not run twice
        # and the same frame is not re-validated.
        if signals is None:
            signals = self.strategy.generate_signals(data, config)
            signals_validated = False
            _backtest_log.debug(
                "[backtest] signals generated | rows=%d",
                len(signals),
            )
        _partial_summary = signals.attrs.get("_partial_session_summary")
        trades = []
        open_trade = None

        # Column collision guard: reject silently-overwritten columns from
        # different components (e.g. two "signal" columns with different types).
        if bool(getattr(config, "column_collision_check_enabled", True)):
            validate_no_column_collisions(signals, context="backtest")

        self._validate_no_lookahead(signals, config)

        if getattr(config, "pre_backtest_data_validation", True) and not signals_validated:
            validate_signals_dataframe(signals)

        if not signals_validated:
            validate_no_nan(signals, context="backtest", config=config)

        # ---- Index integrity ----
        if bool(getattr(config, "reset_index_before_backtest", True)):
            if not (signals.index.is_monotonic_increasing
                    and (signals.index == range(len(signals))).all()
                    and signals.index.is_unique):
                _backtest_log.debug("[backtest] index reset applied (drop=True)")
                signals = signals.reset_index(drop=True)

        if bool(getattr(config, "index_integrity_check", True)):
            if not signals.index.is_monotonic_increasing:
                raise ValueError(
                    f"[INDEX] DataFrame index is not monotonically increasing. "
                    f"First 5 indices: {list(signals.index[:5])}. "
                    f"Run with reset_index_before_backtest=True or fix data source."
                )
            if not signals.index.is_unique:
                dup_indices = signals.index[signals.index.duplicated()].unique()
                raise ValueError(
                    f"[INDEX] DataFrame index has {len(dup_indices)} duplicate values: "
                    f"{list(dup_indices[:10])}. Check for duplicate timestamps in source data."
                )

        total_bars = len(signals)
        warmup_bars = int(signals.attrs.get("warmup_bars", 0))
        tradeable_bars = total_bars - warmup_bars
        _backtest_log.debug(
            "[backtest] bars | total=%d warmup=%d tradeable=%d",
            total_bars, warmup_bars, tradeable_bars,
        )
        print(f"  [BARS] total={total_bars}, warmup={warmup_bars}, tradeable={tradeable_bars}")

        if _partial_summary:
            self._print_session_composition(_partial_summary, config, tradeable_bars)

        ctx = self._prepare_loop(signals, config, total_bars, warmup_bars, tradeable_bars)

        for _i, _iter_val in enumerate(ctx.iter):
            bar = self._read_bar(ctx, _i, _iter_val)

            # ---- Intraday EOD close (date change) ----
            # ---- Intraday EOD bar.close (date change) ----
            if ctx.eod_close and ctx.prev_dt is not None:
                try:
                    prev_date = ctx.prev_dt.date() if hasattr(ctx.prev_dt, "date") else None
                    cur_date = bar.now.date() if hasattr(bar.now, "date") else None
                except Exception:
                    prev_date = cur_date = None
                if prev_date is not None and cur_date is not None and cur_date != prev_date:
                    if ctx.open_trade is not None:
                        _backtest_log.debug(
                            "[backtest] EOD date-change close | bar=%s trade=%s",
                            ctx.prev_dt, ctx.open_trade.trade_id,
                        )
                        self._close_open_trade(ctx.open_trade, ctx.prev_dt, ctx.prev_close, "EOD", config)
                        ctx.open_trade = None
                    ctx.pending = None

            # Capture previous bar's close (for gap detection)
            # Capture previous bar's bar.close (for gap detection)
            if ctx.prev_close is not None:
                ctx.prev_close_actual = ctx.prev_close
            else:
                ctx.prev_close_actual = None
            ctx.prev_dt = bar.now
            ctx.prev_close = bar.close

            # ---- EOD close (session-end based; avoids timestamp fencepost) ----
            # ---- EOD bar.close (session-end based; avoids timestamp fencepost) ----
            if ctx.eod_close and ctx.open_trade is not None and ctx.eod_exit_mask[bar.i]:
                _backtest_log.debug(
                    "[backtest] EOD mask close | bar=%s trade=%s",
                    bar.now, ctx.open_trade.trade_id,
                )
                self._close_open_trade(ctx.open_trade, bar.now, bar.close, "EOD", config)
                ctx.open_trade = None

            # ---- Exit checks for open trade ----
            if ctx.open_trade is not None:
                if self._bar_exit_guards(ctx, bar, config) == "continue":
                    continue
                if self._bar_sltp_phase(ctx, bar, config) == "continue":
                    continue
            else:
                ctx.bars_since_last_trade += 1

            # ---- Pending entry confirmation (next bar) ----
            if ctx.pending is not None:
                if self._bar_pending_phase(ctx, bar, config) == "continue":
                    continue

            # ---- MTF trend filter + new entry ----
            if self._bar_entry_phase(ctx, bar, config) == "continue":
                continue

        # ---- MTF debug: report how many signals were filtered ----
        if hasattr(self, '_mtf_skip_count') and self._mtf_skip_count > 0:
            tf_str = getattr(config, 'timeframe', '')
            print(f"      [MTF] {tf_str}: filtered {self._mtf_skip_count} signals opposing HTF trend")
            _backtest_log.debug(
                "[backtest] MTF filter | tf=%s filtered=%d signals opposing HTF trend",
                tf_str, self._mtf_skip_count,
            )

        # ---- End-of-data force close ----
        ctx.live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
        if ctx.open_trade is not None and config.eod_close and not signals.empty and not ctx.live_mode:
            last = signals.iloc[-1]
            _backtest_log.debug(
                "[backtest] end-of-data force close | trade=%s last_bar=%s",
                ctx.open_trade.trade_id, last["datetime"],
            )
            self._close_open_trade(ctx.open_trade, last["datetime"], float(last["close"]), "EOD", config)

        # ---- Bar count consistency check ----
        if bool(getattr(config, "bar_count_consistency_check", True)):
            bars_processed = len(signals)
            if bars_processed != total_bars:
                _backtest_log.warning(
                    "[backtest] bar count mismatch | processed=%d != total=%d",
                    bars_processed, total_bars,
                )
                print(
                    f"  [BARS] ERROR: bars_processed={bars_processed} != total_bars={total_bars}. "
                    f"Possible data corruption or index mismatch."
                )

        _backtest_log.debug(
            "[backtest] run done | trades=%d open=%d bars=%d",
            len(ctx.trades),
            sum(1 for t in ctx.trades if t.is_open),
            len(signals),
        )
        return ctx.trades, signals

        return ctx.trades, signals
