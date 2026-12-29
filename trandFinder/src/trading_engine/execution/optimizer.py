"""TimeframeOptimizer - resamples the market data per timeframe and runs
the per-TF backtest sweep.

The per-timeframe loop lives in OptimizerTfMixin (optimizer_tf.py); this
module keeps data fetching, resampling, MTF anchor computation and the
summary/top-10 finalization.
"""
from __future__ import annotations

import os
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from trading_engine.models import TimeFrame
from .backtester import BacktestService, _timeframe_minutes, _tf_min_bars
from ..utils.columns import strip_component_prefixes
from ..utils.timezone import IST
from ..utils.guards import (
    validate_signals_dataframe,
    validate_no_nan,
    defensive_copy,
    isolate_ohlcv,
    mark_readonly,
    reset_state_for_run,
    identify_forming_bars,
)
from .analyzer import PerformanceAnalyzer
from ..storage.session import write_csv_with_metadata
from .optimizer_tf import OptimizerTfMixin, _canonical_ist_datetime

_optimizer_log = logging.getLogger(__name__)


class TimeframeOptimizer(OptimizerTfMixin):
    def __init__(self, repository, strategy_factory):
        self.repository = repository
        self.strategy_factory = strategy_factory
        self.analyzer = PerformanceAnalyzer()

    def _resample(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        if df is None or df.empty:
            return df if df is not None else pd.DataFrame()
        if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df = df.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
        return (
            df.set_index("datetime")
              .resample(rule, closed="right", label="right")
              .agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
              .dropna()
              .reset_index()
        )

    def optimize(self, config, export_dir: Optional[str]=None, export_signals: bool=True, export_trades: bool=True, *, snapshot=None, feature_cache=None, perf=None, export_mode: Optional[str]=None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
        reset_state_for_run(config)

        mode = (config.evaluation_mode or "both").lower()
        timeframes = config.selected_timeframes or TimeFrame.optimizer_set()
        _optimizer_log.debug(
            "[optimizer] start | mode=%s timeframes=%s export_dir=%s "
            "start=%s end=%s",
            mode, [t.value for t in timeframes], export_dir,
            config.start_date, config.end_date,
        )

        if export_dir:
            os.makedirs(export_dir, exist_ok=True)

        # Export-mode override: 'none' runs in memory only (offline/benchmark).
        # resolve_export_mode raises when 'none' is requested for a live /
        # option-bridge session.
        if export_mode is not None:
            from .export_policy import resolve_export_mode

            resolved_mode = resolve_export_mode(
                config,
                live_mode=bool(getattr(config, "live_mode", False)),
                default=export_mode,
            )
            if resolved_mode == "none":
                export_signals = False
                export_trades = False

        # One immutable snapshot per optimize() call: fetch/resample/HTF-prep
        # happens once; every timeframe loop iteration reads frozen frames.
        # When the caller (live iteration) already froze a scan snapshot it is
        # reused verbatim so all presets/stages share the same revision.
        live_mode = bool(getattr(config, "live_mode", False))
        if snapshot is None:
            from .scan_snapshot import SnapshotManager

            snapshot = SnapshotManager(logger=_optimizer_log).freeze(
                self.repository,
                config,
                live_mode=live_mode,
                mode=getattr(config, "data_mode", None),
                perf=perf,
            )
        else:
            # Reuse the caller's frozen revision (75Seconds shared data cache).
            if perf is not None:
                perf.add_counter("snapshot_reuse", 1)

        frames = dict(snapshot.frames)

        _optimizer_log.debug(
            "[optimizer] frames ready | %s",
            {k: len(v) for k, v in frames.items()},
        )

        rows, trades_by_tf, all_trades_frames = self._run_optimizer_tfs(
            timeframes, frames, config, mode, export_dir, export_signals,
            export_trades, {}, {},
            snapshot.minutes_1m, snapshot.minutes_1h, snapshot.minutes_1d,
            snapshot=snapshot, feature_cache=feature_cache, perf=perf,
            export_mode=export_mode,
        )

        summary_df = pd.DataFrame(rows)
        if not summary_df.empty:
            min_trades = getattr(config, "min_trades_for_ranking", 5)
            if mode == "signals":
                summary_df["rankable"] = summary_df["total_signals"].fillna(0) >= min_trades
                summary_df = summary_df.sort_values(["rankable", "total_signals"], ascending=[False, False]).reset_index(drop=True)
            else:
                summary_df["rankable"] = summary_df["total_trades"].fillna(0) >= min_trades
                summary_df["_neg_pnl"] = summary_df["total_pnl"].apply(lambda x: x < 0 if pd.notna(x) else True)
                summary_df = summary_df.sort_values(["rankable", "_neg_pnl", "win_rate_pct", "total_pnl"], ascending=[False, True, False, False]).reset_index(drop=True)
                summary_df = summary_df.drop(columns=["_neg_pnl"])

        if mode == "signals" or not all_trades_frames:
            top10 = pd.DataFrame()
        else:
            all_trades = pd.concat(all_trades_frames, ignore_index=True)
            exit_str = all_trades["exit_time"].astype(str).fillna("")
            closed_mask = all_trades["exit_time"].notna() & (exit_str != "") & (exit_str.str.lower() != "nan")
            closed = all_trades[closed_mask].copy()
            if not closed.empty:
                closed["pnl"] = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
                top10 = closed.sort_values("pnl", ascending=False).head(10).reset_index(drop=True)
            else:
                top10 = closed

        return summary_df, top10, trades_by_tf

    def best(self, summary_df: pd.DataFrame, config):
        if summary_df is None or summary_df.empty:
            _optimizer_log.debug("[optimizer] best: empty summary -> None")
            return None

        # Exclude timeframes that were skipped by _preset_ok_for_tf (tight-TP filter)
        usable = summary_df[~summary_df["error"].astype(str).str.contains("skipped", na=False)]
        if usable.empty:
            usable = summary_df

        # If high-winrate mode is enabled, try to pick a timeframe meeting target win rate first.
        if getattr(config, "high_winrate_mode", False):
            target = float(getattr(config, "target_win_rate_pct", 80.0) or 80.0)
            if "win_rate_pct" in usable.columns:
                eligible = usable[usable["win_rate_pct"] >= target]
                if not eligible.empty:
                    best_row = eligible.sort_values(["win_rate_pct", "total_trades"], ascending=[False, False]).iloc[0].to_dict()
                    _optimizer_log.debug(
                        "[optimizer] best: high-winrate pick | tf=%s wr=%.1f%% "
                        "(target %.1f%%)",
                        best_row.get("timeframe"), best_row.get("win_rate_pct"), target,
                    )
                    return best_row

        rankable = usable[usable.get("rankable", False) == True]  # noqa: E712 (legacy verbatim)
        if rankable.empty:
            rankable = usable
        if rankable.empty:
            _optimizer_log.debug("[optimizer] best: no rankable rows -> None")
            return None
        best_row = rankable.iloc[0].to_dict()
        _optimizer_log.debug(
            "[optimizer] best: rankable pick | tf=%s trades=%s pnl=%s wr=%s%%",
            best_row.get("timeframe"), best_row.get("total_trades"),
            best_row.get("total_pnl"), best_row.get("win_rate_pct"),
        )
        return best_row
