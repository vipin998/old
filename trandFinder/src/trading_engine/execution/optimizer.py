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

from trading_engine.models import TaskStatus, TimeFrame
from trading_engine.models.task_status import (
    is_rankable_status,
    summarize_summary_statuses,
)
from ..strategies.warmup_planner import check_warmup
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

# Warm-up REST backfill cache: keyed by (symbol, start_date, end_date, tf_name)
# so every optimizer instance created during one scan reuses the same fetched
# wider window instead of re-hitting the REST API.
_EXT_FRAME_CACHE: Dict[tuple, pd.DataFrame] = {}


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

    # ------------------------------------------------------------------
    # Warm-up REST backfill (tf_warmup_backfill_rest)
    # ------------------------------------------------------------------
    def _strategy_warmup_floor(self, config) -> int:
        """The strategy's hard warm-up minimum for this timeframe.

        Mirrors the NAN-GUARD threshold in ``generate_signals``
        (``WarmupPlanner.min_bars_required``): a frame below it cannot seed
        its indicators and must take the one-line warm-up skip.
        """
        try:
            strategy = self.strategy_factory.create(
                getattr(config, "strategy_type", None))
            return max(0, int(strategy.min_bars_required(config)))
        except Exception as exc:
            _optimizer_log.debug("[backfill] warmup floor unavailable: %s", exc)
            return 0

    def _backfill_fetch_window(self, config):
        """(start, end) ISO window for the backfill REST fetch.

        The configured range widened backwards by ``tf_warmup_backfill_days``
        calendar days so a short range can reach the warm-up minimum.
        """
        try:
            start = pd.Timestamp(config.start_date)
            days = max(1, int(getattr(config, "tf_warmup_backfill_days", 60) or 60))
            start = (start - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        except Exception:
            start = str(config.start_date)
        return start, str(config.end_date)

    def _fetch_rest_wide_frame(self, hist, tf_name, config):
        """Fetch a wider REST window for a deficient higher TF.

        4h extends from 60-min intraday bars (resampled); 1h uses 60-min
        bars directly; 1d uses the daily endpoint; intraday TFs fetch their
        native interval. Offline stubs (empty frames) come back as-is.
        """
        start, end = self._backfill_fetch_window(config)
        if tf_name == "1d":
            return hist.fetch_daily(start, end, config=config)
        if tf_name in ("4h", "1h"):
            base = hist.fetch_intraday(start, end, 60, config=config)
            if base is None or getattr(base, "empty", False):
                return base
            if tf_name == "1h":
                return base
            return self._resample(base, "4h")
        if tf_name.endswith("min"):
            mins = int(tf_name.replace("min", ""))
            return hist.fetch_intraday(start, end, mins, config=config)
        _optimizer_log.debug("[backfill] %s: no REST fetch mapping", tf_name)
        return pd.DataFrame()

    def _merge_extended_frame(self, frame, extended):
        """Union of the existing frame and the fetched wider window."""
        cols = [c for c in
                ("datetime", "open", "high", "low", "close", "volume")
                if c in frame.columns and c in extended.columns]
        if "datetime" not in cols:
            return extended
        try:
            merged = pd.concat([extended[cols], frame[cols]],
                               ignore_index=True)
            merged = merged.drop_duplicates(subset=["datetime"], keep="first")
            merged = merged.sort_values("datetime").reset_index(drop=True)
            return merged
        except Exception:
            return extended

    def _extend_deficient_tf_frames(self, frames, timeframes, config):
        """Warm-up REST backfill: extend higher-TF frames below the warm-up
        minimum from a wider Dhan REST window (tf_warmup_backfill_rest).

        Mutates ``frames`` in place. Offline stubs (empty fetches) and
        failures leave the frame untouched so the TF takes its one-line
        warm-up skip. Extended frames are cached in ``_EXT_FRAME_CACHE`` by
        (symbol, start, end, tf) so every optimizer instance in a scan
        reuses the same fetched window.
        """
        if not bool(getattr(config, "tf_warmup_backfill_rest", True)):
            _optimizer_log.debug(
                "[backfill] disabled via tf_warmup_backfill_rest")
            return frames
        hist = None
        repo = getattr(self, "repository", None)
        if repo is not None:
            hist = getattr(repo, "_historical", None)
        if hist is None:
            return frames
        for tf in timeframes:
            tf_name = tf.value if hasattr(tf, "value") else str(tf)
            frame = frames.get(tf_name)
            if frame is None or getattr(frame, "empty", False):
                continue
            floor = self._strategy_warmup_floor(replace(config, timeframe=tf))
            if floor <= 0:
                continue
            # Count valid, completed bars (NaN/gapped/forming rows excluded),
            # not raw row count: a frame with junk rows still needs backfill.
            if check_warmup(frame, floor).ok:
                continue
            key = (str(getattr(config, "symbol", "")),
                   str(config.start_date), str(config.end_date), tf_name)
            cached = _EXT_FRAME_CACHE.get(key)
            if cached is not None:
                _optimizer_log.debug(
                    "[backfill] %s: cached extended frame (%d bars)",
                    tf_name, len(cached),
                )
                frames[tf_name] = cached
                continue
            try:
                extended = self._fetch_rest_wide_frame(hist, tf_name, config)
            except Exception as exc:
                _optimizer_log.debug(
                    "[backfill] %s: fetch failed (%s) - frame untouched",
                    tf_name, exc,
                )
                continue
            if extended is None or extended.empty:
                _optimizer_log.debug(
                    "[backfill] %s: empty REST fetch - frame untouched",
                    tf_name,
                )
                continue
            merged = self._merge_extended_frame(frame, extended)
            if merged is None or len(merged) <= len(frame):
                _optimizer_log.debug(
                    "[backfill] %s: fetch did not extend the frame (%d bars)",
                    tf_name, 0 if merged is None else len(merged),
                )
                continue
            _EXT_FRAME_CACHE[key] = merged
            frames[tf_name] = merged
            _optimizer_log.info(
                "[backfill] %s: extended %d -> %d bars via REST",
                tf_name, len(frame), len(merged),
            )
        return frames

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
            if "status" in summary_df.columns:
                task_ok = summary_df["status"].map(
                    lambda v: pd.notna(v) and is_rankable_status(v)
                ).astype(bool)
            else:
                task_ok = pd.Series(True, index=summary_df.index)
            if mode == "signals":
                summary_df["rankable"] = (
                    task_ok
                    & (summary_df["total_signals"].fillna(0) >= min_trades)
                )
                summary_df = summary_df.sort_values(
                    ["rankable", "total_signals"],
                    ascending=[False, False],
                ).reset_index(drop=True)
            else:
                summary_df["rankable"] = (
                    task_ok
                    & (summary_df["total_trades"].fillna(0) >= min_trades)
                )
                summary_df["_neg_pnl"] = summary_df["total_pnl"].apply(
                    lambda x: x < 0 if pd.notna(x) else True
                )
                summary_df = summary_df.sort_values(
                    ["rankable", "_neg_pnl", "win_rate_pct", "total_pnl"],
                    ascending=[False, True, False, False],
                ).reset_index(drop=True)
                summary_df = summary_df.drop(columns=["_neg_pnl"])

        # Machine-readable sweep outcome: failed/insufficient timeframes are
        # never rankable, and an all-failed sweep is NO_VALID_TIMEFRAME.
        _outcome = summarize_summary_statuses(summary_df)
        summary_df.attrs["sweep_status"] = _outcome["status"]
        summary_df.attrs["failed_timeframes"] = list(
            _outcome["failed_timeframes"]
        )
        summary_df.attrs["ok_timeframes"] = list(_outcome["ok_timeframes"])
        summary_df.attrs["insufficient_timeframes"] = list(
            _outcome["insufficient_timeframes"]
        )
        summary_df.attrs["task_outcome"] = _outcome
        self.last_sweep_outcome = _outcome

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

        # Exclude failed/insufficient tasks and skipped timeframes from
        # ranking. Failed rows must never masquerade as zero-trade results;
        # when nothing is usable the answer is None (NO_VALID_TIMEFRAME),
        # never an arbitrary failed row.
        usable = summary_df
        if "error" in usable.columns:
            usable = usable[
                ~usable["error"].astype(str).str.contains("skipped", na=False)
            ]
        if "status" in usable.columns:
            usable = usable[
                usable["status"].map(
                    lambda v: pd.notna(v) and is_rankable_status(v)
                ).astype(bool)
            ]
        if usable.empty:
            _optimizer_log.debug("[optimizer] best: no successful timeframe -> None")
            return None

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

        if "rankable" in usable.columns:
            rankable = usable[usable["rankable"] == True]  # noqa: E712
        else:
            rankable = usable
        if rankable.empty:
            # Successful rows exist but below the evidence threshold: keep
            # choosing among successful rows (legacy behaviour), never failed.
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
