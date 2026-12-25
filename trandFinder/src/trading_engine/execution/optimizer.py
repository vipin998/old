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

    def optimize(self, config, export_dir: Optional[str]=None, export_signals: bool=True, export_trades: bool=True) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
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

        tf_names = {t.value for t in timeframes}
        need_1m = any(t in tf_names for t in ["1min","2min","3min","5min","10min","15min","30min"])
        # MTF anchor tiers (15m/1h/daily trends) feed htf/htf2 alignment for the
        # selected timeframes; fetch them even when 1h/4h/1d are not selected,
        # otherwise require_htf2_alignment silently no-ops (htf2 column absent).
        need_1h = any(t in tf_names for t in ["1h","4h"]) or need_1m
        need_1d = "1d" in tf_names or need_1m

        def _fetch_1m():
            try:
                return self.repository.fetch_intraday(config.start_date, config.end_date, 1, config=config)
            except Exception as e:
                _optimizer_log.warning("[optimizer] fetch 1m failed: %s", e)
                print(f"  WARN: Failed to fetch 1m data: {e}")
                return None

        def _fetch_1h():
            try:
                return self.repository.fetch_intraday(config.start_date, config.end_date, 60, config=config)
            except Exception as e:
                _optimizer_log.warning("[optimizer] fetch 1h failed: %s", e)
                print(f"  WARN: Failed to fetch 1h data: {e}")
                return None

        def _fetch_1d():
            try:
                return self.repository.fetch_daily(config.start_date, config.end_date, config=config)
            except Exception as e:
                _optimizer_log.warning("[optimizer] fetch 1d failed: %s", e)
                print(f"  WARN: Failed to fetch 1d data: {e}")
                return None

        futures = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            if need_1m:
                futures["1m"] = ex.submit(_fetch_1m)
            if need_1h:
                futures["1h"] = ex.submit(_fetch_1h)
            if need_1d:
                futures["1d"] = ex.submit(_fetch_1d)

            from ..utils.workers import safe_future_result_verbose, WorkerStatus

            def _fetch_with_guard(future, name):
                if future is None:
                    return None
                result, status, err_msg = safe_future_result_verbose(
                    future, timeout=None, label=f"data-fetch-{name}"
                )
                if status == WorkerStatus.WORKER_ERROR:
                    _optimizer_log.warning(
                        "[optimizer] data fetch worker %s crashed: %s", name, err_msg)
                    print(f"  WARN: Data fetch worker {name} crashed: {err_msg}")
                elif status == WorkerStatus.TIMED_OUT:
                    _optimizer_log.warning(
                        "[optimizer] data fetch worker %s timed out", name)
                    print(f"  WARN: Data fetch worker {name} timed out")
                return result

            base_1m = _fetch_with_guard(futures.get("1m"), "1m")
            base_1h = _fetch_with_guard(futures.get("1h"), "1h")
            base_1d = _fetch_with_guard(futures.get("1d"), "1d")

        if base_1m is None:
            need_1m = False
        if base_1h is None:
            need_1h = False
        if base_1d is None:
            need_1d = False

        _optimizer_log.debug(
            "[optimizer] fetched | 1m=%s rows 1h=%s rows 1d=%s rows",
            None if base_1m is None else len(base_1m),
            None if base_1h is None else len(base_1h),
            None if base_1d is None else len(base_1d),
        )

        frames: Dict[str, pd.DataFrame] = {}
        if base_1m is not None:
            frames.update({
                "1min": isolate_ohlcv(base_1m, config),
                "2min": self._resample(base_1m, "2min"),
                "3min": self._resample(base_1m, "3min"),
                "5min": self._resample(base_1m, "5min"),
                "10min": self._resample(base_1m, "10min"),
                "15min": self._resample(base_1m, "15min"),
                "30min": self._resample(base_1m, "30min"),
            })
        if base_1h is not None:
            frames.update({
                "1h": isolate_ohlcv(base_1h, config),
                "4h": self._resample(base_1h, "4h"),
            })
        if base_1d is not None:
            frames["1d"] = isolate_ohlcv(base_1d, config)

        for _tf in frames:
            mark_readonly(frames[_tf], config)

        _optimizer_log.debug(
            "[optimizer] frames ready | %s",
            {k: len(v) for k, v in frames.items()},
        )

        # ---- Pre-flight TF suitability: skip timeframes the range can't support ----
        # Total market minutes available per source base. A timeframe is only
        # run when its source has enough minutes to produce >= tf_min_bars bars.
        _minutes_1m = len(base_1m) if base_1m is not None else 0
        _minutes_1h = (len(base_1h) * 60) if base_1h is not None else 0
        _minutes_1d = (len(base_1d) * 1440) if base_1d is not None else 0


        # Some strategies hard-require a minimum bar count to generate
        # signals (e.g. EMAStrategy's NAN-GUARD: max(fast, slow, atr) x
        # warmup multiplier). When the strategy exposes that requirement,
        # align the TF-suitability preflight with it so TFs the date range
        # can only half-warm are skipped cleanly instead of crashing inside
        # the strategy after the preflight let them through.

        # Pre-compute anchor trends for tiered MTF signal filter
        #   1m/2m/3m/5m/10m  → align with 15m
        #   15m/30m           → align with 1h
        #   1h                → align with current day trend
        #   4h/1d             → align with last 5 days trend
        def _compute_trend(source_df, label, fast=12, slow=26, ms=25):
            if source_df is None:
                return None
            df = source_df.copy().sort_values("datetime")
            df["ema_fast"] = df["close"].ewm(span=fast, adjust=False).mean()
            df["ema_slow"] = df["close"].ewm(span=slow, adjust=False).mean()
            slope_mode = str(getattr(config, "mtf_slope_mode", "degrees") or "degrees")
            if slope_mode == "atr":
                # Scale-independent slope: ema.diff() / ATR instead of raw
                # arctan degrees (a 1-point move at a 25,000 index level is
                # ~45 degrees, so degrees are meaningless across levels).
                _tr1 = (df["high"] - df["low"]).abs()
                _tr2 = (df["high"] - df["close"].shift(1)).abs()
                _tr3 = (df["low"] - df["close"].shift(1)).abs()
                _tr = pd.concat([_tr1, _tr2, _tr3], axis=1).max(axis=1)
                _atr_anchor = _tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0.0, np.nan)
                df["_slope"] = df["ema_fast"].diff() / _atr_anchor
                _slope_min = float(getattr(config, "mtf_slope_atr_min", 0.10) or 0.10)
                df["_trend"] = 0
                df.loc[df["_slope"] >= _slope_min, "_trend"] = 1
                df.loc[df["_slope"] <= -_slope_min, "_trend"] = -1
            else:
                df["_slope"] = np.degrees(np.arctan(df["ema_fast"].diff()))
                df["_trend"] = 0
                df.loc[df["_slope"] >= ms, "_trend"] = 1
                df.loc[df["_slope"] <= -ms, "_trend"] = -1
            n_up = int((df["_trend"] == 1).sum())
            n_down = int((df["_trend"] == -1).sum())
            n_total = n_up + n_down + int((df["_trend"] == 0).sum())
            proportion = max(n_up, n_down) / n_total if n_total > 0 else 0.0
            _optimizer_log.debug(
                "[optimizer] MTF trend | label=%s up=%d down=%d neutral=%d "
                "strength=%.3f mode=%s",
                label, n_up, n_down, int((df['_trend']==0).sum()), proportion,
                slope_mode,
            )
            print(f"    [MTF] {label} trend: up={n_up} down={n_down} neutral={int((df['_trend']==0).sum())} bars "
                  f"(strength={proportion:.0%})")
            result = df[["datetime", "_trend", "_slope"]].rename(
                columns={"_trend": "htf_trend", "_slope": "htf_slope"})
            strength_mode = str(getattr(config, "mtf_strength_mode", "global") or "global")
            if strength_mode == "rolling":
                # Rolling strength: proportion of the dominant direction over a
                # recent window (default 12 bars) instead of the whole range.
                _lb = max(1, int(getattr(config, "mtf_strength_lookback_bars", 12) or 12))
                _up_roll = (result["htf_trend"] == 1).rolling(_lb, min_periods=1).mean()
                _dn_roll = (result["htf_trend"] == -1).rolling(_lb, min_periods=1).mean()
                result["htf_strength"] = pd.concat([_up_roll, _dn_roll], axis=1).max(axis=1)
            else:
                result["htf_strength"] = proportion
            return result

        # Daily / multi-day trend from 1d bars (last 5 days)
        htf_daily = _compute_trend(frames.get("1d"), "1d (5-day)")

        # Intraday 5m / 15m / 1h trends (5m exists so preset 32's 5m primary
        # anchor for 1m-class entries can flip earlier than the legacy 15m).
        htf_5m = _compute_trend(frames.get("5min"), "5m")
        htf_15m = _compute_trend(frames.get("15min"), "15m")
        htf_1h  = _compute_trend(frames.get("1h"), "1h")

        # Build a "current day bias" from intraday 1h bars.
        #   Count today's 1h bars: if more are bullish than bearish → +1, else → -1.
        #   This lets the 1h filter follow the real-time intraday direction.
        htf_today = None
        if "1h" in frames:
            h1 = frames["1h"].copy()
            from datetime import datetime
            today_str = datetime.now().date().isoformat()
            h1_today = h1[h1["datetime"].astype(str).str.startswith(today_str)]
            # Exclude the last bar (may be incomplete in live / today-only mode)
            if len(h1_today) > 1:
                h1_today = h1_today.iloc[:-1]
            if not h1_today.empty:
                bull = int((h1_today["close"] > h1_today["open"]).sum())
                bear = int((h1_today["close"] < h1_today["open"]).sum())
                bias = 1 if bull > bear else (-1 if bear > bull else 0)
                # Assign the bias to every bar of the day by using the earliest
                # 1h bar's datetime as the anchor for merge_asof
                first_dt = h1_today["datetime"].iloc[0]
                total = bull + bear
                proportion = max(bull, bear) / total if total > 0 else 0.0
                htf_today = pd.DataFrame({
                    "datetime": [pd.Timestamp(first_dt)],
                    "htf_trend": [bias],
                    "htf_slope": [0.0],
                    "htf_strength": [proportion],
                })
                trend_label = "BULL" if bias == 1 else ("BEAR" if bias == -1 else "NEUTRAL")
                print(f"    [MTF] today bias: {trend_label}  (bull={bull} bear={bear})")
            else:
                # No 1h bars for today yet — no filter
                print("    [MTF] today bias: no 1h bars yet -- no filter")

        htf_secondary = {
            "1min": htf_1h, "2min": htf_1h, "3min": htf_1h,
            "5min": htf_1h, "10min": htf_1h,
            "15min": htf_daily, "30min": htf_daily,
        }
        htf_by_target = {
            "1min": htf_15m, "2min": htf_15m, "3min": htf_15m,
            "5min": htf_15m, "10min": htf_15m,
            "15min": htf_1h, "30min": htf_1h,
            "1h": htf_today,
            "4h": htf_daily, "1d": htf_daily,
        }

        # Configurable MTF anchors for 1m-class entries. Preset 32 uses
        # 5min primary / 15min secondary so the veto can flip much earlier
        # than the legacy 15m/1h pair. Defaults preserve legacy behaviour.
        _anchor_map = {
            "5min": htf_5m, "15min": htf_15m, "1h": htf_1h, "1d": htf_daily,
        }
        _prim_1m = _anchor_map.get(
            str(getattr(config, "mtf_anchor_1m_primary", "15min") or "15min")
        )
        if _prim_1m is None:
            _prim_1m = htf_15m
        _sec_1m = _anchor_map.get(
            str(getattr(config, "mtf_anchor_1m_secondary", "1h") or "1h")
        )
        if _sec_1m is None:
            _sec_1m = htf_1h
        for _tf_k in ("1min", "2min", "3min", "5min", "10min"):
            htf_by_target[_tf_k] = _prim_1m
            htf_secondary[_tf_k] = _sec_1m

        rows, trades_by_tf, all_trades_frames = self._run_optimizer_tfs(
            timeframes, frames, config, mode, export_dir, export_signals,
            export_trades, htf_by_target, htf_secondary,
            _minutes_1m, _minutes_1h, _minutes_1d,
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
