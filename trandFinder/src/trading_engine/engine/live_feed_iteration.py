"""LiveFeedIterationMixin - verbatim methods extracted from live_engine.py."""

from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import time
from dataclasses import replace
from datetime import datetime, timedelta
import pandas as pd
from trading_engine.candles.builder import LiveBarBuilder
from trading_engine.candles.store import LiveBarStore
from trading_engine.execution.analyzer import safe_div
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.factories import DependencyContainer
from trading_engine.market_data import LiveFeedClient
from trading_engine.models import TimeFrame
from trading_engine.monitoring.driver import LiveFeedDriver
from trading_engine.monitoring.logging_config import _project_root, current_trace_id, trace_scope
from trading_engine.prompts import InputHandler
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides
from trading_engine.stability.engine import PF_CAP, rank_comparison_df
from trading_engine.storage.session import archive_old_sessions, build_output_dir, init_session, print_session_info, write_csv_with_metadata
from trading_engine.utils.clock import RealClock
from trading_engine.utils.guards import setup_pandas_strict_mode
from trading_engine.utils.json_loader import ConfigError
from trading_engine.utils.lint import run_merge_asof_direction_audit, run_negative_shift_ban, run_normalization_lookahead_check
from trading_engine.utils.validation import print_validation_summary, validate_config

_log = logging.getLogger(__name__)


class LiveFeedIterationMixin:
    def _iteration_body(self, config, repo, session_dir, iteration):
        def logger(message):
            return self._live_feed_log(session_dir, message)
        state_date = self._today()

        stamp = self._now().strftime("%H%M%S")
        tag = "all_presets" if getattr(config, "run_all_presets", False) else (
            f"preset{getattr(config, 'preset_key', '1') or '1'}"
        )
        run_dir = os.path.join(session_dir, f"run_{stamp}_{tag}")
        if os.path.isdir(run_dir):
            run_dir = f"{run_dir}_{iteration}_{os.urandom(3).hex()}"
        os.makedirs(run_dir, exist_ok=True)

        optimizer = TimeframeOptimizer(repo, self.container.strategy_factory)
        logger(f"backtest #{iteration} start -> {run_dir}")
        started = time.monotonic()

        # ---- 75Seconds: per-scan perf collector + one frozen snapshot ----
        from trading_engine.monitoring.sweep_perf import (
            SweepPerfCollector,
            perf_scope,
        )
        from trading_engine.execution.scan_snapshot import SnapshotManager

        perf = SweepPerfCollector(
            enabled=bool(getattr(config, "sweep_perf_enabled", True))
        )
        scan_snapshot = None
        snapshot_error = None
        if perf.enabled:
            with perf.stage("snapshot_freeze"):
                try:
                    scan_snapshot = SnapshotManager().freeze(
                        repo, config, live_mode=True, perf=perf
                    )
                except Exception as exc:
                    snapshot_error = str(exc)
                    _log.warning("[flow] iteration: snapshot freeze failed: %s", exc)
        else:
            try:
                scan_snapshot = SnapshotManager().freeze(
                    repo, config, live_mode=True, perf=perf
                )
            except Exception as exc:
                snapshot_error = str(exc)
                _log.warning("[flow] iteration: snapshot freeze failed: %s", exc)

        result = {
            "iteration": iteration,
            "run_dir": run_dir,
            "preset": "ALL" if getattr(config, "run_all_presets", False) else config.preset_key,
            "timeframe": "",
            "trades": 0,
            "pnl": 0.0,
            "error": "",
        }
        if snapshot_error:
            # A failed freeze must not kill the iteration: fall back to
            # per-optimize snapshots (optimizer builds its own when None).
            logger(f"backtest #{iteration} snapshot failed: {snapshot_error}")
            scan_snapshot = None
        try:
            with perf_scope(perf):
                if getattr(config, "run_all_presets", False):
                    _log.debug("[flow] iteration: run_all_presets sweep")
                    self._run_all_presets(
                        config,
                        live_mode=True,
                        per_scan_side_effects=False,
                        base_dir_override=run_dir,
                        state_dir_override=session_dir,
                        snapshot=scan_snapshot,
                        perf=perf,
                        repository=repo,
                    )
                    import glob
                    comparisons = sorted(
                        glob.glob(os.path.join(run_dir, "preset_comparison_*.csv")),
                        reverse=True,
                    )
                    if comparisons:
                        _log.debug("[flow] iteration: reading %s", comparisons[0])
                    winner = None
                    if comparisons:
                        try:
                            from trading_engine.engine.winner_selection import (
                                filter_failed_task_rows,
                            )

                            compare_df = pd.read_csv(comparisons[0], comment="#")
                            compare_df = filter_failed_task_rows(compare_df)
                            if not compare_df.empty:                                # Unified winner selection (single source of truth):
                                # only presets the stability engine did not switch
                                # OFF are executable, ranked by the canonical order
                                # (status priority, positive closed pnl, smoothed
                                # score, confidence, pf_20, expectancy_20, closed
                                # pnl, avg pnl). Hysteresis keeps the incumbent
                                # while it is still ACTIVE and competitive, and a
                                # net-negative-day gate stops promoting presets
                                # whose all-time profit factor is below 1.0 while
                                # healthier candidates exist.
                                if "status" in compare_df.columns:
                                    active_df = compare_df[
                                        compare_df["status"].astype(str).str.upper() != "OFF"
                                    ]
                                    if not active_df.empty:
                                        compare_df = self._rank_presets(active_df)
                                        winner = self._select_execution_winner(
                                            compare_df, session_dir, state_date)
                                    else:
                                        winner = None
                                else:
                                    winner = self._rank_presets(compare_df).iloc[0]
                                if winner is not None:
                                    result.update({
                                        "preset": str(winner.get("preset", "ALL")),
                                        "timeframe": str(winner.get("best_tf", "")),
                                        "trades": int(winner.get("total_trades", 0) or 0),
                                        "pnl": float(winner.get("total_closed_pnl",
                                                                winner.get("total_pnl", 0)) or 0.0),
                                    })
                                    # Negative-day guard: when the selected winner is
                                    # net-negative for the day (all-time PF < 1 AND
                                    # negative total pnl) or has no closed trades at
                                    # all, publish an exits-only write (partial=True)
                                    # so the bridge still reacts to closes but never
                                    # enters new positions off a losing or untested
                                    # preset. A healthy winner on a later scan flips
                                    # this back.
                                    neg_day = self._winner_negative_day(
                                        winner.to_dict())
                                    self._write_backtest_execution_state(
                                        run_dir, state_date, config,
                                        winner=winner.to_dict(), state_dir=session_dir,
                                        partial=neg_day,
                                    )
                        except Exception:
                            winner = None
                    if winner is None:
                        # No comparison file, empty comparison, no ACTIVE
                        # winner, or all failed tasks: publish an exits-only
                        # state (NO_VALID_TIMEFRAME) instead of leaving the
                        # previous state untouched - the bridge keeps closing
                        # existing positions but never enters new ones off a
                        # scan that produced no valid timeframe.
                        try:
                            self._write_backtest_execution_state(
                                run_dir, state_date, config, winner=None,
                                state_dir=session_dir, partial=True,
                                no_valid_timeframe=True,
                            )
                        except Exception:
                            pass
                else:
                    plan = (getattr(config, "run_plan", "single") or "single").lower()
                    if plan == "gradual":
                        stage = self._run_gradual(
                            optimizer, config, base_export=run_dir,
                            state_dir=session_dir, state_date=state_date,
                            snapshot=scan_snapshot, perf=perf,
                        )
                        if not stage:
                            raise RuntimeError("gradual plan produced no stage results")
                        summary_df = stage["summary_df"]
                        trades_by_tf = stage["trades_by_tf"]
                        best = stage["best"] or {}
                        output_dir = stage["export_dir"]
                        output_cfg = stage["config"]
                    else:
                        summary_df, top10, trades_by_tf = self._run_single(
                            optimizer, config, export_dir=run_dir,
                            state_dir=session_dir, state_date=state_date,
                            snapshot=scan_snapshot, perf=perf,
                        )
                        best = optimizer.best(summary_df, config) or {}
                        output_dir = run_dir
                        output_cfg = config
                    result.update({
                        "timeframe": str(best.get("timeframe", "")),
                        "trades": int(best.get("total_trades", 0) or 0),
                        "pnl": float(best.get("total_pnl", 0) or 0.0),
                    })
                    if summary_df is not None and not summary_df.empty:
                        latest_df = self._build_latest_values(output_dir, output_cfg)
                        self._print_latest_values(latest_df)
                        open_df = self._collect_open_positions(trades_by_tf, export_dir=output_dir)
                        self._print_open_positions(
                            open_df, title="OPEN POSITIONS (entry today, exit pending)"
                        )
                        self._print_single_signal_monitor(
                            output_dir, output_cfg, summary_df, optimizer
                        )
            result["elapsed_sec"] = round(time.monotonic() - started, 2)
            result["perf"] = perf.summary()
            perf.log_summary(scan_tag=f"#{iteration}", logger=_log)
            try:
                perf.write_report(
                    os.path.join(session_dir, "perf", f"perf_scan_{iteration}.json"),
                    csv_path=os.path.join(session_dir, "perf", "perf_scan_session.csv"),
                )
            except Exception:
                pass
            logger(f"backtest #{iteration} done in {result['elapsed_sec']}s")
        except Exception as exc:
            import traceback

            result["error"] = str(exc)
            result["elapsed_sec"] = round(time.monotonic() - started, 2)
            logger(f"backtest #{iteration} failed: {exc}")
            logger(f"backtest #{iteration} traceback:\n{traceback.format_exc()}")

        # Prune older run dirs EVERY iteration (not just at session start):
        # without this the session dir grows ~190 runs / ~52,683 files /
        # ~238 MB per day and floods the bridge's recursive watcher.
        try:
            self._cleanup_live_feed_runs(session_dir, config)
        except Exception:
            pass
        return result
    def _live_feed_log(self, session_dir, message):
        timestamp = self._now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [LIVE-FEED] {message}")
        # Bridge into the centralized logging system (additive: the console
        # print and the session log file above keep their original behavior).
        _log.info("%s", message)
        try:
            path = os.path.join(session_dir, "live_feed_run.log")
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(f"[{timestamp}] {message}\n")
        except Exception:
            pass
    def _append_live_feed_summary(self, session_dir, result, mode):
        row = pd.DataFrame([{
            "timestamp": self._now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "iteration": result.get("iteration", ""),
            "preset": result.get("preset", ""),
            "timeframe": result.get("timeframe", ""),
            "trades": result.get("trades", 0),
            "pnl": result.get("pnl", 0.0),
            "elapsed_sec": result.get("elapsed_sec", 0.0),
            "run_dir": result.get("run_dir", ""),
            "error": result.get("error", ""),
        }])
        path = os.path.join(session_dir, "live_feed_session_summary.csv")
        row.to_csv(path, mode="a", header=not os.path.isfile(path), index=False)
    def _cleanup_live_feed_runs(self, session_dir, config):
        keep = int(getattr(config, "live_feed_keep_last_runs", 10) or 0)
        if keep <= 0:
            return
        try:
            runs = sorted(
                entry for entry in os.listdir(session_dir)
                if entry.startswith("run_") and os.path.isdir(os.path.join(session_dir, entry))
            )
            for entry in runs[:-keep]:
                shutil.rmtree(os.path.join(session_dir, entry), ignore_errors=True)
        except Exception:
            pass

    @staticmethod
    def _winner_negative_day(winner):
        """True when the selected winner must be published exits-only.

        A winner is exits-only (partial=True) when it is net-negative for the
        day (all-time profit factor below 1.0 AND negative total pnl), OR it
        has no closed trades at all (zero trades = no evidence, never publish
        an untested preset as an active strategy), OR the required fields are
        missing (default safe). A malformed profit_factor string with
        total_trades > 0 is not proof of a negative day: the next scan
        re-evaluates with fresh numbers.
        """
        try:
            trades = int(float(winner.get("total_trades", 0) or 0))
        except (TypeError, ValueError):
            trades = 0
        if trades <= 0:
            return True
        try:
            pf = float(winner.get("profit_factor", 0) or 0)
            total_pnl = float(winner.get("total_pnl", 0) or 0)
        except (TypeError, ValueError):
            return False
        return pf < 1.0 and total_pnl < 0
