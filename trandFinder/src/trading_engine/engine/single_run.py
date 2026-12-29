"""SingleRunMixin - verbatim methods extracted from live_engine.py."""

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


class SingleRunMixin:
    def _config_target_date(self, config, target_date=None):
        """Return the explicit target date, else today's IST date.

        The live engine only ever filters to the current trading day.
        """
        if target_date is not None:
            return target_date
        return self._today()
    def _prepare_backtest(self, config, context: str) -> bool:
        """Run the live-engine guards: pandas strict mode, look-ahead lint
        bans and config validation. No entry point may skip them."""
        _log.debug("[flow] prepare: context=%s", context)
        setup_pandas_strict_mode(config)
        _log.debug("[flow] prepare: pandas strict mode applied")
        run_negative_shift_ban(config)
        _log.debug("[flow] prepare: negative-shift ban passed")
        run_normalization_lookahead_check(config)
        _log.debug("[flow] prepare: normalization lookahead check passed")
        run_merge_asof_direction_audit(config)
        _log.debug("[flow] prepare: merge_asof direction audit passed")
        validation_result = validate_config(config)
        _log.debug(
            "[flow] prepare: config validation errors=%d warnings=%d",
            len(validation_result.errors),
            len(validation_result.warnings),
        )
        print_validation_summary(validation_result, context=context)
        return not validation_result.has_errors
    def run_timeframe_optimization(self):
        try:
            config = self.input_handler.collect()
            _log.debug(
                "[flow] config collected | preset=%s run_all_presets=%s plan=%s "
                "fast=%s slow=%s slope=%s",
                getattr(config, "preset_key", ""),
                getattr(config, "run_all_presets", False),
                getattr(config, "run_plan", ""),
                config.ema_fast_period,
                config.ema_slow_period,
                config.min_slope_degrees,
            )
        except ConfigError as e:
            print(f"\n  [CONFIG ERROR] {e}")
            print("  Aborting optimization. Fix the config/template file and retry.")
            return
        if not self._prepare_backtest(config, config.preset_label or "main config"):
            print("  ABORT: Config validation errors must be fixed before running.")
            return
        if (getattr(config, "live_feed_enabled", False)
                or str(getattr(config, "data_source", "")).lower() == "dhan_live_feed"):
            self.run_live_feed_backtest(config, _validated=True)
            return
        print(
            "  This engine implements the live market-feed flow only. "
            "Historical backtesting, replay and parameter optimization live "
            "in the original ema_backtesting_framework project."
        )
        return
    def _run_single(self, optimizer, config, export_dir: str | None = None,
                    state_dir: str | None = None, state_date=None,
                    *, snapshot=None, perf=None, export_policy=None):
        if export_dir is None:
            init_session()
            session_mode = str(getattr(config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
            export_dir = build_output_dir(
                base="exports",
                session_output_mode=session_mode,
                subdir="single",
            )
            print_session_info(export_dir)
        else:
            os.makedirs(export_dir, exist_ok=True)
        if export_policy is None:
            from trading_engine.execution.export_policy import ExportPolicy

            export_policy = ExportPolicy.resolve(
                config,
                live_mode=bool(getattr(config, "live_mode", False)),
                skip_essential_filter=True,
            )
        write_csvs = export_policy.wants_per_tf_csv(None)
        summary_df, top10, trades_by_tf = optimizer.optimize(
            config, export_dir=export_dir,
            export_signals=write_csvs, export_trades=write_csvs,
            snapshot=snapshot, perf=perf,
            export_mode=export_policy.mode,
        )
        if getattr(config, "today_only", False):
            self._filter_to_today(export_dir, trades_by_tf, config=config)
            summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, config)
            top10 = self._rebuild_top10(trades_by_tf)
        self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, config)
        best = optimizer.best(summary_df, config)
        self._write_backtest_execution_state(
            export_dir,
            state_date or self._execution_state_date(config),
            config,
            winner=self._single_execution_winner(export_dir, best, config),
            state_dir=state_dir,
        )
        return summary_df, top10, trades_by_tf

    # ------------------------------------------------------------------
    # Live market feed backtesting (DhanHQ MarketFeed v2)
    # ------------------------------------------------------------------
    def _run_gradual(self, optimizer, config, base_export: str | None = None,
                     state_dir: str | None = None, state_date=None,
                     *, snapshot=None, perf=None, export_policy=None):
        """Run the gradual stage plan for a live session.

        The caller passes ``base_export``/``state_dir`` so the stage logic
        writes under the live session directory. All stages share one frozen
        snapshot (75Seconds: load once per scan).
        """
        if base_export is None:
            init_session()
            session_mode = str(getattr(config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
            base_export = build_output_dir(
                base="exports",
                session_output_mode=session_mode,
                subdir="gradual",
            )
            print_session_info(base_export)
        os.makedirs(base_export, exist_ok=True)

        if export_policy is None:
            from trading_engine.execution.export_policy import ExportPolicy

            export_policy = ExportPolicy.resolve(
                config,
                live_mode=bool(getattr(config, "live_mode", False)),
                skip_essential_filter=True,
            )
        write_csvs = export_policy.wants_per_tf_csv(None)

        from .live_engine import _stage_sets

        combined = []
        last_stage = None
        for stage_name, tfs in _stage_sets():
            cfg = replace(config, selected_timeframes=tfs)

            export_dir = os.path.join(base_export, stage_name)
            if perf is not None and perf.enabled:
                with perf.stage(f"gradual:{stage_name}"):
                    summary_df, top10, trades_by_tf = optimizer.optimize(
                        cfg, export_dir=export_dir,
                        export_signals=write_csvs, export_trades=write_csvs,
                        snapshot=snapshot, perf=perf,
                        export_mode=export_policy.mode,
                    )
            else:
                summary_df, top10, trades_by_tf = optimizer.optimize(
                    cfg, export_dir=export_dir,
                    export_signals=write_csvs, export_trades=write_csvs,
                    snapshot=snapshot, perf=perf,
                    export_mode=export_policy.mode,
                )

            best = optimizer.best(summary_df, cfg)
            if best:
                combined.append(
                    f"{stage_name}: best={best.get('timeframe')} win_rate={float(best.get('win_rate_pct', 0)):.2f}% trades={int(best.get('total_trades', 0))}"
                )
            else:
                combined.append(f"{stage_name}: best=NA")

            if getattr(cfg, "today_only", False):
                self._filter_to_today(export_dir, trades_by_tf, config=cfg)
                summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, cfg)
                top10 = self._rebuild_top10(trades_by_tf)
                best = optimizer.best(summary_df, cfg)

            print()
            print("=" * 80)
            print(f"GRADUAL RUN: {stage_name} | TFs: {','.join([x.value for x in tfs])}")
            print("=" * 80)
            self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, cfg)
            self._write_backtest_execution_state(
                export_dir,
                state_date or self._execution_state_date(cfg),
                cfg,
                winner=self._single_execution_winner(export_dir, best, cfg),
                state_dir=state_dir,
            )
            last_stage = {
                "stage": stage_name,
                "export_dir": export_dir,
                "config": cfg,
                "summary_df": summary_df,
                "top10": top10,
                "trades_by_tf": trades_by_tf,
                "best": best or {},
            }

        combined_path = os.path.join(base_export, "gradual_plan_summary.txt")
        with open(combined_path, "w", encoding="utf-8") as f:
            f.write("\n".join(combined))
        print()
        print(f"Saved gradual plan summary: {combined_path}")
        return last_stage
