"""LiveFeedRunnerMixin - verbatim methods extracted from live_engine.py."""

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


class LiveFeedRunnerMixin:
    def run_live_feed_backtest(self, config, _validated: bool = False):
        from trading_engine.market_data import (
            apply_live_feed_env_overrides,
        )
        from trading_engine.utils.timezone import is_trading_day, ist_today

        config = apply_live_feed_env_overrides(config)
        # Keep start_date aligned with the effective warm-up window so the
        # LIVE_FEED_WARMUP_DAYS env override (applied above) actually
        # controls the live warm-up fetch: warm_up() reads cfg.start_date,
        # not live_feed_warmup_days. Only extend -- a user-provided
        # start_date older than the window is preserved.
        warmup_days = max(0, int(getattr(config, "live_feed_warmup_days", 10) or 0))
        eff_start = (ist_today() - timedelta(days=warmup_days)).isoformat()
        if str(getattr(config, "start_date", "")) > eff_start:
            config = replace(config, start_date=eff_start)
            print(f"  [LIVE-FEED] warm-up window extended to {warmup_days} "
                  f"day(s) -> {eff_start}")
        if not _validated:
            if not self._prepare_backtest(config, config.preset_label or "live feed"):
                print("  ABORT: Config validation errors must be fixed before running.")
                return
        snapshot_mode = (
            str(getattr(config, "live_feed_mode", "incremental") or "incremental").lower()
            == "snapshot"
        )
        builder = None
        repo = None
        plan = (getattr(config, "run_plan", "gradual") or "gradual").lower()
        if plan == "optimize":
            print("  [LIVE-FEED] plan=optimize is not supported for live-fed backtests. "
                  "Use single/gradual and optimize after the session.")
            return

        cfg = replace(
            config,
            live_feed_enabled=True,
            data_source="dhan_live_feed",
            live_mode=True,
            today_only=not bool(getattr(config, "live_feed_include_warmup_trades", False)),
        )
        # Session outputs resolve against the project root (like the .env,
        # logs and answers-file lookups), so the location is independent of
        # the working directory the engine was launched from.
        session_dir = str(
            _project_root() / "exports" / f"live_feed_{ist_today().strftime('%Y%m%d')}"
        )
        # Trace ID for this whole session: every log record emitted from now
        # (and from threads created inside this scope, e.g. the feed client)
        # carries it; each backtest iteration narrows it further (#<n>).
        session_trace_id = f"live_{self._date_str()}_{self._now().strftime('%H%M%S')}"
        self._session_trace_scope = trace_scope(session_trace_id)
        self._session_trace_scope.__enter__()
        _log.debug("[flow] live: session trace_id=%s", session_trace_id)
        os.makedirs(session_dir, exist_ok=True)
        self._cleanup_live_feed_runs(session_dir, cfg)

        def logger(message):
            return self._live_feed_log(session_dir, message)
        self._live_feed_log(
            session_dir,
            f"session start | symbol={cfg.symbol} | mode={cfg.live_feed_mode} "
            f"| trigger={cfg.live_feed_trigger_tf} | run_until={cfg.live_feed_run_until} "
            f"| warmup_days={getattr(cfg, 'live_feed_warmup_days', '?')} "
            f"| warmup_from={getattr(cfg, 'start_date', '?')}",
        )

        store = LiveBarStore(session_dir, config=cfg, logger=logger)
        _log.debug("[flow] live: bar store created | session_dir=%s", session_dir)
        try:
            try:
                repo = self.container.repository(
                    "dhan_live_feed", config=cfg, live_feed_store=store
                )
            except Exception as exc:
                logger(f"cannot initialize Dhan data source: {exc}")
                return
            _log.debug("[flow] live: repository created")
            repo.configure(cfg)
            _log.debug("[flow] live: warm-up start")
            repo.warm_up(cfg)
            logger(
                f"warm-up ready | warmup_bars={store.warmup_bar_count()} "
                f"| live_bars={store.live_bar_count()}"
            )
            builder = LiveBarBuilder(
                cfg, store, reconcile_fn=repo.reconcile_bar, logger=logger
            )
            _log.debug("[flow] live: bar builder created | reconcile=%s",
                              bool(repo.reconcile_bar))

            market_open = self._live_market_open(cfg)
            _log.debug("[flow] live: market open check -> %s", market_open)
            if not market_open:
                if not is_trading_day(ist_today(), getattr(cfg, "nse_holidays_path", None)):
                    logger("market is closed today (holiday/weekend); using snapshot mode")
                choice = self._prompt_live_feed_closed()
                _log.debug("[flow] live: closed-market choice -> %s", choice)
                if choice == "exit":
                    return
                if choice == "wait":
                    if not self._wait_for_live_feed_market_open(session_dir, cfg):
                        logger("wait interrupted; running snapshot on available REST data")
                        result = self._run_live_feed_iteration(cfg, repo, session_dir, 1)
                        self._append_live_feed_summary(session_dir, result, mode="snapshot")
                        return

            if not self._live_market_open(cfg):
                logger("market closed - running one-shot snapshot on latest REST data")
                result = self._run_live_feed_iteration(cfg, repo, session_dir, 1)
                self._append_live_feed_summary(session_dir, result, mode="snapshot")
                return

            try:
                client = LiveFeedClient(cfg, logger=logger)
            except Exception as exc:
                logger(f"cannot start live feed (check Dhan credentials): {exc}")
                return
            _log.debug(
                "[flow] live: feed client ready | segment=%s security_id=%s",
                client.exchange_segment, client.security_id,
            )

            deadline = self._live_feed_deadline(cfg)
            if deadline is not None:
                logger(f"run deadline: {deadline.strftime('%Y-%m-%d %H:%M:%S')} IST")
            _log.debug("[flow] live: deadline -> %s", deadline)

            driver = LiveFeedDriver(
                client, builder, store, deadline=deadline, logger=logger
            )
            try:
                driver.start()
                logger(f"live feed started | feed_mode={client.feed_mode}")
            except Exception as exc:
                logger(f"cannot start live feed (check Dhan credentials): {exc}")
                driver.stop()
                return

            _log.debug("[flow] live: entering session loop")
            self._run_live_feed_session(
                cfg, repo, store, driver, session_dir, logger, snapshot_mode
            )

        finally:
            store.close()
            _log.debug("[flow] live: bar store closed")
            self._session_trace_scope.__exit__(None, None, None)
    def _run_live_feed_session(self, cfg, repo, store, driver, session_dir,
                               logger, snapshot_mode: bool):
        """The live session loop: trigger detection, per-trigger iterations
        and the final report."""
        trigger_minutes = self._live_tf_minutes(cfg.live_feed_trigger_tf)
        interval_sec = max(1, int(getattr(cfg, "live_feed_recompute_interval_sec", 60) or 60))
        trigger_mode = str(getattr(cfg, "live_feed_recompute_on", "bar_close") or "bar_close").lower()

        iteration = 0
        last_backtest_count = 0
        pending_trigger = False
        last_run_marker = driver.now_marker()

        _log.debug(
            "[flow] session loop start | trigger_mode=%s trigger_minutes=%s "
            "interval_sec=%s snapshot=%s",
            trigger_mode, trigger_minutes, interval_sec, snapshot_mode,
        )
        try:
            while True:
                if driver.finished:
                    break
                fatal = driver.fatal_error
                if fatal:
                    logger(f"feed aborted: {fatal}")
                    break
                if driver.deadline_reached():
                    logger("run deadline reached")
                    break
                if not driver.running:
                    logger("feed client stopped unexpectedly")
                    break

                new_bars = driver.poll()
                if new_bars:
                    _log.debug(
                        "[flow] session: %d new finalized bar(s) %s -> %s",
                        len(new_bars),
                        new_bars[0].get("datetime"),
                        new_bars[-1].get("datetime"),
                    )

                if not snapshot_mode and new_bars:
                    if trigger_mode == "interval":
                        if driver.elapsed_seconds(last_run_marker) >= interval_sec:
                            pending_trigger = True
                    elif any(
                        self._is_live_trigger_bar(bar.get("datetime"), trigger_minutes, cfg)
                        for bar in new_bars
                    ):
                        pending_trigger = True

                if pending_trigger:
                    pending_trigger = False
                    iteration += 1
                    run_started = time.monotonic()
                    last_run_marker = driver.now_marker()
                    _log.debug("[flow] session: trigger fired -> iteration #%d", iteration)
                    result = self._run_live_feed_iteration(cfg, repo, session_dir, iteration)
                    last_backtest_count = store.live_bar_count()
                    self._append_live_feed_summary(session_dir, result, mode="incremental")
                    elapsed = time.monotonic() - run_started
                    expected = trigger_minutes * 60 if trigger_mode == "bar_close" else interval_sec
                    if expected > 0 and elapsed > expected:
                        logger(
                            f"backtest took {elapsed:.1f}s, longer than trigger "
                            f"interval {expected:.1f}s - triggers were coalesced"
                        )

                driver.pace()
        except KeyboardInterrupt:
            logger("Ctrl+C received - stopping feed and preparing final report")
        finally:
            driver.stop()

        if repo is not None:
            if store.live_bar_count() > last_backtest_count or snapshot_mode or iteration == 0:
                iteration += 1
                _log.debug("[flow] session: final iteration #%d", iteration)
                result = self._run_live_feed_iteration(cfg, repo, session_dir, iteration)
                self._append_live_feed_summary(session_dir, result, mode="final")
        logger(
            f"session finished | warmup_bars={store.warmup_bar_count()} "
            f"| live_bars={store.live_bar_count()} | ticks={store.tick_count()}"
        )
        _log.debug("[flow] session loop end")
    def _run_live_feed_iteration(self, config, repo, session_dir, iteration):
        """One backtest iteration under its own trace ID (session#iteration)."""
        with trace_scope(f"{current_trace_id()}#{iteration}"):
            return self._iteration_body(config, repo, session_dir, iteration)
