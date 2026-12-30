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


class _ReplayBarBuilder:
    """HISTORICAL-only facade over :class:`LiveBarBuilder`.

    ``LiveFeedDriver`` calls ``flush_expired()`` with no arguments, which
    reads the wall clock. During a replay the wall clock is unrelated to the
    simulated session, so this facade delegates ``flush_expired()`` with the
    replay clock's time instead. Every other attribute/method (``on_tick``,
    ``stats``, counters, ...) forwards to the wrapped builder unchanged.
    """

    def __init__(self, builder, clock):
        self._builder = builder
        self._clock = clock

    def on_tick(self, tick):
        return self._builder.on_tick(tick)

    def flush_expired(self, now=None):
        effective = self._clock.now() if now is None else now
        return self._builder.flush_expired(effective)

    def __getattr__(self, name):
        return getattr(self._builder, name)


class LiveFeedRunnerMixin:
    def run_live_feed_backtest(self, config, _validated: bool = False):
        from trading_engine.market_data import (
            apply_live_feed_env_overrides,
        )
        from trading_engine.utils.timezone import is_trading_day, ist_today

        config = apply_live_feed_env_overrides(config)
        # DATA_MODE=HISTORICAL: swap the clock BEFORE anything touches dates,
        # then clamp the warm-up window to the replay date (warm_up() reads
        # cfg.start_date/end_date - the data path itself is unchanged).
        self._clock = self._make_clock(config)
        data_mode = str(getattr(config, "data_mode", "LIVE") or "LIVE").upper()
        if data_mode == "HISTORICAL":
            replay_d = self._today()  # replay clock's date
            if str(getattr(config, "end_date", "") or "") > replay_d.isoformat():
                config = replace(config, end_date=replay_d.isoformat())
            want_start = (
                replay_d
                - timedelta(days=max(0, int(getattr(config, "live_feed_warmup_days", 10) or 10)))
            ).isoformat()
            if str(getattr(config, "start_date", "") or "") > want_start:
                config = replace(config, start_date=want_start)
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
        _offline_replay = (
            data_mode == "HISTORICAL"
            and str(os.getenv("LIVE_FEED_OFFLINE", "")).strip().lower()
            in ("1", "true", "yes", "y", "on")
        )
        if _offline_replay:
            cfg = replace(cfg, live_feed_use_rest_reconcile=False)
        # Session outputs resolve against the project root (like the .env,
        # logs and answers-file lookups), so the location is independent of
        # the working directory the engine was launched from. HISTORICAL
        # sessions use a replay_<date> root: identical internal layout, but
        # the optionChain bridge only scans live_feed_* folders, so replay
        # execution state can never trigger real orders.
        # TRADING_SESSION_DIR overrides the root for sandbox runs (e.g. a
        # parallel shadow test while a production live_feed_* session is
        # running); the bridge ignores folders outside live_feed_*.
        session_dir_env = str(os.getenv("TRADING_SESSION_DIR", "") or "").strip()
        if session_dir_env:
            session_dir = session_dir_env
        elif data_mode == "HISTORICAL":
            session_dir = str(_project_root() / "exports" / f"replay_{self._date_str()}")
        else:
            session_dir = str(
                _project_root() / "exports" / f"live_feed_{ist_today().strftime('%Y%m%d')}"
            )
        # Trace ID for this whole session: every log record emitted from now
        # (and from threads created inside this scope, e.g. the feed client)
        # carries it; each backtest iteration narrows it further (#<n>).
        session_prefix = "replay" if data_mode == "HISTORICAL" else "live"
        session_trace_id = f"{session_prefix}_{self._date_str()}_{self._now().strftime('%H%M%S')}"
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
            if _offline_replay:
                class _OfflineHistorical:
                    def fetch_intraday(self, from_date, to_date, interval, config=None):
                        return pd.DataFrame()
                    def fetch_daily(self, from_date, to_date, config=None):
                        return pd.DataFrame(
                            columns=["datetime", "open", "high", "low", "close"]
                        )
                try:
                    repo._historical = _OfflineHistorical()
                except Exception:
                    pass
                logger("offline historical replay: Dhan REST disabled")
            repo.configure(cfg)
            _log.debug("[flow] live: warm-up start")
            # HISTORICAL replay with a supplied warm-up file must NOT hit Dhan
            # REST first: seeding sets the repository warm-up-done flag so
            # repo.warm_up() returns the local file immediately (offline-safe
            # for both scripts/run_replay.py and run_answers.py flows).
            if data_mode == "HISTORICAL":
                _replay_warmup = str(
                    getattr(cfg, "replay_warmup_file", "") or ""
                ).strip()
                if _replay_warmup and os.path.isfile(_replay_warmup):
                    try:
                        _warm_df = pd.read_csv(_replay_warmup, comment="#")
                        repo.seed_warmup(_warm_df, persist=True)
                        logger(
                            f"warm-up seeded from {_replay_warmup} "
                            f"({len(_warm_df)} bar(s))"
                        )
                    except Exception as exc:
                        logger(
                            f"replay_warmup_file seed failed ({_replay_warmup}): {exc}"
                        )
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

            if data_mode == "HISTORICAL":
                # The live session loop, fed by recorded ticks instead of the
                # Dhan WebSocket. Market-open checks and the feed client are
                # skipped; everything downstream is the live code.
                self._run_historical_session(
                    cfg, repo, store, builder, session_dir, logger
                )
                return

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
            # 75Seconds: close the persistent parallel worker pool (if any).
            _close_pool = getattr(self, "_close_preset_worker_pool", None)
            if callable(_close_pool):
                try:
                    _close_pool()
                except Exception:
                    _log.debug("[flow] live: preset worker pool shutdown failed")
            self._session_trace_scope.__exit__(None, None, None)
    def _run_historical_session(self, cfg, repo, store, builder, session_dir,
                                logger):
        """DATA_MODE=HISTORICAL: run the SAME live session loop with the
        WebSocket replaced by a recorded-ticks source. No strategy/indicator/
        backtest logic lives here - only the transport swap."""
        from trading_engine.market_data.historical_tick_source import (
            HistoricalTickSource,
        )

        replay_date = self._today()
        date_str = replay_date.strftime("%Y%m%d")
        ticks_path = str(getattr(cfg, "replay_ticks_file", "") or "").strip()
        if not ticks_path:
            # Default: the ticks recorded by a live session on that date.
            ticks_path = str(
                _project_root() / "exports" / f"live_feed_{date_str}"
                / f"ticks_{date_str}.csv"
            )
        if not os.path.isfile(ticks_path):
            logger(f"ticks file not found: {ticks_path} - cannot replay")
            return

        # Fidelity: the live warm-up stops at "now" (session start). REST can
        # only return whole days, so truncate the fetched warm-up at the
        # replay start time - otherwise the first sweep would see the entire
        # replay day (lookahead) and replayed bars would be redundant.
        warmup_file = str(getattr(cfg, "replay_warmup_file", "") or "").strip()
        if warmup_file:
            if os.path.isfile(warmup_file):
                warm_df = pd.read_csv(warmup_file, comment="#")
                repo.seed_warmup(warm_df, persist=True)
                logger(f"warm-up seeded from {warmup_file} "
                       f"({len(warm_df)} bar(s))")
            else:
                logger(f"replay_warmup_file not found: {warmup_file} - "
                       f"keeping REST warm-up")
        self._truncate_warmup_at_replay_start(cfg, repo, store, logger)

        speed_raw = getattr(cfg, "replay_speed", None)
        replay_speed = 60.0 if speed_raw is None else float(speed_raw)  # 0 = instant
        source = HistoricalTickSource(
            ticks_path,
            speed=replay_speed,
            start_time=getattr(cfg, "replay_start_time", "") or None,
            end_time=getattr(cfg, "replay_end_time", "") or None,
            logger=logger,
            # Advance the session clock with the ticks so per-scan filenames,
            # logs and execution-state stamps use the replayed timestamps.
            clock=self._clock,
        )
        # The driver flushes the forming bar with the wall clock; during a
        # replay that time is unrelated to the session, so route the flush
        # through the replay clock (same LiveBarBuilder underneath).
        builder = _ReplayBarBuilder(builder, self._clock)
        # deadline=None: the loop's own driver.running check terminates the
        # session when the source is exhausted (same break path as a live
        # client stop), then the final iteration and report run.
        driver = LiveFeedDriver(source, builder, store, deadline=None, logger=logger)
        logger(
            f"historical tick source ready | replay_date={replay_date.isoformat()} "
            f"| speed={replay_speed:g}x | ticks_file={ticks_path}"
        )
        driver.start()
        self._run_live_feed_session(
            cfg, repo, store, driver, session_dir, logger, snapshot_mode=False
        )
    def _truncate_warmup_at_replay_start(self, cfg, repo, store, logger):
        """Drop warm-up bars at/after the replay start so the first sweep
        only sees data a live session would have seen at that moment.

        Updates the repository memo via seed_warmup (the optimizer reads the
        repo's merged view, not just the bar store).
        """
        start_raw = str(getattr(cfg, "replay_start_time", "") or "").strip()
        if not start_raw:
            return
        from trading_engine.utils.timezone import IST
        start_ts = pd.Timestamp(f"{self._today().isoformat()} {start_raw}")
        if start_ts.tz is None:
            start_ts = start_ts.tz_localize(IST)
        warm = repo.warm_up(cfg)
        if warm is None or warm.empty or "datetime" not in warm.columns:
            return
        before = len(warm)
        keep = warm[pd.to_datetime(warm["datetime"], errors="coerce") < start_ts]
        if len(keep) < before:
            repo.seed_warmup(keep, persist=True)
            logger(f"warm-up truncated at replay start {start_raw}: "
                   f"{before} -> {len(keep)} bar(s)")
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
                    coalesced = expected > 0 and elapsed > expected
                    perf_dict = result.get("perf")
                    if isinstance(perf_dict, dict):
                        perf_dict["trigger_coalesced"] = bool(coalesced)
                        perf_dict["trigger_interval_sec"] = float(expected)
                    if bool(getattr(cfg, "sweep_perf_enabled", True)):
                        try:
                            from trading_engine.monitoring.sweep_perf import patch_scan_report

                            patch_scan_report(
                                os.path.join(
                                    session_dir, "perf",
                                    f"perf_scan_{iteration}.json",
                                ),
                                {
                                    "trigger_coalesced": bool(coalesced),
                                    "trigger_interval_sec": float(expected),
                                },
                            )
                        except Exception:
                            pass
                    if coalesced:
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
