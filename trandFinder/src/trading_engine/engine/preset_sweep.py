"""PresetSweepMixin - extracted from live_engine.py._run_all_presets."""

from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import time
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from datetime import datetime, timedelta
import pandas as pd
from trading_engine.execution.analyzer import safe_div
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.execution.preset_worker import (
    PresetTask,
    PresetWorkerPool,
    WorkerSettings,
)
from trading_engine.execution.preset_runner import PresetComputeResult
from trading_engine.execution.scan_snapshot import SnapshotManager
from trading_engine.execution.export_policy import ExportPolicy
from trading_engine.models import TaskStatus, TimeFrame
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides
from trading_engine.stability.engine import PF_CAP, rank_comparison_df
from trading_engine.storage.session import archive_old_sessions, build_output_dir, init_session, print_session_info, write_csv_with_metadata
from trading_engine.utils.clock import RealClock
from trading_engine.utils.guards import setup_pandas_strict_mode
from trading_engine.utils.lint import run_merge_asof_direction_audit, run_negative_shift_ban, run_normalization_lookahead_check
from trading_engine.utils.validation import print_validation_summary, validate_config

_log = logging.getLogger(__name__)

# Minimum #1 finishes before the stable-winner skip optimization activates
# (canonical home of this constant; live_engine re-exports it for
# ``trading_engine.engine``). Overridable via LIVE_SKIP_MIN_FIRSTS.
STABLE_WINNER_MIN_FIRSTS = 5


class PresetSweepMixin:
    # ------------------------------------------------------------------
    # parallel pool lifecycle (persistent across scans; created once)
    # ------------------------------------------------------------------
    def _parallel_plan(self, config):
        """(enabled, effective_workers, reason) for parallel execution."""
        enabled = bool(getattr(config, "parallel_preset_enabled", False))
        if not enabled:
            return False, 1, "PARALLEL_PRESET_ENABLED=False (serial default)"
        from trading_engine.execution.system_resources import admit_parallel

        ok, effective, reason = admit_parallel(
            int(getattr(config, "live_backtest_workers", 1) or 1),
            int(getattr(config, "parallel_worker_max", 4) or 4),
            int(getattr(config, "parallel_reserved_cpu_cores", 2) or 0),
            float(getattr(config, "parallel_reserved_ram_gb", 4.0) or 0.0),
        )
        if not ok:
            return False, 1, f"parallel fallback: {reason}"
        return True, effective, reason

    def _ensure_preset_worker_pool(self, config, workers, export_mode, perf=None):
        """Create the persistent pool once per session (Windows spawn)."""
        pool = getattr(self, "_preset_pool", None)
        broken = getattr(self, "_preset_pool_broken", False)
        pool_workers = getattr(self, "_preset_pool_workers", 0)
        if pool is not None and not broken and pool_workers == workers:
            return pool, False
        self._close_preset_worker_pool()
        started = time.monotonic()
        settings = WorkerSettings(
            snapshot_cache_root=str(
                os.environ.get(
                    "SWEEP_SNAPSHOT_CACHE_DIR",
                    os.path.join("exports", ".scan_cache", "snapshots"),
                )
            ),
            snapshot_cache_enabled=bool(
                getattr(config, "parallel_snapshot_cache_enabled", True)
            ),
            max_cached_revisions=2,
            export_mode=export_mode,
        )
        try:
            pool = PresetWorkerPool(workers, initargs=(settings,))
        except Exception as exc:
            _log.warning("[flow] sweep: worker pool creation failed (%s) - serial", exc)
            print(f"  [OPT] Parallel worker pool creation failed ({exc}) - "
                  f"falling back to serial")
            self._preset_pool = None
            self._preset_pool_broken = False
            return None, False
        self._preset_pool = pool
        self._preset_pool_workers = workers
        self._preset_pool_broken = False
        if perf is not None and perf.enabled:
            perf.record_ms("worker_startup", (time.monotonic() - started) * 1000.0)
        return pool, True

    def _close_preset_worker_pool(self):
        pool = getattr(self, "_preset_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                try:
                    pool.shutdown(wait=False)
                except Exception:
                    pass
        self._preset_pool = None
        self._preset_pool_broken = False
        self._preset_pool_workers = 0

    def _preset_export_dir(self, base_dir, key, label, live_mode):
        safe_label = label.replace(' ', '_').replace('(', '').replace(')', '')
        for _ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
            safe_label = safe_label.replace(_ch, '-')
        tag = f"preset{key}_{safe_label}"
        return os.path.join(
            base_dir, tag if not live_mode else f"live_{self._date_str()}_{tag}"
        )

    def _run_all_presets(self, base_config, live_mode: bool, per_day_date=None,
                         per_scan_side_effects: bool = True,
                         base_dir_override: str | None = None,
                         state_dir_override: str | None = None,
                         *, snapshot=None, perf=None, export_policy=None,
                         repository=None):
        setup_pandas_strict_mode(base_config)
        run_negative_shift_ban(base_config)
        run_normalization_lookahead_check(base_config)
        run_merge_asof_direction_audit(base_config)
        repo = repository or self.container.repository(base_config.data_source)
        optimizer = TimeframeOptimizer(repo, self.container.strategy_factory)

        results = []
        open_positions_all = []  # collected across presets (live mode)

        if per_scan_side_effects:
            init_session()
            session_mode = str(getattr(base_config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
            base_dir = build_output_dir(
                base="exports",
                session_output_mode=session_mode,
                live_mode=live_mode,
            )
            if per_day_date is not None:
                date_str = per_day_date.strftime('%Y%m%d')
                base_dir = os.path.join(base_dir, date_str)
            if os.path.isdir(base_dir):
                # Same-second/replay restart: never reuse a previous run dir.
                base_dir = f"{base_dir}_{os.urandom(3).hex()}"
            os.makedirs(base_dir, exist_ok=True)

            if bool(getattr(base_config, "auto_archive_old_sessions", True)):
                archive_old_sessions(
                    base="exports",
                    session_output_mode=session_mode,
                    clear_non_session_dirs=False,
                )

            print_session_info(base_dir)

            if getattr(base_config, "stability_state_isolation_test", True):
                self._run_stability_isolation_test(base_config)
        else:
            base_dir = base_dir_override or os.path.join(
                "exports", f"live_feed_{self._date_str()}"
            )
            os.makedirs(base_dir, exist_ok=True)

        state_dir = state_dir_override or base_dir

        # Optimization: if a stable winner exists with 2+ #1 finishes,
        # only run that preset + top 2 runners-up to save computation.
        # Reads/writes the PERSISTENT state dir so the history survives
        # across scans (the per-scan base dir is recreated every sweep and
        # would never accumulate a winner history).
        # Disable via config stable_winner_skip_enabled=False or env
        # LIVE_SKIP_PRESETS_ENABLED=false (then every preset runs each scan).
        skip_enabled = bool(getattr(base_config, "stable_winner_skip_enabled", True))
        env_skip = os.getenv("LIVE_SKIP_PRESETS_ENABLED", None)
        if env_skip is not None and str(env_skip).strip() != "":
            skip_enabled = str(env_skip).strip().lower() in ("1", "true", "yes", "on")
        # Minimum #1 finishes before the skip optimization may freeze the day
        # on a stable winner. Raised from 2 to 5 so early zero-stat noise
        # can't lock the session onto a default winner. Env override:
        # LIVE_SKIP_MIN_FIRSTS.
        min_firsts = STABLE_WINNER_MIN_FIRSTS
        env_min = os.getenv("LIVE_SKIP_MIN_FIRSTS", None)
        if env_min is not None and str(env_min).strip() != "":
            try:
                min_firsts = max(1, int(str(env_min).strip()))
            except ValueError:
                pass
        skip_presets = set()
        stable_winner = self._get_stable_winner(state_dir)
        stable_key = ""
        if stable_winner and stable_winner.get("times_first", 0) >= min_firsts:
            stable_key = str(stable_winner.get("preset", ""))
            if stable_key not in RR_PRESETS or stable_key == "6":
                print(f"  [OPT] Ignoring saved stable winner preset {stable_key}: "
                      f"preset is no longer configured.")
                stable_key = ""
        essential = set(RR_PRESETS.keys())
        if skip_enabled and stable_key:
            # Get top 2 from last comparison
            runners_up = self._get_runners_up(state_dir, exclude=stable_key, count=2)
            allowed = {stable_key} | runners_up
            skip_presets = {k for k in RR_PRESETS if k not in allowed and k != "6"}
            if skip_presets:
                # Winner-flip close resolution: presets that currently have
                # open positions in the execution ledger must keep being
                # re-run so their trades CSVs stay fresh and carried
                # positions can be closed by their own rules on a flip.
                ledger_open = self._ledger_open_presets(state_dir)
                keep = {k for k in skip_presets if str(k) in ledger_open}
                if keep:
                    skip_presets -= keep
                    print(f"  [OPT] Keeping {len(keep)} preset(s) with open "
                          f"execution-ledger positions for close resolution: "
                          f"{sorted(keep)}")
                print(f"  [OPT] Stable winner preset {stable_key} ({stable_winner.get('times_first',0)}x) "
                      f"- skipping {len(skip_presets)} presets, running {len(RR_PRESETS)-1-len(skip_presets)}")
            essential = allowed | {k for k in RR_PRESETS if k not in skip_presets}

        # ---- Periodic full refresh (fix: frozen skipped presets) ----
        # Presets excluded by the stable-winner skip never re-run otherwise,
        # so their stats freeze for the rest of the day. Every
        # LIVE_SKIP_REFRESH_EVERY scans (default 20) run the full set again.
        refresh_every = self._safe_env_int("LIVE_SKIP_REFRESH_EVERY", "20")
        if refresh_every > 0 and skip_presets:
            import glob as _glob
            scan_count = len(_glob.glob(os.path.join(state_dir, "preset_comparison_*.csv")))
            if scan_count > 0 and scan_count % refresh_every == 0:
                _log.debug(
                    "[flow] sweep: full refresh (scan %d mod %d) - clearing skip set",
                    scan_count, refresh_every,
                )
                print(f"  [OPT] Scan #{scan_count}: running ALL presets to "
                      f"refresh stale stats")
                skip_presets = set()

        # Run the stable winner FIRST so its execution state can be written
        # as soon as its row completes (~3-5s after bar close) instead of
        # after the whole sweep (~30s). The post-sweep write at the end of
        # the live iteration overwrites this file with the final ranked
        # winner if it changed.
        preset_items = list(RR_PRESETS.items())
        if stable_key:
            preset_items.sort(key=lambda kv: 0 if kv[0] == stable_key else 1)

        _clone_of = self._preset_cfg_and_alias(base_config, preset_items, skip_presets, live_mode)
        _log.debug(
            "[flow] sweep: %d preset(s) to run | stable_winner=%s skipped=%s aliases=%s",
            len([k for k, _ in preset_items
                 if k != "6" and k not in skip_presets and k not in _clone_of]),
            stable_key or "-",
            sorted(skip_presets) or "-",
            _clone_of or "-",
        )

        # ---- Shared per-scan snapshot + export policy + feature cache ----
        from trading_engine.execution.feature_cache import FeatureCache

        snapshot_manager = SnapshotManager()
        if snapshot is None:
            if perf is not None and perf.enabled:
                with perf.stage("snapshot_freeze"):
                    snapshot = snapshot_manager.freeze(
                        repo, base_config, live_mode=live_mode, perf=perf
                    )
            else:
                snapshot = snapshot_manager.freeze(
                    repo, base_config, live_mode=live_mode, perf=perf
                )
        if export_policy is None:
            export_policy = ExportPolicy.resolve(
                base_config, live_mode=live_mode,
                essential_presets=essential, skip_essential_filter=False,
            )
        scan_feature_cache = FeatureCache(
            max_entries=256,
            # Plan §9: the v2 flag releases the instrumented shared cache on
            # top of the legacy sweep_shared_cache_enabled knob (OR logic so
            # either flag enables it).
            enabled=bool(
                getattr(base_config, "sweep_shared_cache_enabled", True)
                or getattr(base_config, "shared_indicator_cache_v2", False)
            ),
        )

        parallel_ok, workers, parallel_reason = self._parallel_plan(base_config)
        if parallel_ok and perf is not None:
            perf.set_metric("implementation", "persistent_spawn_pool")
            perf.set_metric("effective_workers", workers)
        else:
            if perf is not None:
                perf.set_metric("implementation", "serial")
                perf.set_metric("effective_workers", 1)
                if parallel_reason and base_config_parallel_wanted(base_config):
                    perf.set_metric("parallel_fallback_reason", parallel_reason)

        # Typed pre-submission validation: derive every preset's effective
        # config (trailing normalization/validation included) and create its
        # export directory BEFORE any worker is submitted. Invalid presets are
        # marked CONFIG_INVALID and never enter the worker pool.
        from trading_engine.execution.preset_runner import build_preset_config

        validated_items = []
        for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in preset_items:
            if key == "6" or key in skip_presets or key in _clone_of:
                continue
            export_dir = self._preset_export_dir(base_dir, key, label, live_mode)
            try:
                os.makedirs(export_dir, exist_ok=True)
            except OSError as exc:
                self._record_preset_failure(
                    key, label, desc, TaskStatus.EXPORT_FAILED,
                    f"cannot create export dir: {exc}", export_dir, results,
                    error_code="EXPORT_DIR_CREATE_FAILED",
                )
                continue
            try:
                _cfg = build_preset_config(
                    base_config, key, label, desc, p_sl, p_tp, p_rr,
                    p_use_atr, p_high_wr, live_mode,
                )
            except Exception as exc:  # noqa: BLE001 - invalid preset boundary
                print(f"  SKIP Preset [{key}] {label} -- config invalid: {exc}")
                self._record_preset_failure(
                    key, label, desc, TaskStatus.CONFIG_INVALID, str(exc),
                    export_dir, results, error_code="CONFIG_INVALID",
                )
                continue
            _preset_validation = validate_config(_cfg)
            if _preset_validation.has_errors:
                details = "; ".join(
                    f"[{e.param}] {e.message}"
                    for e in _preset_validation.errors[:10]
                )
                print(f"  SKIP Preset [{key}] {label} -- config validation errors "
                      f"({len(_preset_validation.errors)}): {details}")
                self._record_preset_failure(
                    key, label, desc, TaskStatus.CONFIG_INVALID,
                    f"config validation errors ({len(_preset_validation.errors)}): "
                    f"{details}",
                    export_dir, results, error_code="CONFIG_INVALID",
                )
                continue
            validated_items.append(
                (key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr))
            )

        _sweep_meta = {
            "expected_presets": [str(k) for k, _ in preset_items
                                 if k != "6" and k not in _clone_of],
            "skipped_presets": sorted(str(k) for k in skip_presets),
            "run_presets": [str(k) for k, _ in validated_items],
            "aliases": {str(k): str(v) for k, v in (_clone_of or {}).items()},
        }

        if parallel_ok:
            self._run_all_presets_parallel(
                base_config, live_mode, per_day_date, per_scan_side_effects,
                base_dir, state_dir, optimizer, snapshot, snapshot_manager,
                validated_items, skip_presets, _clone_of, stable_key, results,
                open_positions_all, export_policy, workers, perf,
            )
        else:
            for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in validated_items:
                self._run_preset_row(key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr,
                                     optimizer, base_config, live_mode, per_day_date,
                                     skip_presets, _clone_of, stable_key, state_dir, base_dir,
                                     per_scan_side_effects, results, open_positions_all,
                                     snapshot=snapshot, perf=perf,
                                     export_policy=export_policy,
                                     feature_cache=scan_feature_cache)
        if not results:
            print("No preset produced results.")

        if perf is not None:
            scan_feature_cache.report_to(perf)
            perf.set_metric("cold_start", False)
        # Finalize even with zero usable results so the sweep manifest,
        # comparison reporting and exits-only execution state are published.
        return self._finalize_preset_sweep(
            results, open_positions_all, base_config, live_mode, per_day_date,
            per_scan_side_effects, base_dir, state_dir, meta=_sweep_meta)

    def _run_all_presets_parallel(
        self, base_config, live_mode, per_day_date, per_scan_side_effects,
        base_dir, state_dir, optimizer, snapshot, snapshot_manager,
        preset_items, skip_presets, clone_of, stable_key, results,
        open_positions_all, export_policy, workers, perf,
    ):
        """Submit stable-winner first; collect as completed; parent-only
        post-processing; deterministic preset-order results."""

        runnable = [
            (key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr)
            for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr)
            in preset_items
            if key != "6" and key not in skip_presets and key not in clone_of
        ]
        if not runnable:
            return

        pool, cold = self._ensure_preset_worker_pool(
            base_config, workers, export_policy.mode, perf=perf
        )
        if pool is None:
            # Pool failure -> serial fallback with a warning (no lost presets).
            print("  [OPT] Parallel pool unavailable - running presets serially")
            if perf is not None:
                perf.set_metric("implementation", "serial")
                perf.set_metric("effective_workers", 1)
            for key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr in runnable:
                self._run_preset_row(
                    key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr,
                    optimizer, base_config, live_mode, per_day_date,
                    skip_presets, clone_of, stable_key, state_dir, base_dir,
                    per_scan_side_effects, results, open_positions_all,
                    snapshot=snapshot, perf=perf, export_policy=export_policy,
                )
            return
        if perf is not None:
            perf.set_metric("cold_start", cold)

        # Publish the frozen snapshot once per scan; workers load it once per
        # revision and cache it locally (PARALLEL_SNAPSHOT_CACHE_ENABLED).
        snapshot_path = snapshot_manager.publish_snapshot_file(snapshot, perf=perf)

        futures = {}
        try:
            from trading_engine.execution.preset_runner import parse_preset_number

            for key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr in runnable:
                export_dir = self._preset_export_dir(base_dir, key, label, live_mode)
                try:
                    os.makedirs(export_dir, exist_ok=True)
                    p_sl_v = parse_preset_number(p_sl, "p_sl")
                    p_tp_v = parse_preset_number(p_tp, "p_tp")
                    p_rr_v = parse_preset_number(p_rr, "p_rr")
                except Exception as exc:  # noqa: BLE001 - invalid preset boundary
                    self._record_preset_failure(
                        key, label, desc, TaskStatus.CONFIG_INVALID, str(exc),
                        export_dir, results, error_code="CONFIG_INVALID",
                    )
                    continue
                wants = export_policy.wants_per_tf_csv(key)
                task = PresetTask(
                    preset_key=key,
                    label=label,
                    desc=desc,
                    p_sl=p_sl_v,
                    p_tp=p_tp_v,
                    p_rr=p_rr_v,
                    p_use_atr=bool(p_use_atr),
                    p_high_wr=bool(p_high_wr),
                    base_config=base_config,
                    snapshot_path=snapshot_path,
                    snapshot_revision=snapshot.rev_id,
                    export_dir=export_dir,
                    live_mode=bool(live_mode),
                    export_signals=wants,
                    export_trades=wants,
                    shared_cache_enabled=bool(
                        getattr(base_config, "sweep_shared_cache_enabled", True)
                    ),
                    perf_enabled=bool(
                        getattr(base_config, "sweep_perf_enabled", True)
                    ),
                )
                futures[pool.submit(task)] = task

            if perf is not None and perf.enabled:
                collect_timer = perf.stage("result_collection")
            else:
                collect_timer = _null_timer()
            with collect_timer:
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        payload = future.result()
                        compute_result = PresetComputeResult.from_dict(payload)
                    except Exception as exc:  # noqa: BLE001 - worker crash
                        compute_result = PresetComputeResult(
                            preset_key=task.preset_key,
                            label=task.label,
                            error=str(exc),
                            status=TaskStatus.COMPUTE_FAILED.value,
                            error_code="WORKER_CRASH",
                            traceback_id=os.urandom(4).hex(),
                        )
                    self._run_preset_row(
                        task.preset_key, task.label, task.desc,
                        task.p_sl, task.p_tp, task.p_rr,
                        task.p_use_atr, task.p_high_wr,
                        optimizer, base_config, live_mode, per_day_date,
                        skip_presets, clone_of, stable_key, state_dir, base_dir,
                        per_scan_side_effects, results, open_positions_all,
                        snapshot=snapshot, perf=perf,
                        export_policy=export_policy,
                        compute_result=compute_result,
                    )
        except BrokenProcessPool:
            _log.warning("[flow] sweep: worker pool broken - completing serially")
            print("  [OPT] Worker pool crashed - completing remaining presets serially")
            self._preset_pool_broken = True
            remaining = [
                (task.preset_key, task.label, task.desc, task.p_sl, task.p_tp,
                 task.p_rr, task.p_use_atr, task.p_high_wr)
                for future, task in futures.items()
                if future.cancelled() or not future.done()
            ]
            for key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr in remaining:
                self._run_preset_row(
                    key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr,
                    optimizer, base_config, live_mode, per_day_date,
                    skip_presets, clone_of, stable_key, state_dir, base_dir,
                    per_scan_side_effects, results, open_positions_all,
                    snapshot=snapshot, perf=perf, export_policy=export_policy,
                )


def base_config_parallel_wanted(config) -> bool:
    return bool(getattr(config, "parallel_preset_enabled", False)) and int(
        getattr(config, "live_backtest_workers", 1) or 1
    ) > 1


def _null_timer():
    class _Noop:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    return _Noop()
