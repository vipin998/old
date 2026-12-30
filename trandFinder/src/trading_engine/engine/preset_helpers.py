"""PresetHelpersMixin - extracted from live_engine.py._run_all_presets."""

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
from trading_engine.execution.analyzer import safe_div
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.models import TaskStatus, TimeFrame
from trading_engine.models.task_status import (
    FAILED_STATUSES,
    SWEEP_STATUS_NO_VALID_TIMEFRAME,
    SWEEP_STATUS_OK,
    is_failed_status,
    normalize_task_status,
    summarize_summary_statuses,
)
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides
from trading_engine.stability.engine import PF_CAP, rank_comparison_df
from trading_engine.storage.session import archive_old_sessions, build_output_dir, init_session, print_session_info, write_csv_with_metadata
from trading_engine.utils.clock import RealClock
from trading_engine.utils.guards import setup_pandas_strict_mode
from trading_engine.utils.lint import run_merge_asof_direction_audit, run_negative_shift_ban, run_normalization_lookahead_check
from trading_engine.utils.validation import print_validation_summary, validate_config

_log = logging.getLogger(__name__)


class PresetHelpersMixin:
    @staticmethod
    def _failure_status_value(status) -> str:
        """Canonical TaskStatus string for a failure record."""
        raw = getattr(status, "value", status)
        text = str(raw or "").strip().upper()
        if text in FAILED_STATUSES:
            return text
        mapped = normalize_task_status(text, default="")
        if mapped in FAILED_STATUSES:
            return mapped
        return TaskStatus.COMPUTE_FAILED.value

    def _record_preset_failure(self, key, label, desc, status, error,
                               export_dir, results, *, error_code="",
                               traceback_id="", failed_timeframes=None,
                               outcome=SWEEP_STATUS_NO_VALID_TIMEFRAME):
        """Append a typed failed-preset row (never rankable) to results."""
        status_value = self._failure_status_value(status)
        failed_tfs = list(failed_timeframes or [])
        row = {
            "preset": str(key),
            "label": label,
            "best_tf": "",
            "win_rate_pct": 0.0,
            "total_trades": 0,
            "total_pnl": 0.0,
            "total_closed_pnl": 0.0,
            "profit_factor": 0.0,
            "export_dir": export_dir or "",
            "_stability_metrics": {},
            "_history_metrics": {},
            "_has_open_positions": False,
            "open_positions": 0,
            "open_unrealized_pnl": 0.0,
            "task_status": status_value,
            "task_outcome": str(outcome or status_value),
            "error_code": str(error_code or status_value),
            "error": str(error or ""),
            "traceback_id": str(traceback_id or ""),
            "failed": True,
            "partial": False,
            "failed_timeframes": "|".join(str(t) for t in failed_tfs),
            "missing_timeframes": "|".join(str(t) for t in failed_tfs),
        }
        results.append(row)
        _log.warning(
            "[flow] sweep: preset %s FAILED [%s] outcome=%s error=%s",
            key, status_value, row["task_outcome"], row["error"],
        )
        return row

    @staticmethod
    def _summary_failure_details(summary_df):
        """Extract failed timeframe names / representative status from a
        summary frame."""
        outcome = summarize_summary_statuses(summary_df)
        rows = []
        if summary_df is not None and not getattr(summary_df, "empty", True):
            try:
                rows = summary_df.to_dict("records")
            except Exception:
                rows = list(summary_df)
        failed_statuses = []
        for r in rows:
            if not hasattr(r, "get"):
                continue
            st = normalize_task_status(r.get("status"), default="")
            if st in FAILED_STATUSES:
                failed_statuses.append(st)
        if failed_statuses:
            rep = next(
                (s for s in failed_statuses
                 if s != TaskStatus.INSUFFICIENT_DATA.value),
                failed_statuses[0],
            )
        else:
            rep = TaskStatus.COMPUTE_FAILED.value
        error_code = ""
        for r in rows:
            if hasattr(r, "get") and r.get("error_code"):
                error_code = str(r.get("error_code"))
                break
        return outcome, rep, error_code

    def _preset_cfg_and_alias(self, base_config, preset_items, skip_presets, live_mode):
        # ---- Live clone detection (fix: duplicate presets after the stop floor) ----
        # The live stop floor widens sub-floor stops and scales targets
        # proportionally, which can make different presets identical (e.g.
        # presets 3, 10 and 14 all become preset 1). Run each effective
        # config once and exclude the clones from the comparison entirely -
        # this also stops meaningless clone->clone promotions in the ledger.
        _clone_of = {}
        if live_mode:
            from dataclasses import replace as _dreplace
            from trading_engine.execution.preset_runner import parse_preset_number

            _seen_cfg = {}
            for _k, (_label, _desc, _sl, _tp, _rr, _uatr, _hwr) in preset_items:
                if _k == "6" or _k in skip_presets:
                    continue
                try:
                    _probe = replace(base_config,
                        use_atr_sl_tp=bool(_uatr),
                        atr_sl_mult=parse_preset_number(_sl, "p_sl"),
                        atr_tp_mult=parse_preset_number(_tp, "p_tp"),
                        risk_reward_ratio=parse_preset_number(_rr, "p_rr"),
                        high_winrate_mode=bool(_hwr))
                    _probe = apply_preset_feature_overrides(_probe, _k, live=True)
                    try:
                        # risk_reward_ratio is inert in the ATR SL/TP path; keep
                        # it out of the identity so rr-only differences (1.5 vs
                        # 2.0) cannot hide a real duplicate.
                        _probe = _dreplace(_probe, risk_reward_ratio=2.0)
                    except Exception:
                        pass
                    _match = next((_c for _c, _seen in _seen_cfg.items() if _seen == _probe), None)
                    if _match is not None:
                        _clone_of[_k] = _match
                        print(f"  [ALIAS] Preset [{_k}] {_label} == preset [{_match}] "
                              f"{RR_PRESETS[_match][0]} after the live stop floor - "
                              f"running once, clone excluded")
                    else:
                        _seen_cfg[_k] = _probe
                except Exception as _exc:
                    # A probe-build failure must never kill the sweep: treat the
                    # preset as non-clone and let the normal loop handle errors.
                    _log.debug(
                        "[flow] sweep: clone probe failed for preset %s (%s)", _k, _exc)
                    _seen_cfg[_k] = None  # sentinel: never matches anything
        return _clone_of

    def _run_preset_row(self, key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr,
                        optimizer, base_config, live_mode, per_day_date,
                        skip_presets, clone_of, stable_key, state_dir, base_dir,
                        per_scan_side_effects, results, open_positions_all,
                        *, snapshot=None, perf=None, export_policy=None,
                        compute_result=None, feature_cache=None):
        if key == "6":
            return None  # skip Custom
        if key in skip_presets:
            _log.debug("[flow] sweep: preset %s skipped (stable-winner optimization)", key)
            return None  # skip non-essential presets for performance
        if key in clone_of:
            _log.debug(
                "[flow] sweep: preset %s skipped (live clone of %s)", key, clone_of[key])
            return None  # identical effective config - canonical already runs

        from trading_engine.execution.preset_runner import (
            build_preset_config,
            run_preset_compute,
        )

        safe_label = label.replace(' ', '_').replace('(', '').replace(')', '')
        for _ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
            safe_label = safe_label.replace(_ch, '-')
        tag = f"preset{key}_{safe_label}"
        export_dir = os.path.join(base_dir, tag if not live_mode else f"live_{self._date_str()}_{tag}")

        try:
            cfg = build_preset_config(
                base_config, key, label, desc, p_sl, p_tp, p_rr, p_use_atr,
                p_high_wr, live_mode,
            )
        except Exception as exc:  # noqa: BLE001 - invalid preset boundary
            print(f"  SKIP Preset [{key}] {label} -- config invalid: {exc}")
            self._record_preset_failure(
                key, label, desc, TaskStatus.CONFIG_INVALID, str(exc),
                export_dir, results, error_code="CONFIG_INVALID",
            )
            return None

        preset_result = validate_config(cfg)
        if preset_result.has_errors:
            details = "; ".join(
                f"[{e.param}] {e.message}" for e in preset_result.errors[:10]
            )
            _log.warning(
                "[flow] sweep: preset %s CONFIG_INVALID - config errors=%d: %s",
                key, len(preset_result.errors), details,
            )
            print(f"  SKIP Preset [{key}] {label} -- config validation errors:")
            for e in preset_result.errors:
                print(f"    X [{e.param}] {e.message}")
            self._record_preset_failure(
                key, label, desc, TaskStatus.CONFIG_INVALID,
                f"config validation errors ({len(preset_result.errors)}): {details}",
                export_dir, results, error_code="CONFIG_INVALID",
            )
            return None

        # Create the run/preset directory before any compute/parallel work.
        try:
            os.makedirs(export_dir, exist_ok=True)
        except OSError as exc:
            self._record_preset_failure(
                key, label, desc, TaskStatus.EXPORT_FAILED,
                f"cannot create export dir: {exc}", export_dir, results,
                error_code="EXPORT_DIR_CREATE_FAILED",
            )
            return None

        print()
        print("=" * 80)
        print(f"PRESET [{key}] {label}  ({desc})")
        print("=" * 80)

        _log.debug(
            "[flow] sweep: preset %s [%s] optimize start -> %s", key, label, export_dir
        )

        export_signals = export_trades = True
        if export_policy is not None:
            wants = export_policy.wants_per_tf_csv(key)
            export_signals = export_trades = wants

        if compute_result is None:
            # Serial path: compute in-process on the shared snapshot.
            if perf is not None and perf.enabled:
                timer = perf.stage(f"preset:{key}:optimize")
            else:
                timer = _null_timer()
            with timer:
                try:
                    summary_df, top10, trades_by_tf = run_preset_compute(
                        cfg, optimizer, export_dir,
                        export_signals=export_signals,
                        export_trades=export_trades,
                        snapshot=snapshot,
                        feature_cache=feature_cache,
                        perf=perf,
                        export_mode=(export_policy.mode if export_policy is not None else None),
                    )
                except Exception as e:
                    from trading_engine.execution.optimizer_tf import (
                        _classify_tf_exception,
                        _new_traceback_id,
                    )

                    status, code = _classify_tf_exception(e)
                    tb_id = _new_traceback_id()
                    _log.warning(
                        "[flow] sweep: preset %s optimize FAILED [%s] tb=%s: %s",
                        key, getattr(status, "value", status), tb_id, e,
                    )
                    print(f"  ERROR preset [{key}]: {e}")
                    self._record_preset_failure(
                        key, label, desc, status, str(e), export_dir, results,
                        error_code=code, traceback_id=tb_id,
                        outcome=getattr(status, "value", str(status)),
                    )
                    return None
        else:
            # Parallel path: consume the worker's compute result.
            if compute_result.error:
                from trading_engine.execution.optimizer_tf import (
                    _new_traceback_id,
                )

                raw_status = str(
                    getattr(compute_result, "status", "") or ""
                ).strip().upper()
                if raw_status in FAILED_STATUSES:
                    status_value = raw_status
                else:
                    status_value = TaskStatus.COMPUTE_FAILED.value
                _log.warning(
                    "[flow] sweep: preset %s optimize FAILED [%s]: %s",
                    key, status_value, compute_result.error,
                )
                print(f"  ERROR preset [{key}]: {compute_result.error}")
                self._record_preset_failure(
                    key, label, desc, status_value, compute_result.error,
                    export_dir, results,
                    error_code=(getattr(compute_result, "error_code", "")
                                or status_value),
                    traceback_id=(getattr(compute_result, "traceback_id", "")
                                  or _new_traceback_id()),
                    outcome=status_value,
                )
                return None
            summary_df = compute_result.summary_df
            top10 = compute_result.top10
            trades_by_tf = compute_result.trades_by_tf or {}
            if perf is not None:
                perf.merge_worker(compute_result.timings or {})

        return self._postprocess_preset_row(
            key, label, cfg, export_dir, summary_df, top10, trades_by_tf,
            optimizer, base_config, live_mode, per_day_date, stable_key,
            state_dir, base_dir, per_scan_side_effects, results,
            open_positions_all, perf=perf, desc=desc,
        )

    def _postprocess_preset_row(self, key, label, cfg, export_dir,
                                summary_df, top10, trades_by_tf, optimizer,
                                base_config, live_mode, per_day_date,
                                stable_key, state_dir, base_dir,
                                per_scan_side_effects, results,
                                open_positions_all, *, perf=None, desc=""):
        if perf is not None and perf.enabled:
            timer = perf.stage(f"preset:{key}:postprocess")
        else:
            timer = _null_timer()
        with timer:
            # Historical-window edge snapshot: BEFORE the today-filter mutates
            # trades_by_tf, compute stability metrics over the full simulated
            # window (warmup days + today). On a trending day today's trades stay
            # open (no closes), so the today-only metrics read insufficient_data;
            # the history window still carries real closed trades that prove
            # whether this preset has an edge. Used by _preset_health_status for
            # the "historical edge + open profit" ACTIVE promotion.
            history_metrics = {}
            if live_mode:
                history_closed = self._closed_trades_df(trades_by_tf, timeframe=None)
                history_metrics = self._compute_stability_metrics(history_closed)
                _log.debug(
                    "[flow] sweep: preset %s history window | closed=%d pf20=%.2f "
                    "exp20=%.2f streak=%d insufficient=%s",
                    key,
                    history_metrics.get("closed_trades", 0),
                    history_metrics.get("pf_20", 0.0),
                    history_metrics.get("expectancy_20", 0.0),
                    history_metrics.get("loss_streak", 0),
                    history_metrics.get("_insufficient_data", True),
                )

            if live_mode or per_day_date is not None:
                self._filter_to_today(export_dir, trades_by_tf, target_date=per_day_date, config=cfg)
                summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, cfg)
                top10 = self._rebuild_top10(trades_by_tf)

            preset_open = None
            if live_mode:
                # Collect any positions where entry has fired today but exit is
                # still pending - these are the "live coming" trades.
                preset_open = self._collect_open_positions(trades_by_tf,
                                                           preset_key=key,
                                                           preset_label=label,
                                                           export_dir=export_dir)
                if not preset_open.empty:
                    open_positions_all.append(preset_open)
            self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, cfg)

            best = optimizer.best(summary_df, cfg)
            if not best:
                # All timeframes failed/insufficient (or exported incompletely):
                # record a typed failure row instead of silently omitting the
                # preset or treating it as a valid zero-trade result.
                outcome, rep_status, error_code = self._summary_failure_details(
                    summary_df
                )
                failed_tfs = list(outcome.get("failed_timeframes") or [])
                reason = (
                    f"no valid timeframe (outcome={outcome.get('status')}; "
                    f"failed={','.join(failed_tfs) or 'none'})"
                )
                self._record_preset_failure(
                    key, label, desc, rep_status, reason, export_dir, results,
                    error_code=error_code or "NO_VALID_TIMEFRAME",
                    failed_timeframes=failed_tfs,
                    outcome=outcome.get("status", SWEEP_STATUS_NO_VALID_TIMEFRAME),
                )
                return None
            if best:
                outcome = summarize_summary_statuses(summary_df)
                partial_preset = outcome.get("status") != SWEEP_STATUS_OK
                failed_tfs = [
                    str(t) for t in (outcome.get("failed_timeframes") or [])
                ]
                tf_statuses = []
                if summary_df is not None and not getattr(summary_df, "empty", True):
                    try:
                        for _r in summary_df.to_dict("records"):
                            tf_statuses.append({
                                "timeframe": str(_r.get("timeframe", "") or ""),
                                "status": str(_r.get("status", "") or ""),
                                "error_code": str(_r.get("error_code", "") or ""),
                            })
                    except Exception:
                        tf_statuses = []
                best_tf = best.get("timeframe")
                closed_df = self._closed_trades_df(trades_by_tf, timeframe=best_tf)
                if closed_df.empty:
                    closed_df = self._closed_trades_df(trades_by_tf, timeframe=None)

                stability_metrics = self._compute_stability_metrics(closed_df)
                total_closed_pnl = self._safe_float(stability_metrics.get("total_closed_pnl", 0), 0.0)
                _log.debug(
                    "[flow] sweep: preset %s optimized | best_tf=%s closed_trades=%s "
                    "closed_pnl=%.2f open=%s",
                    key,
                    best_tf,
                    stability_metrics.get("closed_trades", 0),
                    total_closed_pnl,
                    len(preset_open) if (live_mode and preset_open is not None) else 0,
                )

                # All-timeframe stats for ranking/display. The best-tf summary
                # row can show 0 trades while the preset trades actively on
                # other timeframes (e.g. best_tf=10min with all activity on
                # 1min). Ranking on best-tf-only zeros degenerates the table
                # into all-zero tie-breaks and makes the comparison look dead
                # even when presets are trading. All-tf values keep the
                # snapshot ranking and the comparison table meaningful.
                all_tf_closed = self._closed_trades_df(trades_by_tf, timeframe=None)
                if not all_tf_closed.empty:
                    pnl_all = pd.to_numeric(all_tf_closed["pnl"], errors="coerce").fillna(0.0)
                    wins = float((pnl_all > 0).sum())
                    gross_win = float(pnl_all[pnl_all > 0].sum())
                    gross_loss = float(abs(pnl_all[pnl_all < 0].sum()))
                    all_tf_pnl = round(float(pnl_all.sum()), 4)
                    all_tf_trades_closed = int(len(pnl_all))
                    all_tf_wr = round(wins / max(all_tf_trades_closed, 1) * 100.0, 2)
                    all_tf_pf = min(gross_win / gross_loss, PF_CAP) if gross_loss > 0 else 0.0
                else:
                    all_tf_pnl = 0.0
                    all_tf_trades_closed = 0
                    all_tf_wr = 0.0
                    all_tf_pf = 0.0

                # Count open positions for this preset
                open_positions_count = 0
                open_unrealized_pnl = 0.0
                if live_mode and preset_open is not None and not preset_open.empty:
                    open_positions_count = len(preset_open)
                    # Mark open positions to market so total_pnl reflects the
                    # live trend instead of reading 0 while profitable positions
                    # are still open. total_closed_pnl stays realized-only.
                    open_unrealized_pnl = float(
                        pd.to_numeric(preset_open["unrealized_pnl"], errors="coerce")
                        .fillna(0.0)
                        .sum()
                    )

                row = {
                    "preset": key,
                    "label": label,
                    "best_tf": best_tf,
                    "win_rate_pct": all_tf_wr,
                    "total_trades": all_tf_trades_closed + open_positions_count,
                    "total_pnl": round(all_tf_pnl + open_unrealized_pnl, 4),
                    "total_closed_pnl": total_closed_pnl,
                    "profit_factor": all_tf_pf,
                    "export_dir": export_dir,
                    "_stability_metrics": stability_metrics,
                    "_history_metrics": history_metrics,
                    "_has_open_positions": open_positions_count > 0,
                    "open_positions": open_positions_count,
                    "open_unrealized_pnl": round(open_unrealized_pnl, 2),
                    "task_status": TaskStatus.OK.value,
                    "task_outcome": outcome.get("status", SWEEP_STATUS_OK),
                    "partial": bool(partial_preset),
                    "failed": False,
                    "failed_timeframes": "|".join(failed_tfs),
                    "missing_timeframes": "|".join(failed_tfs),
                    "timeframe_statuses": json.dumps(tf_statuses),
                    "error_code": "",
                    "error": "",
                    "traceback_id": "",
                }
                results.append(row)

                # Fast path for the live option bridge: publish the stable
                # winner's execution state as soon as its row completes, so
                # exits are visible seconds after bar close instead of after
                # the whole sweep (~30s with all presets enabled). The
                # post-sweep write at the end of the live iteration
                # overwrites this file with the final ranked winner.
                # Incumbent guard: when the ledger's current winner differs
                # from the stable preset, an early write would flip the file
                # back and forth every scan (yesterday's logs show the
                # early/final writes alternating presets every ~35s). Skip
                # the early write then - the post-sweep write decides.
                if (live_mode and not per_scan_side_effects
                        and stable_key and key == stable_key):
                    day = per_day_date or self._today()
                    _prev_state = self._load_previous_state(
                        os.path.join(state_dir, f"execution_state_{day.isoformat()}.json"))
                    _incumbent = ""
                    if _prev_state and isinstance(_prev_state.get("signal_info"), dict):
                        _incumbent = str(_prev_state.get("signal_info", {}).get("preset", "") or "")
                    if _incumbent and _incumbent != stable_key:
                        _log.debug(
                            "[flow] exec-state: skip early write for preset %s "
                            "(incumbent %s differs - post-sweep write decides)",
                            stable_key, _incumbent,
                        )
                        return None
                    _publish_started = time.monotonic()
                    try:
                        self._write_backtest_execution_state(
                            base_dir, day, config=cfg,
                            winner=row, state_dir=state_dir,
                            partial=True,
                        )
                        print(f"  [EXEC STATE] Early write after preset "
                              f"[{key}] {label}")
                        if perf is not None and perf.enabled:
                            latency_ms = (time.monotonic() - _publish_started) * 1000.0
                            perf.set_metric(
                                "execution_state_publish_latency_ms", latency_ms
                            )
                    except Exception as exc:
                        print(f"  [EXEC STATE] Early write failed for "
                              f"preset [{key}]: {exc}")
        return None


def _null_timer():
    class _Noop:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

    return _Noop()
