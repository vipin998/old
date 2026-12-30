"""SweepFinalizeMixin - extracted from live_engine.py._run_all_presets."""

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
    SWEEP_STATUS_PARTIAL,
    normalize_task_status,
)
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides
from trading_engine.stability.engine import PF_CAP, rank_comparison_df
from trading_engine.storage.session import (
    archive_old_sessions,
    atomic_copy_file,
    build_output_dir,
    get_session_id,
    init_session,
    print_session_info,
    write_csv_with_metadata,
    write_sweep_manifest,
)
from trading_engine.utils.clock import RealClock
from trading_engine.utils.guards import setup_pandas_strict_mode
from trading_engine.utils.lint import run_merge_asof_direction_audit, run_negative_shift_ban, run_normalization_lookahead_check
from trading_engine.utils.validation import print_validation_summary, validate_config

_log = logging.getLogger(__name__)


def _csv_truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if value != value:  # NaN
            return False
    except Exception:
        pass
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _row_is_failed(row) -> bool:
    """True when a preset result row represents a failed task."""
    if not isinstance(row, dict):
        return True
    if _csv_truthy(row.get("failed")):
        return True
    raw = str(row.get("task_status", "") or "").strip().upper()
    if raw in FAILED_STATUSES or raw in (
        SWEEP_STATUS_NO_VALID_TIMEFRAME, "FAILED", "PARTIAL",
    ):
        return True
    # Legacy frames without task_status: never treat a missing value as
    # failed (the comparison test harness supplies plain winner rows).
    return False


def _parse_failed_timeframes(row) -> list:
    for key in ("missing_timeframes", "failed_timeframes"):
        raw = row.get(key)
        if raw is None:
            continue
        try:
            if raw != raw:  # NaN
                continue
        except Exception:
            pass
        text = str(raw).strip()
        if not text:
            continue
        return [part.strip() for part in text.split("|") if part.strip()]
    raw_ts = row.get("timeframe_statuses")
    if raw_ts is not None:
        try:
            text = str(raw_ts).strip()
            if text and text.lower() != "nan":
                records = json.loads(text)
                bad = []
                for rec in records or []:
                    if not isinstance(rec, dict):
                        continue
                    st = normalize_task_status(rec.get("status"), default="")
                    if st in FAILED_STATUSES:
                        tf = str(rec.get("timeframe", "") or "")
                        if tf:
                            bad.append(tf)
                return bad
        except Exception:
            pass
    return []


class SweepFinalizeMixin:
    # ------------------------------------------------------------------
    # manifest / state helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _sweep_now_str(self_now=None) -> str:
        try:
            now = self_now() if callable(self_now) else datetime.now()
        except Exception:
            now = datetime.now()
        return now.strftime("%Y-%m-%dT%H:%M:%S")

    def _write_sweep_outcome(self, base_dir, state_dir, manifest):
        """Publish the sweep manifest to the run dir (and persistent state dir)."""
        paths = []
        try:
            paths.append(write_sweep_manifest(base_dir, dict(manifest),
                                              owner_task="sweep"))
        except Exception as exc:  # noqa: BLE001
            _log.error("[sweep] manifest write FAILED dir=%s: %s", base_dir, exc)
        if state_dir and os.path.abspath(state_dir) != os.path.abspath(base_dir):
            try:
                # Keep a copy in the persistent state dir (no manifest_path key
                # leaking a different directory into the stored payload).
                copy_manifest = {k: v for k, v in manifest.items()
                                 if k != "manifest_path"}
                write_sweep_manifest(state_dir, copy_manifest,
                                     owner_task="sweep")
            except Exception as exc:  # noqa: BLE001
                _log.error("[sweep] state manifest write FAILED dir=%s: %s",
                           state_dir, exc)
        return paths[0] if paths else ""

    def _call_write_exec_state(self, base_dir, day_date, base_config, *,
                               partial=False, no_valid_timeframe=False,
                               state_dir=None):
        """Invoke _write_backtest_execution_state with backward-compatible
        kwargs (the export-contract harness exposes the legacy 3-arg form)."""
        kwargs = {}
        if self._accepts_exec_state_kwargs("partial"):
            if partial:
                kwargs["partial"] = True
        if no_valid_timeframe and self._accepts_exec_state_kwargs(
                "no_valid_timeframe"):
            kwargs["no_valid_timeframe"] = True
        if state_dir is not None and self._accepts_exec_state_kwargs("state_dir"):
            kwargs["state_dir"] = state_dir
        try:
            return self._write_backtest_execution_state(
                base_dir, day_date, base_config, **kwargs
            )
        except TypeError:
            # Legacy harness with a 3-arg signature.
            return self._write_backtest_execution_state(
                base_dir, day_date, base_config
            )

    def _accepts_exec_state_kwargs(self, name: str) -> bool:
        import inspect

        try:
            sig = inspect.signature(self._write_backtest_execution_state)
        except (TypeError, ValueError):
            return False
        return name in sig.parameters

    def _finalize_preset_sweep(self, results, open_positions_all, base_config,
                               live_mode, per_day_date, per_scan_side_effects,
                               base_dir, state_dir, *, meta=None):
        results = [r for r in (results or []) if isinstance(r, dict)]
        meta = dict(meta or {})

        # 1) Separate failed task rows from rankable results. Failed or
        # insufficient tasks must never enter ranking or promotion.
        failed_rows = [r for r in results if _row_is_failed(r)]
        rankable_results = [r for r in results if not _row_is_failed(r)]
        partial_rows = [r for r in rankable_results
                        if _csv_truthy(r.get("partial"))]

        failed_presets = []
        missing_timeframes = {}
        for r in failed_rows:
            key = str(r.get("preset", "") or "")
            tfs = _parse_failed_timeframes(r)
            if tfs:
                missing_timeframes[key] = tfs
            failed_presets.append({
                "preset": key,
                "label": str(r.get("label", "") or ""),
                "status": str(r.get("task_status", "") or "FAILED"),
                "task_outcome": str(r.get("task_outcome", "") or ""),
                "error_code": str(r.get("error_code", "") or ""),
                "error": str(r.get("error", "") or ""),
                "traceback_id": str(r.get("traceback_id", "") or ""),
                "failed_timeframes": tfs,
            })
        for r in partial_rows:
            key = str(r.get("preset", "") or "")
            tfs = _parse_failed_timeframes(r)
            if tfs:
                missing_timeframes.setdefault(key, tfs)

        sweep_status = SWEEP_STATUS_OK
        if not rankable_results:
            sweep_status = SWEEP_STATUS_NO_VALID_TIMEFRAME
        elif failed_rows or partial_rows:
            sweep_status = SWEEP_STATUS_PARTIAL

        # 2) Snapshot ranking for THIS scan (volatile - flips each minute).
        snapshot_ranked = sorted(
            rankable_results,
            key=lambda r: (
                min(self._safe_float(r.get("profit_factor", 0)), PF_CAP),
                r.get("win_rate_pct", 0),
                r.get("total_pnl", 0),
                r.get("total_trades", 0),
            ),
            reverse=True,
        )

        snapshot_winner = snapshot_ranked[0] if snapshot_ranked else None
        snapshot_winner_key = str(snapshot_winner["preset"]) if snapshot_winner else None
        # Zero-stat tie-break wins must not count toward the stable-winner
        # tally: a preset that "wins" only because every preset has identical
        # all-zero stats would otherwise lock the day's preset selection.
        # Incomplete/partial sweeps also never count toward promotion history.
        winner_closed_trades = (
            int(snapshot_winner.get("_stability_metrics", {}).get("closed_trades", 0) or 0)
            if snapshot_winner and sweep_status == SWEEP_STATUS_OK else 0
        )
        win_counts = self._update_preset_winner_history(
            state_dir, snapshot_winner_key, live_mode,
            winner_closed_trades=winner_closed_trades,
        )

        for r in snapshot_ranked:
            r["times_first"] = int(win_counts.get(str(r["preset"]), 0))

        # 3) Stability ranking (only rankable rows; empty sweep stays empty).
        if snapshot_ranked:
            # The hysteresis integration takes the config only when the flag is
            # on, keeping the legacy call shape for existing harnesses.
            if bool(getattr(base_config, "stability_hysteresis_v2", False)):
                compare_df = self._apply_stability_engine_to_results(
                    snapshot_ranked,
                    base_dir=state_dir,
                    live_mode=live_mode,
                    config=base_config,
                )
            else:
                compare_df = self._apply_stability_engine_to_results(
                    snapshot_ranked,
                    base_dir=state_dir,
                    live_mode=live_mode,
                )
            if compare_df is None:
                compare_df = pd.DataFrame()
            if not compare_df.empty:
                # Defensive: drop any failed task rows that slipped through.
                if "task_status" in compare_df.columns:
                    ts = compare_df["task_status"].astype(str).str.upper()
                    bad = ts.isin(set(FAILED_STATUSES)) | ts.isin(
                        {SWEEP_STATUS_NO_VALID_TIMEFRAME, "FAILED"}
                    )
                    compare_df = compare_df[~bad].reset_index(drop=True)
        else:
            compare_df = pd.DataFrame()

        ranked = compare_df.to_dict("records") if not compare_df.empty else []

        timestamp = self._now().strftime("%Y%m%d_%H%M%S")

        # 4) Decision gate v2 annotations (reporting only; execution
        # authorization is recomputed for the final execution state).
        _gate_v2 = bool(getattr(base_config, "decision_gate_v2", False))
        _tf_v2 = bool(getattr(base_config, "qualified_tf_v2", False))
        if (_gate_v2 or _tf_v2) and hasattr(self, "_apply_decision_gate_v2"):
            if not compare_df.empty:
                self._apply_decision_gate_v2(
                    compare_df, base_config, state_dir,
                    run_id=f"{'live' if live_mode else 'replay'}_{timestamp}",
                )
                ranked = compare_df.to_dict("records")

        # 5) Publish comparison CSVs (only when there is something valid to
        # rank; a no-valid-timeframe scan must not leave a misleading empty
        # comparison file that later readers could mistake for valid data).
        compare_path = os.path.join(base_dir, f"preset_comparison_{timestamp}.csv")
        if not compare_df.empty:
            self._write_comparison_csv_with_boundaries(compare_path, compare_df)
            if state_dir != base_dir:
                # Per-scan dirs: also keep the comparison in the persistent
                # state dir so the stable-winner skip logic can see the scan
                # history across sweeps.
                self._write_comparison_csv_with_boundaries(
                    os.path.join(state_dir, f"preset_comparison_{timestamp}.csv"),
                    compare_df,
                )
        elif sweep_status != SWEEP_STATUS_NO_VALID_TIMEFRAME and not compare_df.empty:
            pass

        winner = ranked[0] if ranked else None
        print()
        print("=" * 80)
        if ranked:
            sort_desc = (
                "PRESET COMPARISON - STABILITY ENGINE "
                "(sorted by status, positive_closed_pnl, smoothed_score, confidence, pf_20, expectancy_20, total_closed_pnl)"
            )
            print(sort_desc)
            print("=" * 80)
            print(compare_df.to_string(index=False))
        else:
            print(f"NO VALID TIMEFRAME -- sweep status {sweep_status}; "
                  f"no preset is rankable/promoted. Failed presets: "
                  f"{', '.join(p['preset'] for p in failed_presets) or 'none'}")
            print("=" * 80)
        print()

        if winner is not None:
            tag = f" [stable: #1 in {winner['times_first']} scans]" if live_mode else ""
            print(f"WINNER{tag}: Preset [{winner['preset']}] {winner['label']} | "
                  f"STATUS={winner.get('status', 'NA')} | "
                  f"SCORE={float(winner.get('smoothed_score', 0)):.2f} | "
                  f"SIZE={float(winner.get('size_multiplier', 0)):.2f}x | "
                  f"TF={winner['best_tf']} | "
                  f"PnL={float(winner.get('total_closed_pnl', 0)):.2f} | "
                  f"WR20={float(winner.get('wr_20', 0)):.2f}% | "
                  f"PF20={float(winner.get('pf_20', 0)):.2f} | "
                  f"EXP20={float(winner.get('expectancy_20', 0)):.2f} | "
                  f"DD={float(winner.get('current_dd', 0)):.2f} | "
                  f"LossStreak={int(winner.get('loss_streak', 0))} | "
                  f"Reason={winner.get('status_reason', '')}")
            if live_mode and snapshot_winner_key and str(winner['preset']) != snapshot_winner_key:
                sw = next((r for r in snapshot_ranked if str(r["preset"]) == snapshot_winner_key), None)
                if sw:
                    print(f"  (this-scan snapshot winner was Preset [{sw['preset']}] {sw['label']} - "
                          f"ignored to keep selection stable)")
            if _gate_v2:
                auth = str(winner.get("authorized", "") or "").strip().lower() in (
                    "true", "1", "yes", "on")
                if not auth:
                    print(f"  [DECISION GATE] Winner NOT authorized for new entries "
                          f"({winner.get('decision_action', 'BLOCK')}: "
                          f"{winner.get('decision_reason_codes', '')}) - "
                          f"execution state is exits-only; ranking/reporting unaffected.")
        if sweep_status != SWEEP_STATUS_OK:
            print(f"  [SWEEP STATUS] {sweep_status} - "
                  f"failed presets: "
                  f"{', '.join(p['preset'] for p in failed_presets) or 'none'}; "
                  f"missing timeframes: "
                  f"{json.dumps(missing_timeframes, sort_keys=True) if missing_timeframes else 'none'}; "
                  f"new entries blocked, exits continue.")
        if not compare_df.empty:
            print(f"Saved: {compare_path}")

        # 6) Copy winner's signals CSV to date-level directory (atomic;
        # never promote a winner from an incomplete/partial sweep).
        winner_export_dir = str(winner.get("export_dir", "")) if winner else ""
        winner_tf = str(winner.get("best_tf", "")) if winner else ""
        winner_copy_path = ""
        winner_copy_error = ""
        if (per_scan_side_effects and winner_export_dir and winner_tf
                and sweep_status == SWEEP_STATUS_OK):
            src_sig = os.path.join(winner_export_dir, f"signals_{winner_tf}.csv")
            if os.path.isfile(src_sig):
                live_date_dir = os.path.join(base_dir, f"live_{self._date_str()}")
                os.makedirs(live_date_dir, exist_ok=True)
                dst_sig = os.path.join(live_date_dir, f"signals_{winner_tf}.csv")
                try:
                    atomic_copy_file(
                        src_sig, dst_sig,
                        owner_task=f"{winner.get('preset', 'winner')}:{winner_tf}:copy",
                    )
                    winner_copy_path = dst_sig
                    print(f"Saved: {dst_sig}")
                except Exception as exc:  # noqa: BLE001
                    winner_copy_error = str(exc)
                    sweep_status = SWEEP_STATUS_PARTIAL
                    _log.error(
                        "[sweep] winner signals copy FAILED src=%s dst=%s: %s",
                        src_sig, dst_sig, exc,
                    )
            else:
                winner_copy_error = f"winner signals missing: {src_sig}"
                sweep_status = SWEEP_STATUS_PARTIAL
                _log.error("[sweep] %s", winner_copy_error)
        elif (per_scan_side_effects and winner and
              sweep_status != SWEEP_STATUS_OK):
            _log.warning(
                "[sweep] winner promotion suppressed: sweep status %s",
                sweep_status,
            )

        # 7) Consolidated "OPEN POSITIONS" table across all presets - the
        # trades whose entry fired today but whose exit is still pending.
        if live_mode:
            if open_positions_all:
                combined_open = pd.concat(open_positions_all, ignore_index=True)
                # Order open positions to match PRESET COMPARISON ranking
                # (times_first, profit_factor, win_rate_pct, total_trades,
                # total_pnl) so the row of the strongest preset surfaces
                # first, then by most-recent entry within the same preset.
                preset_rank = {str(r["preset"]): i for i, r in enumerate(ranked)}
                combined_open["_preset_rank"] = combined_open["preset"].astype(str).map(
                    lambda k: preset_rank.get(k, len(preset_rank))
                )
                combined_open = combined_open.sort_values(
                    ["_preset_rank", "entry_time"], ascending=[True, False]
                ).drop(columns=["_preset_rank"]).reset_index(drop=True)
                open_path = os.path.join(base_dir, "open_positions_all_presets.csv")
                use_metadata = bool(getattr(base_config, "session_metadata_in_csv", True))
                write_csv_with_metadata(open_path, combined_open, add_metadata=use_metadata)
                self._print_open_positions(combined_open,
                                           title="OPEN POSITIONS ACROSS ALL PRESETS "
                                                 "(ordered by PRESET COMPARISON rank: "
                                                 "times_first, negative_pnl, profit_factor, "
                                                 "win_rate_pct, total_pnl)")
                print(f"Saved: {open_path}")

                # Per-preset aggregate of OPEN POSITIONS, mark-to-market against
                # the current price. Mirrors the PRESET COMPARISON metric set so
                # the user can rank open exposure the same way.
                summary_open = self._summarize_open_positions_by_preset(
                    combined_open, win_counts, base_dir,
                    live_mode=per_scan_side_effects,
                )
                if not summary_open.empty:
                    summary_path = os.path.join(base_dir, "open_positions_preset_summary.csv")
                    use_metadata = bool(getattr(base_config, "session_metadata_in_csv", True))
                    write_csv_with_metadata(summary_path, summary_open, add_metadata=use_metadata)
                    print()
                    print("=" * 80)
                    print("OPEN POSITIONS - PRESET SUMMARY (mark-to-market @ current price; "
                          "sorted by times_first, negative_pnl, profit_factor, win_rate_pct, total_pnl; "
                          "SL and Target from preset logic)")
                    print("=" * 80)
                    print(summary_open.to_string(index=False))
                    print(f"Saved: {summary_path}")
            else:
                print()
                print("OPEN POSITIONS: none - all today's trades have exit "
                      "times (none pending).")

        # 8) New table: scan ACTIVE presets for live trade signals
        if live_mode:
            self._print_active_signal_table(ranked, base_dir)

        # 8b) Shadow candidate discovery (doc §13 phase 2): additive only -
        # collects all preset/TF candidates and their dispositions. It never
        # changes winner selection, execution state or orders. Any failure
        # here is swallowed so discovery can never break the sweep.
        shadow_summary: dict = {}
        if bool(getattr(base_config, "candidate_discovery_v2", False)):
            try:
                from trading_engine.engine.shadow_discovery import run_shadow_discovery

                shadow_summary = run_shadow_discovery(
                    base_dir,
                    state_dir,
                    ranked,
                    base_config,
                    run_id=(
                        f"{'live' if live_mode else 'backtest'}_"
                        f"{self._now().strftime('%Y%m%d_%H%M%S')}"
                    ),
                    symbol=str(getattr(base_config, "symbol", "NIFTY") or "NIFTY"),
                    session_key=self._date_str(),
                    now=self._now(),
                    live_mode=bool(live_mode),
                    winner_row=winner,
                ) or {}
            except Exception as exc:  # noqa: BLE001 - shadow never breaks the sweep
                _log.warning("[shadow] discovery failed (ignored): %s", exc)

        # 9) Sweep manifest: publish only after all required outputs were
        # attempted; explicitly identifies failed presets and missing TFs.
        expected_presets = [str(k) for k in (meta.get("expected_presets") or [])]
        skipped_presets = [str(k) for k in (meta.get("skipped_presets") or [])]
        completed_presets = [str(r.get("preset", "") or "")
                             for r in rankable_results]
        failed_keys = [p["preset"] for p in failed_presets]
        present = set(completed_presets) | set(failed_keys) | set(skipped_presets)
        missing_presets = [k for k in expected_presets if k not in present]
        manifest = {
            "manifest_version": 1,
            "kind": "preset_sweep",
            "scan_id": get_session_id(),
            "generated_at": self._sweep_now_str(getattr(self, "_now", None)),
            "status": sweep_status,
            "ok": sweep_status == SWEEP_STATUS_OK,
            "partial": sweep_status != SWEEP_STATUS_OK,
            "entries_allowed": sweep_status == SWEEP_STATUS_OK,
            "live_mode": bool(live_mode),
            "expected_presets": expected_presets,
            "completed_presets": completed_presets,
            "failed_presets": failed_presets,
            "skipped_presets": skipped_presets,
            "aliases": dict(meta.get("aliases") or {}),
            "missing_presets": missing_presets,
            "missing_timeframes": missing_timeframes,
            "comparison_path": compare_path if not compare_df.empty else "",
            "winner": (str(winner.get("preset", "")) if
                       (winner is not None and sweep_status == SWEEP_STATUS_OK)
                       else ""),
            "winner_candidate": (str(winner.get("preset", ""))
                                 if winner is not None else ""),
            "winner_signals_copy": winner_copy_path,
            "winner_copy_error": winner_copy_error,
            "results_count": len(results),
            "rankable_count": len(rankable_results),
            "failed_count": len(failed_rows),
            "shadow_discovery": {
                "enabled": bool(getattr(base_config, "candidate_discovery_v2", False)),
                "candidate_count": int(shadow_summary.get("candidate_count", 0) or 0),
                "unique_market_events": int(
                    shadow_summary.get("unique_market_events", 0) or 0
                ),
                "decision": str(shadow_summary.get("decision", "") or ""),
                "reason_codes": list(shadow_summary.get("reason_codes") or []),
                "candidates_csv": str(shadow_summary.get("candidates_csv", "") or ""),
                "decision_record": str(
                    shadow_summary.get("decision_record", "") or ""
                ),
                "winner_signal": int(shadow_summary.get("winner_signal", 0) or 0),
            },
        }
        try:
            self._write_sweep_outcome(base_dir, state_dir, manifest)
        except Exception as exc:  # noqa: BLE001 - defensive
            _log.error("[sweep] manifest publication error: %s", exc)

        # 10) Generate execution state JSON for backtesting days. When the
        # sweep is NO_VALID_TIMEFRAME or PARTIAL/FAILED, publish an exits-only
        # state (partial=True) so carried positions still exit but new entries
        # are blocked.
        exec_partial = sweep_status != SWEEP_STATUS_OK
        no_valid_tf = sweep_status == SWEEP_STATUS_NO_VALID_TIMEFRAME
        if per_day_date is not None:
            self._call_write_exec_state(
                base_dir, per_day_date, base_config,
                partial=exec_partial, no_valid_timeframe=no_valid_tf,
                state_dir=state_dir,
            )
        elif not live_mode:
            self._call_write_exec_state(
                base_dir, self._execution_state_date(base_config), base_config,
                partial=exec_partial, no_valid_timeframe=no_valid_tf,
                state_dir=state_dir,
            )
