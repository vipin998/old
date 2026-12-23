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
from trading_engine.models import TimeFrame
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides
from trading_engine.stability.engine import PF_CAP, rank_comparison_df
from trading_engine.storage.session import archive_old_sessions, build_output_dir, init_session, print_session_info, write_csv_with_metadata
from trading_engine.utils.clock import RealClock
from trading_engine.utils.guards import setup_pandas_strict_mode
from trading_engine.utils.lint import run_merge_asof_direction_audit, run_negative_shift_ban, run_normalization_lookahead_check
from trading_engine.utils.validation import print_validation_summary, validate_config

_log = logging.getLogger(__name__)


class SweepFinalizeMixin:
    def _finalize_preset_sweep(self, results, open_positions_all, base_config,
                               live_mode, per_day_date, per_scan_side_effects,
                               base_dir, state_dir):
        # 1) Snapshot ranking for THIS scan (volatile - flips each minute).
        snapshot_ranked = sorted(
            results,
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
        winner_closed_trades = (
            int(snapshot_winner.get("_stability_metrics", {}).get("closed_trades", 0) or 0)
            if snapshot_winner else 0
        )
        win_counts = self._update_preset_winner_history(
            state_dir, snapshot_winner_key, live_mode,
            winner_closed_trades=winner_closed_trades,
        )

        for r in snapshot_ranked:
            r["times_first"] = int(win_counts.get(str(r["preset"]), 0))

        compare_df = self._apply_stability_engine_to_results(
            snapshot_ranked,
            base_dir=state_dir,
            live_mode=live_mode,
        )

        ranked = compare_df.to_dict("records")

        timestamp = self._now().strftime("%Y%m%d_%H%M%S")
        compare_path = os.path.join(base_dir, f"preset_comparison_{timestamp}.csv")
        self._write_comparison_csv_with_boundaries(compare_path, compare_df)
        if state_dir != base_dir:
            # Per-scan dirs: also keep the comparison in the persistent
            # state dir so the stable-winner skip logic can see the scan
            # history across sweeps.
            self._write_comparison_csv_with_boundaries(
                os.path.join(state_dir, f"preset_comparison_{timestamp}.csv"),
                compare_df,
            )

        print()
        print("=" * 80)
        sort_desc = (
            "PRESET COMPARISON - STABILITY ENGINE "
            "(sorted by status, positive_closed_pnl, smoothed_score, confidence, pf_20, expectancy_20, total_closed_pnl)"
        )
        print(sort_desc)
        print("=" * 80)
        print(compare_df.to_string(index=False))
        print()
        winner = ranked[0]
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
        print(f"Saved: {compare_path}")

        # Copy winner's signals CSV to date-level directory
        import shutil
        winner_export_dir = str(winner.get("export_dir", ""))
        winner_tf = str(winner.get("best_tf", ""))
        if per_scan_side_effects and winner_export_dir and winner_tf:
            src_sig = os.path.join(winner_export_dir, f"signals_{winner_tf}.csv")
            if os.path.isfile(src_sig):
                live_date_dir = os.path.join(base_dir, f"live_{self._date_str()}")
                os.makedirs(live_date_dir, exist_ok=True)
                dst_sig = os.path.join(live_date_dir, f"signals_{winner_tf}.csv")
                shutil.copy2(src_sig, dst_sig)
                print(f"Saved: {dst_sig}")

        # Consolidated "OPEN POSITIONS" table across all presets - the trades
        # whose entry fired today but whose exit is still pending.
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

        # New table: scan ACTIVE presets for live trade signals
        if live_mode:
            self._print_active_signal_table(ranked, base_dir)

        # Generate execution state JSON for backtesting days
        if per_day_date is not None:
            self._write_backtest_execution_state(base_dir, per_day_date, base_config)
        elif not live_mode:
            self._write_backtest_execution_state(
                base_dir, self._execution_state_date(base_config), base_config
            )

