"""SignalTablesMixin - active signal / top-10 table output helpers.

Extracted verbatim from output_reporting.py."""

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


class SignalTablesMixin:
    def _print_active_signal_table(self, ranked, base_dir):
        """After PRESET COMPARISON and OPEN POSITIONS, scan each ACTIVE
        (and WARNING) preset's best timeframe for live trade signals on
        the latest bar. Shows entry details, risk metrics, position sizing."""
        today_str = self._date_str()
        term_width = shutil.get_terminal_size((120, 20)).columns
        capital = 100000.0
        rows = []

        for r in ranked:
            status = str(r.get("status", ""))
            if status not in ("ACTIVE", "WARNING"):
                continue

            preset_key = str(r.get("preset", ""))
            label = str(r.get("label", ""))
            best_tf = str(r.get("best_tf", ""))
            size_mult = float(r.get("size_multiplier", 0))
            score = float(r.get("smoothed_score", 0))
            wr = float(r.get("win_rate_pct", 0))
            int(r.get("total_trades", 0))
            pnl = float(r.get("total_closed_pnl", 0))
            pf20 = float(r.get("pf_20", 0))
            export_dir = str(r.get("export_dir", ""))

            if not best_tf:
                continue

            sig_path = self._resolve_signal_path(export_dir, preset_key, label, best_tf, base_dir)
            if sig_path is None:
                continue

            try:
                sdf = pd.read_csv(sig_path, comment="#")
                if sdf.empty:
                    continue

                last = sdf.iloc[-1]
                last_bar = str(last.get("datetime", ""))
                sig_val = int(last.get("signal", 0))

                # Truncate label to fit terminal width
                max_label = max(12, term_width // 10)
                short_label = label if len(label) <= max_label else label[:max_label - 2] + ".."

                base_cols = {
                    "P": preset_key, "Label": short_label,
                    "TF": best_tf, "S": status[:3],
                    "WR": f"{wr:.0f}%", "PnL": f"{pnl:.0f}",
                    "PF": f"{pf20:.1f}", "Sc": f"{score:.0f}",
                    "Sz": f"{size_mult:.1f}x", "Bar": last_bar[-8:],
                }

                if sig_val == 0:
                    base_cols.update({"Sig": "--",
                        "Entry": "--", "SL": "--", "Tg": "--",
                        "SL%": "--", "RR": "--", "Patt": "--"})
                    rows.append(base_cols)
                    continue

                direction = "B" if sig_val == 1 else "S"
                entry = float(last.get("entry_price", 0))
                sl = float(last.get("stop_loss", 0))
                tgt = float(last.get("target", 0))
                pattern = str(last.get("pattern", ""))

                if sig_val == 1:
                    sl_dist = entry - sl
                    tgt_dist = tgt - entry
                else:
                    sl_dist = sl - entry
                    tgt_dist = entry - tgt

                sl_pct = (sl_dist / entry * 100) if entry > 0 else 0.0
                rr = (tgt_dist / sl_dist) if sl_dist > 0 else 0.0
                risk_per_trade = capital * 0.02 * size_mult
                position_qty = max(1, int(risk_per_trade / sl_dist)) if sl_dist > 0 else 0

                short_pat = pattern[:12] if pattern else "--"
                base_cols.update({
                    "Sig": direction,
                    "Entry": f"{entry:.1f}", "SL": f"{sl:.1f}" if sl else "--",
                    "Tg": f"{tgt:.1f}" if tgt else "--",
                    "SL%": f"{sl_pct:.1f}%", "RR": f"{rr:.1f}",
                    "Qty": position_qty,
                    "Patt": short_pat,
                })
                rows.append(base_cols)
            except Exception:
                continue

        sep = "=" * min(term_width, 140)
        sep2 = "-" * min(term_width, 140)

        print()
        print(sep)
        print("  SIGNAL MONITOR  (ACTIVE/WARNING presets \u2014 latest bar scan)  "
              "(sorted by status, positive_closed_pnl, smoothed_score, confidence, pf_20, expectancy_20, total_closed_pnl)")
        print(sep)

        statuses = set(str(r.get("status", "")) for r in ranked)
        mon_count = sum(1 for r in ranked if str(r.get("status", "")) in ("ACTIVE", "WARNING"))
        signal_count = sum(1 for row in rows if row.get("Sig", "--") != "--")
        no_signal_count = sum(1 for row in rows if row.get("Sig", "--") == "--")

        if not rows:
            if mon_count == 0:
                any(s in statuses for s in ("ACTIVE", "WARNING"))
                print(f"  No ACTIVE/WARNING presets ({len(ranked)} total in comparison).")
            else:
                print(f"  {mon_count} ACTIVE/WARNING preset(s) -- all signals CSV unavailable.")
            print()
            return

        df = pd.DataFrame(rows)
        sig_path = os.path.join(base_dir, f"active_signal_monitor_{today_str}.csv")
        write_csv_with_metadata(sig_path, df)

        print(df.to_string(index=False))
        print(sep2)
        print(f"  Monitored: {mon_count}  |  Signal: {signal_count}  |  No Signal: {no_signal_count}")
        print(f"Saved: {sig_path}")
    def _rebuild_top10(self, trades_by_tf):
        frames = [t for t in trades_by_tf.values() if t is not None and not t.empty]
        if not frames:
            return pd.DataFrame()
        all_trades = pd.concat(frames, ignore_index=True)
        exit_str = all_trades["exit_time"].astype(str).fillna("")
        closed_mask = all_trades["exit_time"].notna() & (exit_str != "") & (exit_str.str.lower() != "nan")
        closed = all_trades[closed_mask].copy()
        if closed.empty:
            return closed
        closed["pnl"] = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
        return closed.sort_values("pnl", ascending=False).head(10).reset_index(drop=True)
    def _write_comparison_csv_with_boundaries(self, path, df):
        if df is None or df.empty:
            write_csv_with_metadata(path, df, add_metadata=False)
            return

        preset_col = "preset"
        if preset_col not in df.columns:
            write_csv_with_metadata(path, df, add_metadata=False)
            return

        write_csv_with_metadata(path, df, add_metadata=False)

