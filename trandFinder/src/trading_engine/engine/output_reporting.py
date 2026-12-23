"""OutputReportingMixin - verbatim methods extracted from live_engine.py."""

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
from .signal_tables import SignalTablesMixin

_log = logging.getLogger(__name__)


class OutputReportingMixin(SignalTablesMixin):
    def _print_and_save(self, optimizer, export_dir, summary_df, top10, trades_by_tf, config):
        os.makedirs(export_dir, exist_ok=True)
        use_metadata = bool(getattr(config, "session_metadata_in_csv", True))
        write_csv_with_metadata(
            os.path.join(export_dir, "timeframe_optimization.csv"),
            summary_df, add_metadata=use_metadata,
        )

        print("=== Timeframe Optimization Summary ==="
              " (sorted by rankable, positive_pnl, win_rate_pct, total_pnl)")
        cols = ["timeframe","candles","buy_signals","sell_signals","total_signals","total_trades","winning_trades","losing_trades","win_rate_pct","total_pnl","profit_factor","rankable","error"]
        cols = [c for c in cols if c in summary_df.columns]
        print(summary_df[cols].to_string(index=False))

        mode = (config.evaluation_mode or "both").lower()
        if mode != "signals":
            print()
            print("=== Trades Per Timeframe ===")
            order = [t.value for t in (config.selected_timeframes or config.timeframe.optimizer_set())]
            for tf in order:
                print()
                print(f"--- {tf} ---")
                tdf = trades_by_tf.get(tf)
                if tdf is None or tdf.empty:
                    print("No trades")
                else:
                    cols2 = ["timeframe"] + [c for c in tdf.columns if c != "timeframe"]
                    print(tdf[cols2].to_string(index=False))

            top10_path = os.path.join(export_dir, "top10_trades_all_timeframes.csv")
            write_csv_with_metadata(top10_path, top10, add_metadata=use_metadata)
            print()
            print(f"Saved: {top10_path}")

        best = optimizer.best(summary_df, config)
        if best:
            msg = (
                f"Best timeframe: {best.get('timeframe')} | win_rate={float(best.get('win_rate_pct', 0)):.2f}% | "
                f"trades={int(best.get('total_trades', 0))} | pnl={float(best.get('total_pnl', 0)):.2f}"
            )
            if getattr(config, "high_winrate_mode", False):
                msg += f" | target_wr={float(getattr(config,'target_win_rate_pct',80.0)):.0f}%"
            with open(os.path.join(export_dir, "best_timeframe.txt"), "w", encoding="utf-8") as f:
                f.write(msg)
            print()
            print(msg)
    def _build_latest_values(self, export_dir, config) -> pd.DataFrame:
        """Read the last bar from each signals_<tf>.csv and assemble a snapshot
        of the most recent indicator/price values per timeframe. Saved as
        latest_values.csv inside export_dir and returned for display."""
        rows = []
        order = [t.value for t in (config.selected_timeframes or [])]
        for tf_name in order:
            sig_path = os.path.join(export_dir, f"signals_{tf_name}.csv")
            if not os.path.isfile(sig_path):
                continue
            try:
                sdf = pd.read_csv(sig_path, comment="#")
                if sdf.empty:
                    continue
                last = sdf.iloc[-1]

                # Locate the most recent non-zero signal (buy=1, sell=-1).
                last_sig_val = 0
                last_sig_time = ""
                if "signal" in sdf.columns:
                    nonzero = sdf[sdf["signal"].fillna(0) != 0]
                    if not nonzero.empty:
                        ls = nonzero.iloc[-1]
                        last_sig_val = int(ls.get("signal", 0))
                        last_sig_time = str(ls.get("datetime", ""))

                rows.append({
                    "timeframe": tf_name,
                    "last_bar": str(last.get("datetime", "")),
                    "close": float(last.get("close", float("nan"))),
                    "ema_fast": float(last.get("ema_fast", float("nan"))),
                    "ema_slow": float(last.get("ema_slow", float("nan"))),
                    "ema_fast_slope_deg": float(last.get("ema_fast_slope_deg", float("nan"))),
                    "ema_slow_slope_deg": float(last.get("ema_slow_slope_deg", float("nan"))),
                    "last_signal": {1: "BUY", -1: "SELL", 0: "-"}.get(last_sig_val, "-"),
                    "last_signal_time": last_sig_time,
                })
            except Exception as e:
                rows.append({"timeframe": tf_name, "last_bar": "", "close": 0.0,
                             "ema_fast": 0.0, "ema_slow": 0.0,
                             "ema_fast_slope_deg": 0.0, "ema_slow_slope_deg": 0.0,
                             "last_signal": f"ERR:{e}", "last_signal_time": ""})

        latest_df = pd.DataFrame(rows)
        if not latest_df.empty:
            use_metadata = bool(getattr(config, "session_metadata_in_csv", True))
            write_csv_with_metadata(os.path.join(export_dir, "latest_values.csv"), latest_df, add_metadata=use_metadata)
        return latest_df
    def _print_latest_values(self, latest_df: pd.DataFrame):
        if latest_df is None or latest_df.empty:
            return
        print()
        print("=" * 130)
        print("  LATEST VALUES PER TIMEFRAME (refreshed every scan)")
        print("=" * 130)
        header = (
            f"{'TF':<7} {'LastBar':<20} {'Close':>10} {'EMA_F':>10} {'EMA_S':>10} "
            f"{'SlopeF':>8} {'SlopeS':>8} {'LastSig':>8} {'LastSigTime':<20}"
        )
        print(header)
        print("-" * 130)
        for _, r in latest_df.iterrows():
            print(
                f"{str(r.get('timeframe','')):<7} {str(r.get('last_bar','')):<20} "
                f"{float(r.get('close',0)):>10.2f} {float(r.get('ema_fast',0)):>10.2f} "
                f"{float(r.get('ema_slow',0)):>10.2f} {float(r.get('ema_fast_slope_deg',0)):>8.2f} "
                f"{float(r.get('ema_slow_slope_deg',0)):>8.2f} {str(r.get('last_signal','-')):>8} "
                f"{str(r.get('last_signal_time','')):<20}"
            )
        print("-" * 130)
        print()
    def _print_single_signal_monitor(self, export_dir, config, summary_df, optimizer):
        """For single-preset live mode, build a synthetic ranked entry and
        delegate to _print_active_signal_table."""
        if summary_df is None or summary_df.empty:
            return
        best = optimizer.best(summary_df, config)
        if not best:
            return

        best_tf = str(best.get("timeframe", ""))
        if not best_tf:
            return

        wr = float(best.get("win_rate_pct", 0))
        trades = int(best.get("total_trades", 0))
        pnl = float(best.get("total_pnl", 0))
        pf = float(best.get("profit_factor", 0))

        preset_key = str(getattr(config, "preset_key", "?"))
        label = getattr(config, "preset_label", "") or str(config.strategy_type or "")

        ranked_entry = {
            "preset": preset_key,
            "label": label,
            "best_tf": best_tf,
            "size_multiplier": 1.0,
            "smoothed_score": 0.0,
            "win_rate_pct": wr,
            "total_trades": trades,
            "total_closed_pnl": pnl,
            "pf_20": pf,
            "export_dir": export_dir,
            "status": "ACTIVE",
        }
        base_dir = os.path.dirname(export_dir) if os.path.isfile(export_dir) else export_dir
        self._print_active_signal_table([ranked_entry], base_dir)
    def _resolve_signal_path(self, export_dir, preset_key, label, best_tf, base_dir):
        """Try multiple locations for a signals CSV and return the first
        that exists, or None."""
        today_str = self._date_str()
        candidates = [
            os.path.join(export_dir, f"signals_{best_tf}.csv"),
        ]
        if preset_key and label:
            safe_label = label.replace(' ', '_').replace('(', '').replace(')', '')
            for ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
                safe_label = safe_label.replace(ch, '-')
            candidates += [
                os.path.join(base_dir, f"preset{preset_key}_{safe_label}", f"signals_{best_tf}.csv"),
                os.path.join(base_dir, f"live_{today_str}_preset{preset_key}_{safe_label}", f"signals_{best_tf}.csv"),
            ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None
