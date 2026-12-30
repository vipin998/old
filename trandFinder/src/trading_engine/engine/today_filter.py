"""TodayFilterMixin - verbatim methods extracted from live_engine.py."""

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


class TodayFilterMixin:
    def _summarize_open_positions_by_preset(self, open_df, win_counts, base_dir, live_mode=False):
        """Aggregate open positions by preset, computing mark-to-market
        performance metrics (total_trades, winning_trades, win_rate_pct,
        total_pnl, profit_factor, times_first) from the current_price-based
        unrealized_pnl. Tracks a separate winner history for open positions:
        on each scan, the preset with the best profit_factor, win_rate_pct,
        total_pnl gets times_first incremented, then sorting uses that count
        as the primary stability metric. Negative PnL presets are pushed below
        positive PnL presets within the same times_first tier."""
        if open_df is None or open_df.empty:
            return pd.DataFrame()

        rows = []
        for preset_key, group in open_df.groupby("preset"):
            # Ensure unrealized_pnl is numeric; treat missing/empty as 0
            pnl = pd.to_numeric(group["unrealized_pnl"], errors="coerce").fillna(0.0)
            total_trades = len(group)
            winning_trades = int((pnl > 0).sum())
            losing_trades = total_trades - winning_trades
            win_rate_pct = float((winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0)
            total_pnl = float(pnl.sum())
            gp = float(pnl[pnl > 0].sum())
            gl = float(-pnl[pnl <= 0].sum())
            profit_factor = safe_div(gp, gl, default=PF_CAP if gp > 0 else 0.0)
            preset_label = group["preset_label"].iloc[0] if "preset_label" in group.columns else ""
            # Get SL and Target values from preset logic
            sl_val = 0.0
            target_val = 0.0
            if preset_key in RR_PRESETS:
                preset_config = RR_PRESETS[preset_key]
                sl_val = preset_config[2] if preset_config[2] is not None else 0.0
                target_val = preset_config[3] if preset_config[3] is not None else 0.0

            rows.append({
                "preset": preset_key,
                "preset_label": preset_label,
                "total_trades": total_trades,
                "winning_trades": winning_trades,
                "losing_trades": losing_trades,
                "win_rate_pct": win_rate_pct,
                "total_pnl": total_pnl,
                "profit_factor": profit_factor,
                "SL": sl_val,
                "Target": target_val,
            })

        if not rows:
            return pd.DataFrame()

        summary = pd.DataFrame(rows)

        # Determine the current-scan winner based on profit_factor, win_rate_pct, total_pnl
        # (in that priority order). This is the "live winner" for open positions.
        if not summary.empty:
            # Sort by the live metrics to find the winner
            sorted_by_metrics = summary.sort_values(
                ["profit_factor", "win_rate_pct", "total_pnl"],
                ascending=[False, False, False],
            )
            current_winner_key = str(sorted_by_metrics.iloc[0]["preset"])
        else:
            current_winner_key = None

        # Load/update separate winner history for open positions
        today = self._date_str()
        hist_path = os.path.join(base_dir, f"open_positions_winner_history_{today}.csv")
        open_win_counts = {}
        if os.path.isfile(hist_path):
            try:
                hdf = pd.read_csv(hist_path, comment="#")
                open_win_counts = {str(k): int(v) for k, v in zip(hdf["preset"], hdf["times_first"])}
            except Exception:
                open_win_counts = {}

        # Increment the winner count in live mode
        if live_mode and current_winner_key is not None:
            open_win_counts[current_winner_key] = open_win_counts.get(current_winner_key, 0) + 1
            out = pd.DataFrame(
                [{"preset": k, "times_first": v} for k, v in open_win_counts.items()]
            ).sort_values("times_first", ascending=False).reset_index(drop=True)
            write_csv_with_metadata(hist_path, out)

        # Attach times_first to summary
        summary["times_first"] = summary["preset"].astype(str).map(
            lambda k: int(open_win_counts.get(str(k), 0))
        )

        # Sort by times_first (stability primary), then push negative-PnL presets
        # below positive ones, then by profit/win-rate/pnl.
        # Always keep times_first as the dominant axis so stable winners stay on top.
        summary = summary.copy()
        summary["_negative_pnl"] = summary["total_pnl"].apply(lambda x: x < 0 if pd.notna(x) else True)
        summary = summary.sort_values(
            ["times_first", "_negative_pnl", "profit_factor", "win_rate_pct", "total_pnl"],
            ascending=[False, True, False, False, False],
        ).reset_index(drop=True)
        summary = summary.drop(columns=["_negative_pnl"])
        return summary
    def _filter_to_today(self, export_dir, trades_by_tf, target_date=None, config=None):
        target_date = self._config_target_date(config, target_date)
        today_str = target_date.isoformat()
        use_metadata = bool(getattr(config, "session_metadata_in_csv", True)) if config is not None else True

        for tf_name, tdf in list(trades_by_tf.items()):
            if tdf is None or tdf.empty:
                continue
            mask = tdf["entry_time"].astype(str).str.startswith(today_str)
            filtered = tdf[mask].reset_index(drop=True).drop_duplicates()
            _log.debug(
                "[flow] today-filter: %s %d -> %d trade(s) for %s",
                tf_name, len(tdf), len(filtered), today_str,
            )
            trades_by_tf[tf_name] = filtered
            # summary/none export modes never wrote this file for
            # non-essential presets; only rewrite files we actually wrote
            # (full mode always wrote them right before this call).
            trades_path = os.path.join(export_dir, f"trades_{tf_name}.csv")
            if os.path.isfile(trades_path):
                write_csv_with_metadata(trades_path, filtered, add_metadata=use_metadata)

            sig_path = os.path.join(export_dir, f"signals_{tf_name}.csv")
            if os.path.isfile(sig_path):
                try:
                    sdf = pd.read_csv(sig_path, comment="#")
                    if "datetime" in sdf.columns:
                        sdf = sdf[sdf["datetime"].astype(str).str.startswith(today_str)].reset_index(drop=True)
                        write_csv_with_metadata(sig_path, sdf, add_metadata=use_metadata)
                except Exception:
                    pass
    def _recompute_summary_after_today_filter(self, summary_df, trades_by_tf, config):
        """After trades_by_tf has been filtered down to today's trades, the
        per-timeframe stats in summary_df (total_trades, wins, losses,
        win_rate_pct, total_pnl, profit_factor) must be recomputed so the
        console table matches the contents of trades_<tf>.csv on disk.

        Buy/sell/total signal counts and candle counts are left untouched as
        they reflect indicator output, not the today-filtered trade set."""
        if summary_df is None or summary_df.empty:
            return summary_df

        df = summary_df.copy()
        from trading_engine.models.task_status import is_rankable_status
        for idx, row in df.iterrows():
            tf_name = row.get("timeframe")
            # Failed/insufficient rows keep their typed status and error —
            # never overwrite them with zero-profit metrics.
            if "status" in df.columns and not is_rankable_status(row.get("status")):
                continue
            tdf = trades_by_tf.get(tf_name)
            if tdf is None or tdf.empty:
                df.at[idx, "total_trades"] = 0
                df.at[idx, "winning_trades"] = 0
                df.at[idx, "losing_trades"] = 0
                df.at[idx, "win_rate_pct"] = 0.0
                df.at[idx, "total_pnl"] = 0.0
                df.at[idx, "profit_factor"] = 0.0
                continue

            closed = tdf[tdf["exit_time"].notna() & (tdf["exit_time"].astype(str) != "")]
            n = int(len(closed))
            if n == 0:
                df.at[idx, "total_trades"] = 0
                df.at[idx, "winning_trades"] = 0
                df.at[idx, "losing_trades"] = 0
                df.at[idx, "win_rate_pct"] = 0.0
                df.at[idx, "total_pnl"] = 0.0
                df.at[idx, "profit_factor"] = 0.0
                continue

            pnl = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
            wins = int((pnl > 0).sum())
            losses = int((pnl <= 0).sum())
            gp = float(pnl[pnl > 0].sum())
            gl = float(-pnl[pnl <= 0].sum())
            df.at[idx, "total_trades"] = n
            df.at[idx, "winning_trades"] = wins
            df.at[idx, "losing_trades"] = losses
            df.at[idx, "win_rate_pct"] = float((wins / n) * 100.0)
            df.at[idx, "total_pnl"] = float(pnl.sum())
            df.at[idx, "profit_factor"] = safe_div(gp, gl, default=PF_CAP if gp > 0 else 0.0)

        # Re-rank using the freshly computed numbers so "best" and the table
        # order both reflect today's trades. Negative-PnL rows are pushed below
        # positive-PnL rows within the same rankable tier.
        min_trades = getattr(config, "min_trades_for_ranking", 5)
        if "total_trades" in df.columns:
            if "status" in df.columns:
                _ok = df["status"].map(
                    lambda v: pd.notna(v) and is_rankable_status(v)
                ).astype(bool)
            else:
                _ok = pd.Series(True, index=df.index)
            df["rankable"] = _ok & (df["total_trades"].fillna(0) >= min_trades)
            df["_neg_pnl"] = df["total_pnl"].apply(lambda x: x < 0 if pd.notna(x) else True)
            df = df.sort_values(
                ["rankable", "_neg_pnl", "win_rate_pct", "total_pnl"],
                ascending=[False, True, False, False],
            ).reset_index(drop=True)
            df = df.drop(columns=["_neg_pnl"])
        return df
    def _print_open_positions(self, open_df: pd.DataFrame, title: str):
        if open_df is None or open_df.empty:
            return
        print()
        print("=" * 130)
        print(f"  {title}")
        print("=" * 130)
        cols = [c for c in ["preset", "preset_label", "timeframe", "entry_time",
                            "trade_type", "entry_price", "quantity", "current_price",
                            "unrealized_pnl", "unrealized_pnl_pct", "pattern"]
                if c in open_df.columns]
        disp = open_df[cols].copy()
        for c in ("entry_price", "current_price", "unrealized_pnl", "unrealized_pnl_pct"):
            if c in disp.columns:
                disp[c] = disp[c].apply(
                    lambda v: f"{float(v):.2f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                )
        print(disp.to_string(index=False))
        print("-" * 130)
        print(f"  Total open: {len(open_df)}")
        print()
