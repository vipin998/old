"""LiveFeedHelpersMixin - verbatim methods extracted from live_engine.py."""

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


class LiveFeedHelpersMixin:
    @staticmethod
    def _live_tf_minutes(value):
        mapping = {
            "1min": 1, "2min": 2, "3min": 3, "5min": 5, "10min": 10,
            "15min": 15, "30min": 30, "1h": 60, "4h": 240, "1d": 1440,
        }
        try:
            return mapping[TimeFrame.from_user_input(str(value)).value]
        except Exception:
            return 1

    @staticmethod
    def _is_live_trigger_bar(bar_datetime, trigger_minutes: int, config) -> bool:
        if trigger_minutes <= 1:
            return True
        if bar_datetime is None:
            return False
        bar_end = pd.Timestamp(bar_datetime) + pd.Timedelta(minutes=1)
        open_time = datetime.strptime(
            str(getattr(config, "session_open_time", "09:15")), "%H:%M"
        ).time()
        session_open = bar_end.replace(
            hour=open_time.hour, minute=open_time.minute, second=0, microsecond=0
        )
        minutes = (bar_end - session_open).total_seconds() / 60.0
        return minutes > 0 and minutes % trigger_minutes == 0
    def _live_feed_deadline(self, config):
        from trading_engine.utils.timezone import (
            SESSION_CLOSE, get_special_session, ist_now, parse_session_time,
        )
        mode = str(getattr(config, "live_feed_run_until", "market_close") or "market_close").strip()
        if mode.lower() in ("manual", "ctrl+c", "ctrlc"):
            return None
        now = ist_now()
        if mode.lower() in ("market_close", "close"):
            session = get_special_session(now.date())
            close_time = session[1] if session is not None else SESSION_CLOSE
        else:
            close_time = parse_session_time(mode, "15:30")
        return now.replace(hour=close_time.hour, minute=close_time.minute,
                           second=0, microsecond=0)
    def _prompt_live_feed_closed(self):
        print()
        print("  [LIVE-FEED] Market is closed right now.")
        print("    [W] Wait for the next session open")
        print("    [S] Snapshot on latest available REST data")
        print("    [E] Exit")
        try:
            choice = input("  Choose [W/S/E] default S: ").strip().lower() or "s"
        except (EOFError, KeyboardInterrupt):
            return "snapshot"
        if choice in ("w", "wait"):
            return "wait"
        if choice in ("e", "exit"):
            return "exit"
        return "snapshot"

    @staticmethod
    def _live_market_open(config=None):
        from trading_engine.utils.timezone import is_market_open, is_trading_day, ist_today
        if not is_market_open():
            return False
        holidays_path = getattr(config, "nse_holidays_path", None) if config is not None else None
        return is_trading_day(ist_today(), holidays_path)
    def _wait_for_live_feed_market_open(self, session_dir, config=None):
        def logger(message):
            return self._live_feed_log(session_dir, message)
        logger("waiting for the next market open (Ctrl+C to snapshot/exit)")
        last_log = time.monotonic()
        try:
            while not self._live_market_open(config):
                time.sleep(15)
                if time.monotonic() - last_log >= 300:
                    logger("still waiting for market open...")
                    last_log = time.monotonic()
            return True
        except KeyboardInterrupt:
            return False
    def _collect_open_positions(self, trades_by_tf, preset_key=None,
                                preset_label=None, export_dir=None) -> pd.DataFrame:
        """Return a DataFrame of trades whose entry has fired but exit is still
        pending (exit_time is null/empty). If export_dir is provided, the
        per-preset open positions are also written to open_positions.csv inside
        that directory."""
        rows = []
        tag = f"[preset={preset_key}]" if preset_key else ""
        for tf_name, tdf in trades_by_tf.items():
            if tdf is None or tdf.empty or "exit_time" not in tdf.columns:
                continue
            exit_str = tdf["exit_time"].astype(str).fillna("")
            open_mask = tdf["exit_time"].isna() | (exit_str == "") | (exit_str.str.lower() == "nan")
            opens = tdf[open_mask]
            n_open = len(opens)
            n_total = len(tdf)
            if n_open > 0:
                print(f"  {tag} {tf_name}: {n_open} open / {n_total} total trades (exit pending)")
            elif n_total > 0:
                print(f"  {tag} {tf_name}: 0 open / {n_total} total trades (all closed)")
            if opens.empty:
                continue

            # Current market price for this timeframe = last bar close from
            # the signals_<tf>.csv we just wrote. This lets us mark-to-market
            # every still-open trade so the OPEN POSITIONS table carries
            # unrealized pnl / pnl% alongside the entry details.
            current_price = self._latest_close_for_tf(export_dir, tf_name)

            for _, t in opens.iterrows():
                try:
                    entry_price = float(t.get("entry_price") or 0.0)
                except (TypeError, ValueError):
                    entry_price = 0.0
                try:
                    qty = float(t.get("quantity") or 0.0)
                except (TypeError, ValueError):
                    qty = 0.0
                ttype = str(t.get("trade_type", "")).upper()

                unrealized_pnl = ""
                unrealized_pnl_pct = ""
                if current_price is not None and entry_price > 0:
                    points = (current_price - entry_price) if ttype == "BUY" else (entry_price - current_price)
                    unrealized_pnl = float(points * qty)
                    unrealized_pnl_pct = float((points / entry_price) * 100.0)

                rows.append({
                    "preset": preset_key if preset_key is not None else "",
                    "preset_label": preset_label or "",
                    "timeframe": tf_name,
                    "entry_time": t.get("entry_time", ""),
                    "trade_type": ttype,
                    "entry_price": entry_price,
                    "quantity": qty,
                    "current_price": current_price if current_price is not None else "",
                    "unrealized_pnl": unrealized_pnl,
                    "unrealized_pnl_pct": unrealized_pnl_pct,
                    "pattern": t.get("pattern", ""),
                })

        df = pd.DataFrame(rows)
        if export_dir:
            write_csv_with_metadata(os.path.join(export_dir, "open_positions.csv"), df)
        return df
    def _latest_close_for_tf(self, export_dir, tf_name):
        """Return the close of the last bar in signals_<tf>.csv for this
        timeframe, or None if unavailable. Used to mark open positions to
        market in live mode."""
        if not export_dir:
            return None
        path = os.path.join(export_dir, f"signals_{tf_name}.csv")
        if not os.path.isfile(path):
            return None
        try:
            sdf = pd.read_csv(path, comment="#")
            if sdf.empty or "close" not in sdf.columns:
                return None
            return float(sdf["close"].iloc[-1])
        except Exception:
            return None
