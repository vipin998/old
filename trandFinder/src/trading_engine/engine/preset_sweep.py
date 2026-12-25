"""PresetSweepMixin - extracted from live_engine.py._run_all_presets."""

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

# Minimum #1 finishes before the stable-winner skip optimization activates
# (canonical home of this constant; live_engine re-exports it for
# ``trading_engine.engine``). Overridable via LIVE_SKIP_MIN_FIRSTS.
STABLE_WINNER_MIN_FIRSTS = 5


class PresetSweepMixin:
    def _run_all_presets(self, base_config, live_mode: bool, per_day_date=None,
                         per_scan_side_effects: bool = True,
                         base_dir_override: str | None = None,
                         state_dir_override: str | None = None):
        setup_pandas_strict_mode(base_config)
        run_negative_shift_ban(base_config)
        run_normalization_lookahead_check(base_config)
        run_merge_asof_direction_audit(base_config)
        repo = self.container.repository(base_config.data_source)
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

        results = []
        open_positions_all = []
        for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in preset_items:
            self._run_preset_row(key, label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr,
                                 optimizer, base_config, live_mode, per_day_date,
                                 skip_presets, _clone_of, stable_key, state_dir, base_dir,
                                 per_scan_side_effects, results, open_positions_all)
        if not results:
            print("No preset produced results.")
            return

        return self._finalize_preset_sweep(
            results, open_positions_all, base_config, live_mode, per_day_date,
            per_scan_side_effects, base_dir, state_dir)

