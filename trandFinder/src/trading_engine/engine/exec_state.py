"""ExecStateMixin - execution-state JSON writing (orchestrator + phases).

``_write_backtest_execution_state`` was split into focused phases:
skeleton -> skip-day -> trades/signals population (StatePopulationMixin) ->
ledger merge (ExecLedgerMixin) -> consistency -> atomic write + archive.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import timedelta

import pandas as pd

from .exec_ledger import ExecLedgerMixin
from .state_population import StatePopulationMixin

_log = logging.getLogger(__name__)


class ExecStateMixin(ExecLedgerMixin, StatePopulationMixin):
    def _write_backtest_execution_state(self, base_dir, day_date, config=None,
                                        winner=None, state_dir=None,
                                        partial: bool = False,
                                        skip_day: bool = False,
                                        skip_reason: str = "negative_winner_pnl",
                                        signal_extra=None):
        """Write execution_state_{date}.json for the best run under base_dir.

        ``winner`` may be passed explicitly (single-preset / live-feed runs);
        otherwise the best ACTIVE preset is picked from preset_comparison CSVs.
        ``partial=True`` marks an EARLY write (stable-winner fast path): the
        bridge should react to exits in it but only enter positions from
        complete (final) writes.
        ``skip_day=True`` records a no-trade session (winner had negative
        PnL): the state is written with zero positions and realized_pnl=0
        so the day is visible as skipped.
        """
        # Hard research guard: RESEARCH_MODE=1 suppresses every execution
        # state write so research runs can NEVER publish a state the option
        # bridge would pick up (the research/execution split from
        # solutionLive.md).
        if os.getenv("RESEARCH_MODE", "").strip() == "1":
            print("  [RESEARCH] execution-state write suppressed (research mode)")
            return None

        allow_long = bool(getattr(config, "allow_long", True)) if config is not None else True
        allow_short = bool(getattr(config, "allow_short", True)) if config is not None else True

        # Stale-open filter: a newly promoted winner brings its whole-day
        # simulation with it, so open positions whose entry fired more than
        # live_feed_open_max_age_minutes ago must NOT be published to the
        # bridge (it would buy hours-old signals at current prices).
        # Positions carried over from earlier writes are exempt - they were
        # published when fresh and stay until closed.
        open_age_cutoff = None
        if config is not None:
            max_open_age = int(getattr(config, "live_feed_open_max_age_minutes", 0) or 0)
            if max_open_age > 0:
                open_age_cutoff = (
                    self._now().replace(tzinfo=None) - timedelta(minutes=max_open_age)
                )

        iso_date = day_date.isoformat()
        out_dir = state_dir or base_dir
        os.makedirs(out_dir, exist_ok=True)
        state_path = os.path.join(out_dir, f"execution_state_{iso_date}.json")

        if winner is None:
            winner = self._best_across_comparisons(base_dir)
        if winner is None:
            # No tradable winner this scan: keep the existing ledger untouched.
            # Positions published as open earlier stay open until an explicit
            # close appears (the option bridge squares them at EOD).
            _log.debug("[flow] exec-state: no winner - ledger untouched")
            print("  [EXEC STATE] No winner -- keeping existing execution state")
            return

        _log.debug(
            "[flow] exec-state: writing | winner=%s [%s] tf=%s partial=%s skip_day=%s",
            winner.get("preset"), winner.get("label"), winner.get("best_tf"),
            partial, skip_day,
        )

        if skip_day:
            return self._state_skip_day(
                winner, signal_extra, state_path, iso_date, partial, skip_reason)

        state = self._build_state_skeleton(winner, partial)
        export_dir = str(winner.get("export_dir", ""))
        best_tf = str(winner.get("best_tf", ""))

        self._state_from_trades(state, winner, export_dir, best_tf,
                                allow_long, allow_short, open_age_cutoff)
        self._state_from_signals(state, winner, export_dir, best_tf,
                                 allow_long, allow_short, open_age_cutoff)
        self._merge_ledger(state, winner, state_path, state_dir, out_dir)

        state["realized_pnl"] = round(state["realized_pnl"], 2)

        # Keep signal_info consistent with the actual ledger: total_pnl must
        # reflect the realized pnl of the published positions, not the
        # winner's whole-day all-timeframe stat (which counts trades the
        # ledger never contained and showed stale values all day).
        if isinstance(state.get("signal_info"), dict):
            state["signal_info"]["total_pnl"] = state["realized_pnl"]
            for entry in state.get("executed_signals") or []:
                entry["total_pnl"] = state["realized_pnl"]
            if isinstance(signal_extra, dict):
                state["signal_info"].update(signal_extra)

        # Atomic write: the bridge watcher fires on file events, so the state
        # file must never be observed half-written (temp file + os.replace).
        # The bridge ignores *.tmp files (see optionChain _is_relevant).
        tmp_path = state_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
        os.replace(tmp_path, state_path)
        _log.debug(
            "[flow] exec-state: wrote %s | open=%d closed=%d signals=%d pnl=%.2f",
            state_path,
            len(state.get("open_positions") or []),
            len(state.get("closed_positions") or []),
            len(state.get("executed_signals") or []),
            state.get("realized_pnl", 0.0),
        )
        self._archive_execution_state(state, state_path)
        if state["closed_positions"] or state["open_positions"]:
            print(f"Saved: {state_path}")
        return state_path

    def _build_state_skeleton(self, winner, partial):
        return {
            "executed_signals": [],
            "open_positions": [],
            "closed_positions": [],
            "realized_pnl": 0.0,
            "win_count": 0,
            "loss_count": 0,
            "order_count": 0,
            "partial": bool(partial),
            "signal_info": {
                "smoothed_score": float(winner.get("smoothed_score", 0)),
                "profit_factor": float(winner.get("profit_factor", 0)),
                "total_pnl": float(winner.get("total_pnl", 0)),
                "preset": str(winner.get("preset", "")),
                "label": str(winner.get("label", "")),
                "best_tf": str(winner.get("best_tf", "")),
                "size_multiplier": float(winner.get("size_multiplier", 1.0) or 1.0),
            },
        }

    def _state_skip_day(self, winner, signal_extra, state_path, iso_date,
                        partial, skip_reason):
        state = {
            "executed_signals": [],
            "open_positions": [],
            "closed_positions": [],
            "realized_pnl": 0.0,
            "win_count": 0,
            "loss_count": 0,
            "order_count": 0,
            "partial": bool(partial),
            "skipped_day": True,
            "skip_reason": skip_reason or "negative_winner_pnl",
            "signal_info": {
                "smoothed_score": float(winner.get("smoothed_score", 0) or 0),
                "profit_factor": float(winner.get("profit_factor", 0) or 0),
                "total_pnl": float(winner.get("total_pnl", 0) or 0),
                "preset": str(winner.get("preset", "")),
                "label": str(winner.get("label", "")),
                "best_tf": str(winner.get("best_tf", "")),
                "size_multiplier": float(winner.get("size_multiplier", 1.0) or 1.0),
            },
        }
        if isinstance(signal_extra, dict):
            state["signal_info"].update(signal_extra)
        _skip_prev = self._load_previous_state(state_path)
        state["promotion_history"] = (
            [h for h in (_skip_prev.get("promotion_history") or []) if isinstance(h, dict)]
            if _skip_prev else []
        )
        state["write_count"] = self._safe_int(_skip_prev.get("write_count", 0)) + 1 if _skip_prev else 1
        state["last_written_at"] = self._now().strftime("%Y-%m-%dT%H:%M:%S%z")
        write_ok = False
        try:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            write_ok = True
            print(
                f"  [EXEC STATE] No-trade day {iso_date}: winner preset "
                f"{state['signal_info']['preset']} "
                f"({state['signal_info']['label']}) pnl "
                f"{state['signal_info']['total_pnl']:.2f} skipped "
                f"({state['skip_reason']}), realized_pnl=0"
            )
        except Exception as e:
            print(f"  [EXEC STATE] Error writing skip state: {e}")
        if write_ok:
            self._archive_execution_state(state, state_path)
        return
