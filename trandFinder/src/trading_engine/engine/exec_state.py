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
from .ledger_events import ledger_event
from .state_population import StatePopulationMixin

_log = logging.getLogger(__name__)

_AUDIT_FLUSH_TIMEOUT_SEC = 2.0


def _csv_bool(value) -> bool:
    """Parse an authorization boolean after a CSV round-trip: the comparison
    CSV serializes Python bools to "True"/"False" strings."""
    if isinstance(value, bool):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _flush_logging_before_commit(timeout: float = _AUDIT_FLUSH_TIMEOUT_SEC) -> bool:
    """Drain the async logging queue and fsync the reliable audit sink before
    an execution-state commit. Bounded so a slow disk never blocks the
    trading loop indefinitely; a failed flush logs and returns False."""
    try:
        from trading_engine.monitoring.logging_config import flush_logging

        return bool(flush_logging(timeout=timeout))
    except Exception:
        return False


class ExecStateMixin(ExecLedgerMixin, StatePopulationMixin):
    def _write_backtest_execution_state(self, base_dir, day_date, config=None,
                                        winner=None, state_dir=None,
                                        partial: bool = False,
                                        skip_day: bool = False,
                                        skip_reason: str = "negative_winner_pnl",
                                        signal_extra=None,
                                        no_valid_timeframe: bool = False):
        """Write execution_state_{date}.json for the best run under base_dir.

        ``winner`` may be passed explicitly (single-preset / live-feed runs);
        otherwise the best ACTIVE preset is picked from preset_comparison CSVs.
        ``partial=True`` marks an EARLY write (stable-winner fast path): the
        bridge should react to exits in it but only enter positions from
        complete (final) writes.
        ``skip_day=True`` records a no-trade session (winner had negative
        PnL): the state is written with zero positions and realized_pnl=0
        so the day is visible as skipped. Any positions the previous write
        published as open are still carried (exits must never be abandoned
        because the entry side failed).
        ``no_valid_timeframe=True`` publishes an exits-only state
        (``partial=True``) that blocks new entries while preserving the
        existing ledger so open positions keep exiting. Used when a sweep
        has no rankable timeframe (NO_VALID_TIMEFRAME / partial / invalid).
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

        if no_valid_timeframe:
            return self._state_exits_only(
                state_path, iso_date, winner, signal_extra,
                reason="NO_VALID_TIMEFRAME",
            )

        if winner is None:
            winner = self._best_across_comparisons(base_dir)
        if winner is None:
            # No tradable winner this scan: keep the existing ledger untouched.
            # Positions published as open earlier stay open until an explicit
            # close appears (the option bridge squares them at EOD).
            _log.debug("[flow] exec-state: no winner - ledger untouched")
            print("  [EXEC STATE] No winner -- keeping existing execution state")
            return

        # Decision gate v2 boundary (plan §3 phase 1): a winner that the
        # independent authorization blocked must never open NEW positions -
        # the write degrades to exits-only (partial=True) so carried
        # positions still close by their own rules.  Reporting/ranking is
        # untouched.  With the flag off (or a winner without the annotation,
        # e.g. from a pre-v2 comparison CSV) behavior is unchanged.
        if config is not None and bool(getattr(config, "decision_gate_v2", False)):
            auth_value = winner.get("authorized")
            if auth_value is not None and not _csv_bool(auth_value):
                reasons = str(winner.get("decision_reason_codes", "") or "") or "-"
                _log.debug(
                    "[flow] exec-state: decision gate blocked winner preset=%s "
                    "action=%s reasons=%s - exits-only write",
                    winner.get("preset"), winner.get("decision_action"), reasons,
                )
                print(
                    f"  [DECISION GATE] preset {winner.get('preset')} blocked "
                    f"for new entries ({reasons}) - writing exits-only state"
                )
                partial = True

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
        self._log_state_mismatch(state, winner)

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
        # Audit events are flushed BEFORE the commit so the ledger history
        # cannot lag the file the bridge acts on.
        _flush_logging_before_commit()
        from trading_engine.storage.session import atomic_write_json

        try:
            atomic_write_json(state_path, state, owner_task="exec_state")
        except Exception as exc:  # noqa: BLE001 - fall back to direct write
            _log.error(
                "[flow] exec-state: atomic write failed for %s (%s) - "
                "falling back to direct write",
                state_path, exc,
            )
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

    def _log_state_mismatch(self, state, winner):
        """Report when the stability ranking's closed PnL differs from the
        merged ledger's realized PnL (expected when the phantom/stale
        filters ran). One event per distinct value pair per session.

        Returns True when a STATE_MISMATCH event was emitted.
        """
        ranking = winner.get("total_closed_pnl")
        if ranking is None:
            return False
        try:
            ranking_pnl = round(float(ranking), 2)
        except (TypeError, ValueError):
            return False
        try:
            ledger_pnl = round(float(state.get("realized_pnl", 0.0) or 0.0), 2)
        except (TypeError, ValueError):
            ledger_pnl = 0.0
        if ranking_pnl == ledger_pnl:
            return False
        seen = self.__dict__.setdefault("_state_mismatch_reported", set())
        key = (ranking_pnl, ledger_pnl)
        if key in seen:
            return False
        seen.add(key)
        ledger_event(
            "STATE_MISMATCH",
            preset=str(winner.get("preset", "") or ""),
            ranking_closed_pnl=ranking_pnl,
            ledger_realized_pnl=ledger_pnl,
        )
        return True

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
        _skip_prev = self._load_previous_state(state_path)
        prev_open = (
            [dict(p) for p in (_skip_prev.get("open_positions") or [])
             if isinstance(p, dict)]
            if isinstance(_skip_prev, dict) else []
        )
        prev_closed = (
            [dict(c) for c in (_skip_prev.get("closed_positions") or [])
             if isinstance(c, dict)]
            if isinstance(_skip_prev, dict) else []
        )
        prev_signals = (
            [dict(s) for s in (_skip_prev.get("executed_signals") or [])
             if isinstance(s, dict)]
            if isinstance(_skip_prev, dict) else []
        )
        keep_prev = bool(prev_open or prev_closed or prev_signals)
        state = {
            "executed_signals": prev_signals if keep_prev else [],
            "open_positions": prev_open if keep_prev else [],
            "closed_positions": prev_closed if keep_prev else [],
            "realized_pnl": round(
                float((_skip_prev.get("realized_pnl") or 0.0))
                if keep_prev else 0.0, 2
            ),
            "win_count": int(_skip_prev.get("win_count", 0) or 0) if keep_prev else 0,
            "loss_count": int(_skip_prev.get("loss_count", 0) or 0) if keep_prev else 0,
            "order_count": int(_skip_prev.get("order_count", 0) or 0) if keep_prev else 0,
            # Preserved positions mean exits must keep flowing: block new
            # entries (partial=True) instead of abandoning open trades.
            "partial": bool(partial) or keep_prev,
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
        state["promotion_history"] = (
            [h for h in (_skip_prev.get("promotion_history") or []) if isinstance(h, dict)]
            if isinstance(_skip_prev, dict) else []
        )
        state["write_count"] = (
            self._safe_int(_skip_prev.get("write_count", 0)) + 1
            if isinstance(_skip_prev, dict) else 1
        )
        state["last_written_at"] = self._now().strftime("%Y-%m-%dT%H:%M:%S%z")
        write_ok = False
        try:
            _flush_logging_before_commit()
            from trading_engine.storage.session import atomic_write_json

            atomic_write_json(state_path, state, owner_task="exec_state:skip_day")
            write_ok = True
            print(
                f"  [EXEC STATE] No-trade day {iso_date}: winner preset "
                f"{state['signal_info']['preset']} "
                f"({state['signal_info']['label']}) pnl "
                f"{state['signal_info']['total_pnl']:.2f} skipped "
                f"({state['skip_reason']}), realized_pnl={state['realized_pnl']}"
                + (f", carried={len(prev_open)} open position(s)" if keep_prev else "")
            )
        except Exception as e:
            print(f"  [EXEC STATE] Error writing skip state: {e}")
        if write_ok:
            self._archive_execution_state(state, state_path)
        return

    def _state_exits_only(self, state_path, iso_date, winner, signal_extra,
                          reason="NO_VALID_TIMEFRAME"):
        """Publish an exits-only state that blocks new entries while
        preserving the existing ledger (open positions keep exiting).

        Used when a sweep has NO_VALID_TIMEFRAME or a partial/failed outcome
        and no rankable winner was produced.
        """
        prev = self._load_previous_state(state_path)
        if isinstance(prev, dict):
            state = {
                "executed_signals": [
                    dict(s) for s in (prev.get("executed_signals") or [])
                    if isinstance(s, dict)
                ],
                "open_positions": [
                    dict(p) for p in (prev.get("open_positions") or [])
                    if isinstance(p, dict)
                ],
                "closed_positions": [
                    dict(c) for c in (prev.get("closed_positions") or [])
                    if isinstance(c, dict)
                ],
                "realized_pnl": round(float(prev.get("realized_pnl") or 0.0), 2),
                "win_count": int(prev.get("win_count", 0) or 0),
                "loss_count": int(prev.get("loss_count", 0) or 0),
                "order_count": int(prev.get("order_count", 0) or 0),
                "signal_info": dict(prev.get("signal_info") or {})
                if isinstance(prev.get("signal_info"), dict) else {},
                "promotion_history": [
                    dict(h) for h in (prev.get("promotion_history") or [])
                    if isinstance(h, dict)
                ],
                "write_count": self._safe_int(prev.get("write_count", 0)) + 1,
            }
        else:
            state = {
                "executed_signals": [],
                "open_positions": [],
                "closed_positions": [],
                "realized_pnl": 0.0,
                "win_count": 0,
                "loss_count": 0,
                "order_count": 0,
                "signal_info": {
                    "preset": str(winner.get("preset", "")) if winner else "",
                    "label": str(winner.get("label", "")) if winner else "",
                    "best_tf": str(winner.get("best_tf", "")) if winner else "",
                    "smoothed_score": float(winner.get("smoothed_score", 0) or 0)
                    if winner else 0.0,
                    "profit_factor": float(winner.get("profit_factor", 0) or 0)
                    if winner else 0.0,
                    "total_pnl": float(winner.get("total_pnl", 0) or 0)
                    if winner else 0.0,
                    "size_multiplier": 1.0,
                },
                "promotion_history": [],
                "write_count": 1,
            }
        if isinstance(signal_extra, dict):
            state["signal_info"].update(signal_extra)
        state["partial"] = True
        state["no_valid_timeframe"] = True
        state["sweep_status"] = str(reason or "NO_VALID_TIMEFRAME")
        state["last_written_at"] = self._now().strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            state["signal_info"]["total_pnl"] = round(
                float(state.get("realized_pnl", 0.0) or 0.0), 2
            )
        except (TypeError, ValueError):
            state["signal_info"]["total_pnl"] = 0.0
        try:
            _flush_logging_before_commit()
            from trading_engine.storage.session import atomic_write_json

            atomic_write_json(state_path, state, owner_task="exec_state:exits_only")
            _log.debug(
                "[flow] exec-state: exits-only write | reason=%s open=%d closed=%d",
                reason,
                len(state.get("open_positions") or []),
                len(state.get("closed_positions") or []),
            )
            print(
                f"  [EXEC STATE] {reason}: exits-only state written "
                f"(entries blocked, "
                f"{len(state.get('open_positions') or [])} open position(s) "
                f"preserved for exit management)"
            )
            self._archive_execution_state(state, state_path)
            return state_path
        except Exception as exc:  # noqa: BLE001
            _log.error("[flow] exec-state: exits-only write failed: %s", exc)
            print(f"  [EXEC STATE] Error writing exits-only state: {exc}")
            return None
