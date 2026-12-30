"""Sweep-level decision gate integration (change plan §3/§5/§10, flag-gated).

Wires the independent authorization layers into the preset-sweep finalize:

* ``performance_eligibility`` per preset (separate from the legacy ACTIVE
  stability label - plan §3 invariant 5);
* ``qualified_tf`` per winner (separate from the research ``best_tf`` -
  plan §5);
* entry-only risk assessment from the circuit breakers (plan §4);
* one JSON decision event per preset row (plan §10).

All layers are OFF unless their feature flag is set; with every flag off
this mixin is a no-op and the legacy read-only ranking/reporting behavior
is byte-for-byte unchanged.  The annotated columns are persisted into the
preset-comparison CSVs so ``_best_across_comparisons`` (the execution-state
writer's winner source) sees the authorization outcome.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from trading_engine.engine.decision_gate import (
    ACTION_ALLOW,
    ACTION_WAIT,
    Decision,
    authorize,
    build_decision,
    performance_eligibility,
)
from trading_engine.monitoring.decision_events import DecisionEventWriter

_log = logging.getLogger(__name__)

# Columns written into the preset-comparison CSV (reporting only - the
# legacy winner text and ranking are untouched).
ANNOTATION_COLUMNS = (
    "performance_eligibility",
    "eligibility_reasons",
    "qualified_tf",
    "best_available_tf",
    "authorized",
    "decision_action",
    "decision_reason_codes",
    "ranked_winner",
)


def _closed_trades_per_tf(export_dir: str, timeframes: List[str]) -> Dict[str, int]:
    """Closed-trade counts per timeframe from the preset's trades CSVs.

    A closed trade has a non-empty, non-NaN exit_time (the same convention
    the stability engine and the optimizer summary use).
    """
    import os

    out: Dict[str, int] = {}
    for tf in timeframes:
        path = os.path.join(export_dir, f"trades_{tf}.csv")
        if not os.path.isfile(path):
            continue
        try:
            tdf = pd.read_csv(path, comment="#")
        except Exception:
            continue
        if tdf.empty or "exit_time" not in tdf.columns:
            continue
        exit_str = tdf["exit_time"].astype(str).fillna("")
        closed = (
            tdf["exit_time"].notna()
            & (exit_str != "")
            & (exit_str.str.lower() != "nan")
        )
        out[tf] = int(closed.sum())
    return out


class SweepDecisionV2Mixin:
    """Finalize-level authorization annotations (all flag-gated)."""

    # ------------------------------------------------------------------
    # flags
    # ------------------------------------------------------------------
    def _decision_gate_v2(self, config) -> bool:
        return bool(getattr(config, "decision_gate_v2", False))

    def _qualified_tf_v2(self, config) -> bool:
        return bool(getattr(config, "qualified_tf_v2", False))

    # ------------------------------------------------------------------
    # annotation
    # ------------------------------------------------------------------
    def _apply_decision_gate_v2(
        self,
        compare_df: pd.DataFrame,
        config,
        state_dir: str,
        *,
        run_id: Optional[str] = None,
    ) -> None:
        """Annotate the ranked comparison frame with the v2 decision axes.

        Mutates ``compare_df`` in place (adds ANNOTATION_COLUMNS) and emits
        one decision event per row.  A no-op when ``decision_gate_v2`` and
        ``qualified_tf_v2`` are both off.
        """
        if compare_df is None or compare_df.empty:
            return
        gate_on = self._decision_gate_v2(config)
        tf_v2 = self._qualified_tf_v2(config)
        if not gate_on and not tf_v2:
            return

        run_id = run_id or str(getattr(config, "run_id", "") or "run")
        symbol = str(getattr(config, "symbol", "") or "")
        ranked_winner_id = (
            _int_or_none(compare_df.iloc[0].get("preset"))
            if not compare_df.empty else None
        )
        writer = None
        if gate_on:
            from trading_engine.monitoring.decision_events import (
                default_decision_events_path,
            )
            writer = DecisionEventWriter(
                default_decision_events_path(state_dir, run_id), run_id=run_id
            )

        breaker = self._build_breaker(config) if gate_on else None
        breaker_state = self._load_breaker_state(state_dir, config) if gate_on else None

        rows: List[Dict[str, Any]] = []
        for _, row in compare_df.iterrows():
            row_dict = dict(row)
            if gate_on:
                self._annotate_gate_row(
                    row_dict, breaker, breaker_state, config, symbol, run_id,
                    ranked_winner_id,
                )
            if tf_v2:
                self._annotate_qualified_tf(row_dict, config)
            if gate_on:
                decision = row_dict.get("_decision")
                if decision is not None and writer is not None:
                    writer.emit(decision, scan_id=_int_or_none(row_dict.get("scan_id")))
                row_dict.pop("_decision", None)
            rows.append(row_dict)

        annotated = pd.DataFrame(rows)
        for col in ANNOTATION_COLUMNS:
            if col in annotated.columns:
                # object dtype keeps python scalars (bool stays bool) so
                # in-memory consumers (`is False` checks) behave; CSV
                # consumers parse the serialized "True"/"False" strings.
                compare_df[col] = pd.Series(
                    annotated[col].tolist(), index=annotated.index, dtype=object
                )
            else:
                compare_df[col] = None
        # Tuples cannot survive CSV serialization; flatten reason codes.
        for col in ("eligibility_reasons", "decision_reason_codes"):
            if col in compare_df.columns:
                compare_df[col] = compare_df[col].apply(
                    lambda v: "|".join(v) if isinstance(v, (tuple, list)) else v
                )
        if gate_on:
            self._save_breaker_state(state_dir, breaker_state)

    def _annotate_gate_row(
        self,
        row: Dict[str, Any],
        breaker,
        breaker_state,
        config,
        symbol: str,
        run_id: str,
        ranked_winner_id: Optional[int],
    ) -> None:
        metrics = {
            "closed_trades": row.get("closed_trades", 0),
            "pf_20": row.get("pf_20", row.get("profit_factor", 0)),
            "expectancy_20": row.get("expectancy_20", 0),
            "loss_streak": row.get("loss_streak", 0),
        }
        eligibility, elig_reasons = performance_eligibility(
            metrics,
            min_closed_trades=int(
                getattr(config, "performance_min_closed_trades", 20) or 20
            ),
            min_profit_factor=float(
                getattr(config, "performance_min_profit_factor", 1.0) or 1.0
            ),
            min_expectancy=float(
                getattr(config, "performance_min_expectancy", 0.0) or 0.0
            ),
            max_loss_streak=int(
                getattr(config, "performance_max_loss_streak", 5) or 5
            ),
            stability_status=row.get("status"),
        )
        risk = self._assess_risk(breaker, breaker_state, row, config)
        freshness = self._assess_freshness(row)

        signal_stage = str(row.get("signal_stage", "") or "")
        if not signal_stage:
            # Sweep level has no per-bar stage; the preset's ranked candidacy
            # counts as a CONFIRMED candidate only when it produced signals
            # today, else DETECTED (the per-bar SignalDecisionEngine remains
            # the authoritative stage source at entry time).
            signal_stage = (
                "CONFIRMED"
                if int(_num(row.get("total_signals", 0))) > 0
                else "DETECTED"
            )

        action, reasons = authorize(
            signal_stage,
            str(row.get("status", "") or ""),
            eligibility,
            risk,
            freshness=freshness,
        )
        decision: Decision = build_decision(
            run_id=run_id,
            symbol=symbol,
            candle_close_ts=str(self._now() if hasattr(self, "_now") else ""),
            preset_id=_int_or_none(row.get("preset")),
            timeframe=str(row.get("best_tf", "") or "") or None,
            signal_id=None,
            side=None,
            signal_stage=signal_stage,
            ranked_winner_id=ranked_winner_id,
            stability_status=str(row.get("status", "") or ""),
            performance_eligibility_result=eligibility,
            risk_approved=risk.ok,
            action=action,
            reason_codes=reasons,
        )
        row["performance_eligibility"] = eligibility.value
        row["eligibility_reasons"] = tuple(elig_reasons)
        row["authorized"] = action == ACTION_ALLOW
        row["decision_action"] = action
        row["decision_reason_codes"] = tuple(reasons)
        row["ranked_winner"] = (
            ranked_winner_id is not None
            and _int_or_none(row.get("preset")) == ranked_winner_id
        )
        row["_decision"] = decision

    def _annotate_qualified_tf(self, row: Dict[str, Any], config) -> None:
        """Separate the research ``best_tf`` from the qualified TF (plan §5).

        The winner's own trades CSVs supply per-TF closed counts; a
        ``best_tf`` below the evidence floor yields ``qualified_tf=None``
        (WAIT) while ``best_available_tf`` preserves the research answer.
        """
        best_tf = str(row.get("best_tf", "") or "")
        row["best_available_tf"] = best_tf
        row["qualified_tf"] = None
        export_dir = str(row.get("export_dir", "") or "")
        if not export_dir or not best_tf:
            return
        floor = int(getattr(config, "performance_min_closed_trades", 20) or 20)
        counts = _closed_trades_per_tf(
            export_dir, _candidate_timeframes(row)
        )
        closed = counts.get(best_tf, 0)
        if closed >= floor:
            row["qualified_tf"] = best_tf
        else:
            _log.debug(
                "[decision-v2] preset=%s best_tf=%s closed=%d < floor=%d "
                "-> qualified_tf=None (WAIT)",
                row.get("preset"), best_tf, closed, floor,
            )
        if self._decision_gate_v2(config):
            # Reflect the TF verdict in the gate outcome: a None qualified TF
            # must never auto-authorize (plan §5: "if none qualify, WAIT").
            if row.get("qualified_tf") is None and row.get("decision_action") == ACTION_ALLOW:
                row["decision_action"] = ACTION_WAIT
                row["authorized"] = False
                codes = list(row.get("decision_reason_codes") or ())
                if "QUALIFIED_TF_NONE" not in codes:
                    codes.append("QUALIFIED_TF_NONE")
                row["decision_reason_codes"] = tuple(codes)

    # ------------------------------------------------------------------
    # risk / freshness
    # ------------------------------------------------------------------
    def _build_breaker(self, config):
        from trading_engine.risk.entry_breakers import EntryCircuitBreaker

        capital = float(getattr(config, "initial_capital", 100000.0) or 100000.0)
        return EntryCircuitBreaker(
            daily_loss_limit_rupees=capital
            * float(getattr(config, "daily_loss_limit_pct", 1.0) or 1.0)
            / 100.0,
            max_consecutive_losses=int(
                getattr(config, "breaker_max_consecutive_losses", 3) or 3
            ),
            cooldown_minutes=int(
                getattr(config, "breaker_cooldown_minutes", 15) or 15
            ),
            max_positions=int(
                getattr(config, "breaker_max_positions", 5) or 5
            ),
            min_seconds_between_entries=float(
                getattr(config, "breaker_min_seconds_between_entries", 5.0) or 5.0
            ),
        )

    def _breaker_state_path(self, state_dir: str) -> str:
        import os
        return os.path.join(str(state_dir), "entry_breakers.json")

    def _load_breaker_state(self, state_dir: str, config):
        from trading_engine.risk.entry_breakers import load_breaker_state

        return load_breaker_state(self._breaker_state_path(state_dir))

    def _save_breaker_state(self, state_dir: str, state) -> None:
        from trading_engine.risk.entry_breakers import save_breaker_state

        save_breaker_state(self._breaker_state_path(state_dir), state)

    def _assess_risk(self, breaker, breaker_state, row, config):
        open_positions = int(_num(row.get("open_positions", 0)))
        open_unrealized = float(_num(row.get("open_unrealized_pnl", 0.0)))
        worst_case_open = min(open_unrealized, 0.0)
        # The breaker state's realized-day PnL is maintained by the order
        # reconciliation flow; here we only READ it plus the row's open
        # exposure to decide whether a NEW entry may proceed.
        now_ts = None
        if hasattr(self, "_now"):
            now_ts = self._now().isoformat()
        return breaker.evaluate_entry(
            breaker_state,
            open_positions=open_positions,
            worst_case_open_pnl=worst_case_open,
            now_ts=now_ts,
        )

    def _assess_freshness(self, row):
        from trading_engine.engine.decision_gate import FreshnessAssessment

        best_tf = str(row.get("best_tf", "") or "")
        if not best_tf:
            return FreshnessAssessment(ok=False, reasons=("NO_BEST_TF",))
        return FreshnessAssessment(ok=True, reasons=())


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int_or_none(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _candidate_timeframes(row: Dict[str, Any]) -> List[str]:
    """Timeframes to check for the winner's qualified-TF evaluation."""
    from trading_engine.models import TimeFrame

    best = str(row.get("best_tf", "") or "")
    tfs = [t.value for t in TimeFrame.optimizer_set()]
    if best and best not in tfs:
        tfs.insert(0, best)
    return tfs


__all__ = [
    "ANNOTATION_COLUMNS",
    "SweepDecisionV2Mixin",
    "_closed_trades_per_tf",
]
