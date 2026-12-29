"""Scenario runner: build data, run production code, evaluate expectations."""

from __future__ import annotations

import json
import math
import tempfile
import time
import traceback
from dataclasses import dataclass, field, fields as dataclass_fields
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .anchors import make_anchor, run_optimizer_merge
from .calendar import IST, parse_timeframe, resolve_row_index, to_ist
from .features import FEATURE_COLUMNS, FeaturePack, ensure_pattern_columns, rows_to_frame
from .generator import build_scenario_frame
from .oracles import orb_oracle, pattern_oracle, stage_oracle
from .report import jsonable, write_report
from .spec import Expectation, ScenarioSpec

PATTERN_OUTPUT_COLUMNS = (
    "bullish_pattern",
    "bearish_pattern",
    "bullish_pattern_raw",
    "bearish_pattern_raw",
    "bull_pin_detected",
    "bull_engulfing_detected",
    "bull_big_body_detected",
    "bear_pin_detected",
    "bear_engulfing_detected",
    "bear_big_body_detected",
    "bullish_pattern_rejection_reason",
    "bearish_pattern_rejection_reason",
    "bull_position_cleared",
    "bear_position_cleared",
    "bull_atr_cleared",
    "bear_atr_cleared",
    "ohlc_valid",
    "bullish_pattern_valid",
    "bearish_pattern_valid",
)

ORB_OUTPUT_COLUMNS = (
    "orb_high_raw",
    "orb_low_raw",
    "orb_window_complete",
    "orb_available",
    "orb_high",
    "orb_low",
    "orb_position",
)

DIAGNOSTIC_COMPARE_COLUMNS = (
    "candidate_direction",
    "signal_stage",
    "signal_executable",
    "signal_block_reason",
    "entry_method",
    "proposed_signal",
)


@dataclass
class ExpectationResult:
    predicate: str
    params: Dict[str, Any] = field(default_factory=dict)
    passed: bool = False
    message: str = ""
    actual: Any = None
    expected: Any = None

    def to_dict(self) -> dict:
        return {
            "predicate": self.predicate,
            "params": jsonable(self.params),
            "passed": bool(self.passed),
            "message": self.message,
            "actual": jsonable(self.actual),
            "expected": jsonable(self.expected),
        }


@dataclass
class ScenarioResult:
    scenario: ScenarioSpec
    passed: bool
    expectations: List[ExpectationResult] = field(default_factory=list)
    error: Optional[str] = None
    traceback: Optional[str] = None
    artifacts_dir: Optional[str] = None
    observations: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0

    def explain_failure(self) -> str:
        lines: List[str] = []
        if self.error:
            lines.append(f"ERROR in {self.scenario.id}: {self.error}")
            if self.traceback:
                lines.append(self.traceback)
        for exp in self.expectations:
            if not exp.passed:
                lines.append(
                    f"FAIL {self.scenario.id} [{exp.predicate}] {exp.message} "
                    f"(params={exp.params!r}, actual={exp.actual!r}, expected={exp.expected!r})"
                )
        if not lines and not self.passed:
            lines.append(f"Scenario {self.scenario.id} failed")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        obs = self.observations or {}
        df = obs.get("df")
        df_summary = None
        if isinstance(df, pd.DataFrame):
            df_summary = {
                "rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "tail": jsonable(df.tail(3).to_dict("records")),
            }
        candidates = []
        for cand in obs.get("candidates", []) or []:
            if hasattr(cand, "to_audit_record"):
                candidates.append(jsonable(cand.to_audit_record()))
            elif isinstance(cand, dict):
                candidates.append(jsonable(cand))
        funnel_calls = []
        funnel = obs.get("funnel")
        if funnel is not None and hasattr(funnel, "calls"):
            funnel_calls = list(funnel.calls)
        out = {
            "id": self.scenario.id,
            "description": self.scenario.description,
            "passed": bool(self.passed),
            "error": self.error,
            "duration_ms": round(float(self.duration_ms), 3),
            "covers": list(self.scenario.covers),
            "artifacts_dir": self.artifacts_dir,
            "observations": {
                "df": df_summary,
                "candidates": candidates,
                "audit_records": jsonable(obs.get("audit_records") or obs.get("records") or []),
                "decision_summary": jsonable(obs.get("decision_summary") or {}),
                "shadow_summary": jsonable(obs.get("shadow_summary")),
                "funnel_calls": funnel_calls,
                "source_validation": jsonable(obs.get("source_validation") or {}),
                "output_dir": obs.get("output_dir"),
            },
            "expectations": [e.to_dict() for e in self.expectations],
        }
        return out


class _FunnelRecorder:
    """Minimal ctx.funnel recorder for decision-engine scenarios."""

    def __init__(self) -> None:
        self.calls: List[str] = []
        self.masks: Dict[str, Tuple[pd.Series, pd.Series]] = {}

    def snap(self, name: str, long_mask, short_mask) -> None:
        self.calls.append(str(name))
        self.masks[str(name)] = (long_mask.copy(), short_mask.copy())


class _SimClock:
    def __init__(self, ts: Any) -> None:
        self._ts = to_ist(ts)

    def now(self) -> pd.Timestamp:
        return self._ts


def _is_nan_value(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _values_equal(actual: Any, expected: Any, tol: float = 0.0) -> bool:
    if expected is None:
        return actual is None or _is_nan_value(actual)
    if isinstance(expected, bool) or isinstance(actual, (bool, np.bool_)):
        try:
            return bool(actual) == bool(expected)
        except Exception:
            return False
    if _is_nan_value(expected):
        return _is_nan_value(actual)
    if _is_nan_value(actual):
        return False
    if isinstance(expected, (int, float, np.number)) and not isinstance(expected, (bool, np.bool_)):
        try:
            a = float(actual)
            e = float(expected)
            if math.isnan(a) or math.isnan(e):
                return math.isnan(a) and math.isnan(e)
            if tol > 0:
                return abs(a - e) <= tol
            return a == e or math.isclose(a, e, rel_tol=1e-12, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return str(actual) == str(expected)


def _series_bool_eq(a: Any, b: Any, tol: float = 1e-9) -> bool:
    """Compare scalar/array values with NaN equality and numeric tolerance."""
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y, tol) for x, y in zip(a.tolist(), b.tolist()))
    if isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
        return len(a) == len(b) and all(_values_equal(x, y, tol) for x, y in zip(a, b))
    return _values_equal(a, b, tol)


class ScenarioRunner:
    """Build scenario data, run the chosen production target and assert oracles."""

    def __init__(
        self,
        artifacts_dir: Optional[str | Path] = None,
        *,
        write_artifacts: bool = True,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else None
        self.write_artifacts = bool(write_artifacts)
        self._handlers: Dict[str, Callable[..., ExpectationResult]] = {
            "value_equals": self._p_value_equals,
            "value_approx": self._p_value_approx,
            "value_is_nan": self._p_value_is_nan,
            "value_not_nan": self._p_value_not_nan,
            "column_present": self._p_column_present,
            "column_absent": self._p_column_absent,
            "columns_present": self._p_columns_present,
            "columns_absent": self._p_columns_absent,
            "column_all_true": self._p_column_all_true,
            "column_all_false": self._p_column_all_false,
            "column_any_true": self._p_column_any_true,
            "column_any_false": self._p_column_any_false,
            "row_count": self._p_row_count,
            "orb_available": self._p_orb_available,
            "orb_window_complete_all": self._p_orb_window_complete_all,
            "orb_available_all": self._p_orb_available_all,
            "orb_high_all_nan": self._p_orb_high_all_nan,
            "orb_high_non_nan": self._p_orb_high_non_nan,
            "orb_high_equals_oracle_window_max": self._p_orb_high_equals_oracle,
            "orb_matches_oracle": self._p_orb_matches_oracle,
            "pattern_label_equals": self._p_pattern_label_equals,
            "pattern_raw_equals": self._p_pattern_raw_equals,
            "pattern_flag_equals": self._p_pattern_flag_equals,
            "reason_contains": self._p_reason_contains,
            "pattern_reason_contains": self._p_reason_contains,
            "reason_equals": self._p_reason_equals,
            "pattern_reason_equals": self._p_reason_equals,
            "pattern_matches_oracle": self._p_pattern_matches_oracle,
            "candidate_stage_at": self._p_candidate_stage_at,
            "candidate_executable_at": self._p_candidate_executable_at,
            "candidate_block_contains": self._p_candidate_block_contains,
            "candidate_rejection_contains": self._p_candidate_rejection_contains,
            "candidate_proposed_at": self._p_candidate_proposed_at,
            "candidate_count": self._p_candidate_count,
            "selected_count": self._p_selected_count,
            "not_selected_count": self._p_not_selected_count,
            "executable_count": self._p_executable_count,
            "proposed_signal_count": self._p_proposed_signal_count,
            "all_candidates_non_executable": self._p_all_candidates_non_executable,
            "all_proposed_zero": self._p_all_proposed_zero,
            "funnel_stage_present": self._p_funnel_stage_present,
            "stage_oracle_agreement": self._p_stage_oracle_agreement,
            "eligibility_eligible": self._p_eligibility_eligible,
            "eligibility_reasons_equals": self._p_eligibility_reasons_equals,
            "eligibility_reasons_contains": self._p_eligibility_reasons_contains,
            "audit_records_count": self._p_audit_records_count,
            "audit_field_order": self._p_audit_field_order,
            "audit_record_field_equals": self._p_audit_record_field_equals,
            "audit_candidate_id_equals_make": self._p_audit_candidate_id_equals_make,
            "audit_candidate_ids_unique": self._p_audit_candidate_ids_unique,
            "audit_one_line_per_candidate": self._p_audit_one_line_per_candidate,
            "shadow_summary_matched": self._p_shadow_summary_matched,
            "htf_columns_lagged": self._p_htf_columns_lagged,
            "legacy_signal_unchanged": self._p_legacy_signal_unchanged,
            "prefix_invariance": self._p_prefix_invariance,
            "no_future_leak": self._p_no_future_leak,
        }

    # ------------------------------------------------------------------ runner
    def run(self, spec: ScenarioSpec) -> ScenarioResult:
        started = time.perf_counter()
        run_dir = self._prepare_run_dir(spec)
        obs: Dict[str, Any] = {}
        exp_results: List[ExpectationResult] = []
        error: Optional[str] = None
        tb: Optional[str] = None
        try:
            frame = build_scenario_frame(spec)
            cfg = self._build_config(spec, frame, run_dir, suppress_outputs=False)
            target = self._resolve_target(spec)
            obs = self._execute_target(spec, frame, cfg, run_dir, target)
            obs.setdefault("input_df", frame)
            obs.setdefault("config", cfg)
            obs.setdefault("source_validation", frame.attrs.get("source_validation", {}))
            for exp in spec.expect:
                if exp.predicate in ("prefix_invariance", "no_future_leak"):
                    if exp.predicate == "prefix_invariance":
                        exp_results.append(
                            self._p_prefix_invariance(
                                exp.params, obs, spec, cfg, frame, target
                            )
                        )
                    else:
                        exp_results.append(
                            self._p_no_future_leak(
                                exp.params, obs, spec, cfg, frame, target
                            )
                        )
                    continue
                exp_results.append(self._eval_expectation(exp, obs, spec, cfg, frame))
            passed = all(e.passed for e in exp_results)
        except Exception as exc:  # pragma: no cover - exercised by failure tests
            passed = False
            error = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
        result = ScenarioResult(
            scenario=spec,
            passed=passed,
            expectations=exp_results,
            error=error,
            traceback=tb,
            artifacts_dir=str(run_dir) if run_dir is not None else None,
            observations=obs,
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
        if run_dir is not None and self.write_artifacts:
            self._write_artifacts(spec, result, run_dir)
        return result

    def run_many(self, specs: Iterable[ScenarioSpec]) -> List[ScenarioResult]:
        return [self.run(s) for s in specs]

    # ------------------------------------------------------------- setup helpers
    def _prepare_run_dir(self, spec: ScenarioSpec) -> Optional[Path]:
        needs = bool(self.artifacts_dir is not None or spec.artifacts)
        cfg_text = json.dumps(spec.config, default=str)
        if "{artifacts}" in cfg_text or any(
            k in spec.config for k in ("shadow_output_dir", "candidate_audit_output_dir", "shadow_dir")
        ):
            needs = True
        if self._resolve_target(spec) == "section18_runtime":
            needs = True
        if not needs:
            return None
        if self.artifacts_dir is not None:
            run_dir = self.artifacts_dir / spec.id
            run_dir.mkdir(parents=True, exist_ok=True)
            return run_dir
        return Path(tempfile.mkdtemp(prefix=f"sim_{spec.id}_"))

    def _build_config(
        self,
        spec: ScenarioSpec,
        df: pd.DataFrame,
        run_dir: Optional[Path],
        *,
        suppress_outputs: bool = False,
    ):
        from trading_engine.models import BacktestConfig, TimeFrame

        overrides = dict(spec.config or {})
        symbol = str(overrides.pop("symbol", "NIFTY"))
        start_date = overrides.pop("start_date", None)
        end_date = overrides.pop("end_date", None)
        if df is not None and len(df) and "datetime" in df.columns:
            dts = pd.to_datetime(df["datetime"])
            if start_date is None:
                start_date = str(dts.iloc[0].date())
            if end_date is None:
                end_date = str(dts.iloc[-1].date())
        start_date = str(start_date or "2026-01-05")
        end_date = str(end_date or start_date)
        tf_val = overrides.pop("timeframe", spec.timeframe)
        if isinstance(tf_val, TimeFrame):
            tf_enum = tf_val
        else:
            tf_enum = TimeFrame(str(tf_val))
        cfg = BacktestConfig(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            timeframe=tf_enum,
        )
        known = {f.name for f in dataclass_fields(BacktestConfig)}
        reserved_output = ("shadow_output_dir", "candidate_audit_output_dir", "shadow_dir")
        for key, val in overrides.items():
            if isinstance(val, str) and "{artifacts}" in val:
                if run_dir is not None:
                    val = val.replace("{artifacts}", str(run_dir))
                else:
                    val = val.replace("{artifacts}", "")
            if key in known:
                object.__setattr__(cfg, key, val)
            elif key in reserved_output:
                if suppress_outputs:
                    continue
                object.__setattr__(cfg, key, val)
            else:
                raise ValueError(f"Unknown BacktestConfig key {key!r} in scenario {spec.id}")
        if suppress_outputs:
            for key in reserved_output:
                try:
                    object.__setattr__(cfg, key, None)
                except Exception:
                    pass
        return cfg

    def _resolve_target(self, spec: ScenarioSpec) -> str:
        explicit = (spec.execution or {}).get("target")
        if explicit:
            return str(explicit).strip().lower()
        mode = (spec.mode or "raw").strip().lower()
        preds = {str(e.predicate) for e in spec.expect}
        if mode in ("audit_runtime", "runtime", "section18_runtime"):
            return "section18_runtime"
        if mode in ("pattern", "pattern_detector"):
            return "pattern_detector"
        if mode in ("orb", "feature_availability"):
            return "orb"
        if mode in ("optimizer_merge", "htf"):
            return "optimizer_merge"
        if mode == "feature":
            if spec.execution.get("candidates") or any(
                p.startswith("eligibility") for p in preds
            ):
                return "pattern_eligibility"
            return "decision_engine"
        if any(p.startswith("orb") for p in preds):
            return "orb"
        if any(
            p.startswith("pattern") or p.startswith("reason") or p in (
                "value_equals", "value_is_nan", "value_not_nan"
            )
            for p in preds
        ) and any(c in spec.config for c in (
            "preserve_raw_patterns", "pattern_diagnostics_enabled",
            "pattern_detector_v2_enabled", "min_atr_filter",
            "pattern_position_atr_mult",
        )):
            return "pattern_detector"
        if mode == "pipeline":
            return "ema_strategy"
        if mode == "raw":
            if any(p.startswith("pattern") or p.startswith("reason") for p in preds):
                return "pattern_detector"
            return "frame"
        return "ema_strategy"

    # --------------------------------------------------------------- execution
    def _execute_target(
        self,
        spec: ScenarioSpec,
        frame: pd.DataFrame,
        cfg,
        run_dir: Optional[Path],
        target: str,
    ) -> Dict[str, Any]:
        if target in ("frame", "none", "validate", "generate"):
            source_validation = frame.attrs.get("source_validation", {})
            return {
                "df": frame.copy(),
                "input_df": frame.copy(),
                "source_validation": source_validation,
            }
        if target == "pattern_detector":
            from trading_engine.strategies.pattern_detector import PatternDetector

            df = ensure_pattern_columns(frame.copy(), cfg, spec.timeframe)
            out = PatternDetector.detect(df, cfg)
            return {"df": out, "input_df": df, "oracle_input": out.copy()}
        if target == "orb":
            from trading_engine.indicators.regime import _add_session_features

            out = _add_session_features(frame.copy(), cfg)
            return {"df": out, "input_df": frame.copy()}
        if target == "decision_engine":
            return self._run_decision_engine(spec, frame, cfg)
        if target == "pattern_eligibility":
            return self._run_pattern_eligibility(spec, frame, cfg)
        if target == "optimizer_merge":
            execution = spec.execution or {}
            anchor = make_anchor(
                frame["datetime"],
                values=execution.get("anchor_values"),
                seed=spec.seed,
            )
            secondary_values = execution.get("secondary_values")
            if secondary_values is None:
                secondary_values = {
                    "htf_trend": -1, "htf_slope": -0.25, "htf_strength": 0.4
                }
            secondary = make_anchor(
                frame["datetime"],
                values=secondary_values,
                seed=spec.seed + 1,
            )
            received = run_optimizer_merge(
                frame.copy(),
                anchor,
                secondary,
                config=cfg,
                timeframe=spec.timeframe,
                seed=spec.seed,
            )
            return {
                "df": received,
                "input_df": frame,
                "anchor": anchor,
                "secondary": secondary,
            }
        if target == "section18_runtime":
            return self._run_section18_runtime(spec, frame, cfg, run_dir)
        if target == "ema_strategy":
            from trading_engine.strategies.ema import EMAStrategy
            from trading_engine.strategies.signal_decision_engine import (
                SignalDecisionEngine,
            )

            signals = EMAStrategy().generate_signals(frame.copy(), cfg)
            obs = {"df": signals, "input_df": frame.copy()}
            out_dir = SignalDecisionEngine._output_dir(cfg)
            if out_dir:
                p = Path(out_dir) / "candidate_audit.jsonl"
                if p.exists():
                    obs["audit_records"] = [
                        json.loads(line)
                        for line in p.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                sp = Path(out_dir) / "shadow_summary.json"
                if sp.exists():
                    try:
                        obs["shadow_summary"] = json.loads(sp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            return obs
        raise ValueError(f"Unknown simulator target: {target!r}")

    def _make_decision_ctx(self, spec, frame, cfg, *, record_funnel=True):
        from trading_engine.strategies.sweep_context import SweepContext

        execution = spec.execution or {}
        ctx = SweepContext(
            df=frame.copy(),
            config=cfg,
            tf_name=spec.timeframe,
            fast=int(getattr(cfg, "ema_fast_period", 9) or 9),
            slow=int(getattr(cfg, "ema_slow_period", 15) or 15),
            atr_period=int(getattr(cfg, "atr_period", 14) or 14),
            warmup_bars=0,
            handling="warn_only",
            partial_summary={},
        )
        if record_funnel:
            ctx.funnel = _FunnelRecorder()
        df = ctx.df
        bull_col = (
            "bullish_pattern_raw"
            if "bullish_pattern_raw" in df.columns
            else ("bullish_pattern" if "bullish_pattern" in df.columns else None)
        )
        bear_col = (
            "bearish_pattern_raw"
            if "bearish_pattern_raw" in df.columns
            else ("bearish_pattern" if "bearish_pattern" in df.columns else None)
        )
        if execution.get("raw_pattern_long") is not None:
            ctx.raw_pattern_long = self._mask_from_spec(df, execution["raw_pattern_long"])
        else:
            ctx.raw_pattern_long = (
                df[bull_col].fillna("").astype(str).ne("")
                if bull_col
                else pd.Series(False, index=df.index, dtype=bool)
            )
        if execution.get("raw_pattern_short") is not None:
            ctx.raw_pattern_short = self._mask_from_spec(df, execution["raw_pattern_short"])
        else:
            ctx.raw_pattern_short = (
                df[bear_col].fillna("").astype(str).ne("")
                if bear_col
                else pd.Series(False, index=df.index, dtype=bool)
            )
        raw_methods = execution.get("raw_methods") or {}
        ctx.raw_methods = {
            str(k): self._mask_from_spec(df, v) for k, v in raw_methods.items()
        }
        if "trend_long" in execution:
            ctx.trend_long = self._mask_from_spec(df, execution["trend_long"])
        if "trend_short" in execution:
            ctx.trend_short = self._mask_from_spec(df, execution["trend_short"])
        veto = execution.get("veto_conditions") or {}
        ctx.veto_conditions = {
            str(k): self._mask_from_spec(df, v) for k, v in veto.items()
        }
        for attr in ("chop_max", "win_start", "win_end"):
            if attr in execution:
                setattr(ctx, attr, execution[attr])
        return ctx

    def _run_decision_engine(self, spec, frame, cfg):
        from trading_engine.strategies.signal_decision_engine import (
            SignalDecisionEngine,
        )

        execution = spec.execution or {}
        ctx = self._make_decision_ctx(spec, frame, cfg)
        SignalDecisionEngine.evaluate(ctx)
        if bool(execution.get("finalize", False)):
            SignalDecisionEngine.finalize(ctx)
        obs: Dict[str, Any] = {
            "df": ctx.df,
            "ctx": ctx,
            "candidates": list(ctx.decision_candidates or []),
            "decision_summary": dict(ctx.decision_summary or {}),
            "funnel": ctx.funnel,
            "funnel_calls": list(ctx.funnel.calls) if ctx.funnel is not None else [],
            "input_df": frame.copy(),
        }
        out_dir = SignalDecisionEngine._output_dir(cfg)
        obs["output_dir"] = out_dir or None
        if out_dir:
            p = Path(out_dir) / "candidate_audit.jsonl"
            if p.exists():
                records = [
                    json.loads(line)
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                obs["audit_records"] = records
                obs["records"] = records
            sp = Path(out_dir) / "shadow_summary.json"
            if sp.exists():
                try:
                    obs["shadow_summary"] = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    pass
        if obs.get("shadow_summary") is None:
            obs["shadow_summary"] = ctx.decision_summary.get("shadow_summary")
        return obs

    def _run_pattern_eligibility(self, spec, frame, cfg):
        from trading_engine.strategies.pattern_eligibility import (
            PatternEligibilityEvaluator,
        )

        execution = spec.execution or {}
        ctx = self._make_decision_ctx(spec, frame, cfg, record_funnel=False)
        candidates = self._build_eligibility_candidates(spec, ctx.df, cfg)
        out = PatternEligibilityEvaluator.evaluate(ctx, candidates)
        return {
            "df": ctx.df,
            "ctx": ctx,
            "candidates": list(out or []),
            "input_df": frame.copy(),
        }

    def _build_eligibility_candidates(self, spec, df, cfg):
        from trading_engine.monitoring.candidate_audit import make_candidate_id
        from trading_engine.strategies.signal_decision_engine import EntryCandidate

        execution = spec.execution or {}
        items = list(execution.get("candidates") or [])
        symbol = str(getattr(cfg, "symbol", "NIFTY") or "NIFTY")
        out = []
        if items:
            for n, item in enumerate(items):
                loc = {
                    k: item.get(k)
                    for k in ("at", "at_label", "at_time")
                    if item.get(k) is not None
                }
                if loc:
                    idx = resolve_row_index(df, **loc)
                else:
                    idx = item.get("index", item.get("at", 0))
                    if idx not in df.index:
                        idx = df.index[0]
                direction = int(item.get("direction", 1) or 1)
                method = str(item.get("method", "CANDLE_PATTERN"))
                raw_pat = str(item.get("raw_pattern", "") or "")
                bar_end = (
                    df.at[idx, "datetime"] if "datetime" in df.columns else idx
                )
                cid = item.get("candidate_id") or make_candidate_id(
                    symbol, spec.timeframe, bar_end, direction, method
                )
                cand = EntryCandidate(
                    candidate_id=str(cid),
                    direction=direction,
                    method=method,
                    bar_end=bar_end,
                    index=idx,
                    raw_pattern=raw_pat,
                )
                out.append(cand)
            return out
        # Auto-detect pattern rows when no explicit candidate list was given.
        for direction, col in (
            (1, "bullish_pattern_raw"),
            (1, "bullish_pattern"),
            (-1, "bearish_pattern_raw"),
            (-1, "bearish_pattern"),
        ):
            if col in df.columns:
                inds = df.index[df[col].fillna("").astype(str).ne("")]
                for idx in inds:
                    bar_end = df.at[idx, "datetime"] if "datetime" in df.columns else idx
                    raw_pat = str(df.at[idx, col])
                    method = "CANDLE_PATTERN"
                    cid = make_candidate_id(
                        symbol, spec.timeframe, bar_end, direction, method
                    )
                    out.append(
                        EntryCandidate(
                            candidate_id=cid,
                            direction=direction,
                            method=method,
                            bar_end=bar_end,
                            index=idx,
                            raw_pattern=raw_pat,
                        )
                    )
                if out:
                    return out
        # Fallback: one candidate at requested/default position.
        loc = {
            k: execution.get(k)
            for k in ("at", "at_label", "at_time")
            if execution.get(k) is not None
        }
        idx = resolve_row_index(df, **loc) if loc else df.index[0]
        direction = int(execution.get("direction", 1) or 1)
        method = str(execution.get("method", "CANDLE_PATTERN"))
        raw_pat = str(execution.get("raw_pattern", "") or "")
        bar_end = df.at[idx, "datetime"] if "datetime" in df.columns else idx
        return [
            EntryCandidate(
                candidate_id=make_candidate_id(
                    symbol, spec.timeframe, bar_end, direction, method
                ),
                direction=direction,
                method=method,
                bar_end=bar_end,
                index=idx,
                raw_pattern=raw_pat,
            )
        ]

    def _run_section18_runtime(self, spec, frame, cfg, run_dir):
        from trading_engine.engine.section18_runtime import Section18Runtime

        execution = spec.execution or {}
        if run_dir is None:
            run_dir = Path(tempfile.mkdtemp(prefix=f"sim_{spec.id}_"))
        session_dir = run_dir / "session"
        session_dir.mkdir(parents=True, exist_ok=True)
        now_ts = execution.get("now")
        if now_ts is None:
            if len(frame) and "datetime" in frame.columns:
                now_ts = frame["datetime"].iloc[0]
            else:
                now_ts = "2026-01-05 10:00:00+05:30"
        clock = _SimClock(now_ts)
        runtime = Section18Runtime(cfg, str(session_dir), clock, logger=None)
        events = list(execution.get("events") or [])
        for i, item in enumerate(events):
            ev = dict(item)
            state = str(ev.pop("state", ev.pop("event_state", ""))).upper()
            if not state:
                raise ValueError(f"Runtime event #{i} missing state")
            ev.setdefault("signal_id", f"EE-sim-{spec.id}-{i}")
            ev.setdefault("timeframe", spec.timeframe)
            ev.setdefault("direction", "LONG")
            ev.setdefault("timestamp", str(now_ts))
            ev.setdefault("price", 100.0)
            ev.setdefault("completed_candle", True)
            ev.setdefault("reason", state.lower())
            runtime._record_candidate_audit_event(ev, state)
        if execution.get("flush"):
            runtime.flush_candidate_audit()
        if execution.get("close"):
            runtime.close()
        records = runtime.candidate_audit.read_all() if runtime.candidate_audit else []
        return {
            "df": frame.copy(),
            "input_df": frame.copy(),
            "runtime": runtime,
            "records": records,
            "audit_records": records,
            "output_dir": runtime.out_dir,
        }

    # ------------------------------------------------------------- mask helpers
    @staticmethod
    def _mask_from_spec(df: pd.DataFrame, value: Any) -> pd.Series:
        if value is None:
            return pd.Series(False, index=df.index, dtype=bool)
        if isinstance(value, pd.Series):
            return value.reindex(df.index).fillna(False).astype(bool)
        if isinstance(value, Mapping):
            if "mask" in value:
                inner = value["mask"]
                if isinstance(inner, (list, tuple, pd.Series)):
                    return ScenarioRunner._mask_from_spec(df, inner)
            mask = pd.Series(False, index=df.index, dtype=bool)
            for key, flag in value.items():
                if not bool(flag):
                    continue
                idx = resolve_row_index(df, at=key)
                mask.at[idx] = True
            return mask
        if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
            seq = list(value)
            if len(seq) == len(df) and all(
                isinstance(x, (bool, np.bool_)) for x in seq
            ):
                return pd.Series([bool(x) for x in seq], index=df.index, dtype=bool)
            mask = pd.Series(False, index=df.index, dtype=bool)
            for item in seq:
                try:
                    idx = resolve_row_index(df, at=item)
                    mask.at[idx] = True
                except KeyError:
                    continue
            return mask
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            mask = pd.Series(False, index=df.index, dtype=bool)
            idx = resolve_row_index(df, at=value)
            mask.at[idx] = True
            return mask
        raise TypeError(f"Unsupported mask spec: {value!r}")

    # ------------------------------------------------------------- expectations
    def _eval_expectation(self, exp: Expectation, obs, spec, cfg, frame) -> ExpectationResult:
        handler = self._handlers.get(exp.predicate)
        if handler is None:
            return ExpectationResult(
                predicate=exp.predicate,
                params=dict(exp.params or {}),
                passed=False,
                message=f"Unknown expectation predicate: {exp.predicate!r}",
            )
        try:
            return handler(exp.params or {}, obs, spec, cfg, frame)
        except Exception as exc:
            return ExpectationResult(
                predicate=exp.predicate,
                params=dict(exp.params or {}),
                passed=False,
                message=f"Predicate error: {type(exc).__name__}: {exc}",
            )

    @staticmethod
    def _obs_df(obs: Mapping[str, Any]) -> pd.DataFrame:
        df = obs.get("df")
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Observation 'df' is not a DataFrame")
        return df

    @staticmethod
    def _row_index(df: pd.DataFrame, params: Mapping[str, Any]) -> Any:
        return resolve_row_index(
            df,
            at=params.get("at"),
            at_label=params.get("at_label"),
            at_time=params.get("at_time"),
        )

    @staticmethod
    def _side_column(side: str, kind: str) -> str:
        s = str(side or "bull").strip().lower()
        if s in ("bull", "bullish", "long", "1", "+1"):
            side = "bullish"
        elif s in ("bear", "bearish", "short", "-1"):
            side = "bearish"
        else:
            side = "bullish"
        if kind == "label":
            return f"{side}_pattern"
        if kind == "raw":
            return f"{side}_pattern_raw"
        if kind == "reason":
            return f"{side}_pattern_rejection_reason"
        return f"{side}_{kind}"

    def _make_result(
        self, exp: Expectation, passed: bool, message: str, actual=None, expected=None
    ) -> ExpectationResult:
        return ExpectationResult(
            predicate=exp.predicate,
            params=dict(exp.params or {}),
            passed=bool(passed),
            message=message,
            actual=actual,
            expected=expected,
        )

    @staticmethod
    def _params_expectation_result(
        params: Mapping[str, Any],
        predicate: str,
        passed: bool,
        message: str,
        actual=None,
        expected=None,
    ) -> ExpectationResult:
        return ExpectationResult(
            predicate=predicate,
            params=dict(params or {}),
            passed=bool(passed),
            message=message,
            actual=actual,
            expected=expected,
        )

    def _p_value_equals(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(
                params, "value_equals", False, f"Column {col!r} missing", None, params.get("equals")
            )
        idx = self._row_index(df, params)
        actual = df.at[idx, col]
        expected = params.get("equals", params.get("value"))
        tol = float(params.get("tol", 0.0) or 0.0)
        passed = _values_equal(actual, expected, tol)
        return self._params_expectation_result(
            params,
            "value_equals",
            passed,
            f"{col} at {params.get('at_label') or params.get('at') or idx}: actual={actual!r} expected={expected!r}",
            actual,
            expected,
        )

    def _p_value_approx(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(
                params, "value_approx", False, f"Column {col!r} missing"
            )
        idx = self._row_index(df, params)
        actual = df.at[idx, col]
        expected = params.get("equals", params.get("value"))
        tol = float(params.get("tol", params.get("tolerance", 1e-9)))
        try:
            passed = (
                (_is_nan_value(actual) and _is_nan_value(expected))
                or abs(float(actual) - float(expected)) <= tol
            )
        except (TypeError, ValueError):
            passed = False
        return self._params_expectation_result(
            params,
            "value_approx",
            passed,
            f"{col}: actual={actual!r} expected={expected!r} tol={tol}",
            actual,
            expected,
        )

    def _p_value_is_nan(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        idx = self._row_index(df, params)
        actual = df.at[idx, col] if col in df.columns else None
        passed = _is_nan_value(actual)
        return self._params_expectation_result(
            params, "value_is_nan", passed, f"{col}={actual!r}", actual, "NaN"
        )

    def _p_value_not_nan(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        idx = self._row_index(df, params)
        actual = df.at[idx, col] if col in df.columns else None
        passed = not _is_nan_value(actual)
        return self._params_expectation_result(
            params, "value_not_nan", passed, f"{col}={actual!r}", actual, "not NaN"
        )

    def _p_column_present(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        passed = col in df.columns
        extra = ""
        if not passed:
            extra = f" (actual columns: {list(df.columns)[:10]}...)"
        return self._params_expectation_result(
            params, "column_present", passed, f"column {col!r} present={passed}{extra}", passed, True
        )

    def _p_column_absent(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        passed = col not in df.columns
        return self._params_expectation_result(
            params, "column_absent", passed, f"column {col!r} absent={passed}", passed, True
        )

    def _p_columns_present(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cols = params.get("columns") or params.get("column") or []
        if isinstance(cols, str):
            cols = [cols]
        missing = [c for c in cols if c not in df.columns]
        passed = not missing
        return self._params_expectation_result(
            params, "columns_present", passed, f"missing={missing}", missing, []
        )

    def _p_columns_absent(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cols = params.get("columns") or params.get("column") or []
        if isinstance(cols, str):
            cols = [cols]
        present = [c for c in cols if c in df.columns]
        passed = not present
        return self._params_expectation_result(
            params, "columns_absent", passed, f"unexpected present={present}", present, []
        )

    def _p_column_all_true(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(params, "column_all_true", False, f"missing {col}")
        mask = df[col].fillna(False).astype(bool)
        passed = bool(mask.all())
        return self._params_expectation_result(
            params, "column_all_true", passed, f"{col} all_true={passed} ({int(mask.sum())}/{len(mask)})", passed, True
        )

    def _p_column_all_false(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(params, "column_all_false", False, f"missing {col}")
        mask = df[col].fillna(False).astype(bool)
        passed = not bool(mask.any())
        return self._params_expectation_result(
            params, "column_all_false", passed, f"{col} all_false={passed}", passed, True
        )

    def _p_column_any_true(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(params, "column_any_true", False, f"missing {col}")
        passed = bool(df[col].fillna(False).astype(bool).any())
        return self._params_expectation_result(
            params, "column_any_true", passed, f"{col} any_true={passed}", passed, True
        )

    def _p_column_any_false(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(params, "column_any_false", False, f"missing {col}")
        passed = bool((~df[col].fillna(False).astype(bool)).any())
        return self._params_expectation_result(
            params, "column_any_false", passed, f"{col} any_false={passed}", passed, True
        )

    def _p_row_count(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        actual = int(len(df))
        expected = params.get("equals", params.get("count"))
        passed = actual == int(expected) if expected is not None else True
        if params.get("min") is not None:
            passed = passed and actual >= int(params["min"])
        if params.get("max") is not None:
            passed = passed and actual <= int(params["max"])
        return self._params_expectation_result(
            params, "row_count", passed, f"rows={actual}",
            actual, expected if expected is not None else params,
        )

    # ------------------------------------------------------------------ ORB
    def _p_orb_available(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        if "orb_available" not in df.columns:
            return self._params_expectation_result(params, "orb_available", False, "orb_available missing")
        idx = self._row_index(df, params)
        actual = bool(df.at[idx, "orb_available"])
        expected = bool(params.get("equals", True))
        passed = actual is expected or actual == expected
        return self._params_expectation_result(
            params, "orb_available", passed, f"orb_available={actual} expected={expected}", actual, expected
        )

    def _p_orb_window_complete_all(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = "orb_window_complete"
        if col not in df.columns:
            return self._params_expectation_result(params, "orb_window_complete_all", False, f"{col} missing")
        expected = bool(params.get("equals", True))
        actual = bool(df[col].fillna(False).astype(bool).all())
        passed = actual == expected
        return self._params_expectation_result(
            params, "orb_window_complete_all", passed, f"{col} all={actual}", actual, expected
        )

    def _p_orb_available_all(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = "orb_available"
        if col not in df.columns:
            return self._params_expectation_result(params, "orb_available_all", False, f"{col} missing")
        expected = bool(params.get("equals", False))
        actual = bool(df[col].fillna(False).astype(bool).all()) if len(df) else False
        passed = actual == expected
        return self._params_expectation_result(
            params, "orb_available_all", passed, f"{col} all={actual}", actual, expected
        )

    def _p_orb_high_all_nan(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = "orb_high"
        if col not in df.columns:
            return self._params_expectation_result(params, "orb_high_all_nan", False, f"{col} missing")
        expected = bool(params.get("equals", True))
        actual = bool(df[col].isna().all())
        passed = actual == expected
        return self._params_expectation_result(
            params, "orb_high_all_nan", passed, f"{col} all NaN={actual}", actual, expected
        )

    def _p_orb_high_non_nan(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        if "orb_high" not in df.columns:
            return self._params_expectation_result(params, "orb_high_non_nan", False, "orb_high missing")
        idx = self._row_index(df, params)
        actual = not _is_nan_value(df.at[idx, "orb_high"])
        expected = bool(params.get("equals", True))
        passed = actual == expected
        return self._params_expectation_result(
            params, "orb_high_non_nan", passed, f"orb_high not NaN={actual}", actual, expected
        )

    def _orb_oracle_for(self, df, spec, cfg, obs):
        orb_start = getattr(cfg, "orb_start_time", "09:15")
        orb_end = getattr(cfg, "orb_end_time", "09:30")
        return orb_oracle(
            df,
            timeframe=spec.timeframe,
            orb_start_time=str(orb_start or "09:15"),
            orb_end_time=str(orb_end or "09:30"),
        )

    def _p_orb_high_equals_oracle(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        oracle = self._orb_oracle_for(df, spec, cfg, obs)
        idx = self._row_index(df, params)
        actual = df.at[idx, "orb_high"] if "orb_high" in df.columns else None
        expected = oracle.at[idx, "orb_high"] if idx in oracle.index else None
        passed = (
            not _is_nan_value(expected)
            and not _is_nan_value(actual)
            and _values_equal(actual, expected, tol=float(params.get("tol", 1e-9)))
        )
        return self._params_expectation_result(
            params, "orb_high_equals_oracle_window_max", passed,
            f"orb_high={actual!r} oracle={expected!r}", actual, expected,
        )

    def _p_orb_matches_oracle(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        oracle = self._orb_oracle_for(df, spec, cfg, obs)
        mismatches = []
        for col in ORB_OUTPUT_COLUMNS:
            if col not in df.columns:
                mismatches.append((col, "missing", None))
                continue
            if col not in oracle.columns:
                continue
            a = df[col].reset_index(drop=True)
            e = oracle[col].reset_index(drop=True)
            for i in range(min(len(a), len(e))):
                if not _values_equal(a.iloc[i], e.iloc[i], tol=1e-9):
                    mismatches.append((col, a.iloc[i], e.iloc[i], i))
                    if len(mismatches) >= 5:
                        break
            if len(mismatches) >= 5:
                break
        return self._params_expectation_result(
            params, "orb_matches_oracle", not mismatches,
            f"mismatches={mismatches[:5]}", mismatches, [],
        )

    # --------------------------------------------------------------- patterns
    def _p_pattern_label_equals(self, params, obs, spec, cfg, frame):
        return self._pattern_col_equals(params, obs, "label", "pattern_label_equals")

    def _p_pattern_raw_equals(self, params, obs, spec, cfg, frame):
        return self._pattern_col_equals(params, obs, "raw", "pattern_raw_equals")

    def _pattern_col_equals(self, params, obs, kind, predicate):
        df = self._obs_df(obs)
        col = self._side_column(params.get("side", "bull"), kind)
        if col not in df.columns:
            return self._params_expectation_result(params, predicate, False, f"missing {col}")
        idx = self._row_index(df, params)
        actual = str(df.at[idx, col] or "")
        expected = str(params.get("equals", params.get("value", "")) or "")
        passed = actual == expected
        return self._params_expectation_result(
            params, predicate, passed, f"{col}={actual!r} expected={expected!r}", actual, expected
        )

    def _p_pattern_flag_equals(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        col = params.get("column")
        if col not in df.columns:
            return self._params_expectation_result(params, "pattern_flag_equals", False, f"missing {col}")
        idx = self._row_index(df, params)
        actual = bool(df.at[idx, col])
        expected = bool(params.get("equals", True))
        passed = actual == expected
        return self._params_expectation_result(
            params, "pattern_flag_equals", passed, f"{col}={actual} expected={expected}", actual, expected
        )

    def _reason_value_check(self, params, obs, mode: str):
        df = self._obs_df(obs)
        col = self._side_column(params.get("side", "bull"), "reason")
        if col not in df.columns:
            return self._params_expectation_result(params, "reason", False, f"missing {col}")
        idx = self._row_index(df, params)
        actual = str(df.at[idx, col] or "")
        if mode == "contains":
            values = params.get("values")
            if values is None:
                values = [params.get("value")]
            missing = [v for v in values if str(v) not in actual]
            passed = not missing
            return self._params_expectation_result(
                params, "reason_contains", passed,
                f"{col}={actual!r} missing tokens={missing}", actual, values,
            )
        expected = params.get("equals", params.get("value", ""))
        passed = actual == str(expected or "")
        return self._params_expectation_result(
            params, "reason_equals", passed, f"{col}={actual!r} expected={expected!r}", actual, expected
        )

    def _p_reason_contains(self, params, obs, spec, cfg, frame):
        return self._reason_value_check(params, obs, "contains")

    def _p_reason_equals(self, params, obs, spec, cfg, frame):
        return self._reason_value_check(params, obs, "equals")

    def _p_pattern_matches_oracle(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        expected_df = pattern_oracle(
            df,
            min_atr_filter=float(getattr(cfg, "min_atr_filter", 0.0) or 0.0),
            big_body_multiplier=float(getattr(cfg, "big_body_multiplier", 1.5) or 1.5),
            pattern_position_atr_mult=float(
                getattr(cfg, "pattern_position_atr_mult", 1.5) or 0.0
            ),
            pattern_detector_v2_enabled=bool(
                getattr(cfg, "pattern_detector_v2_enabled", False)
            ),
            engulfing_same_session_only=bool(
                getattr(cfg, "engulfing_same_session_only", True)
            ),
        )
        mismatches = []
        for col in PATTERN_OUTPUT_COLUMNS:
            if col not in df.columns or col not in expected_df.columns:
                continue
            a = df[col].reset_index(drop=True)
            e = expected_df[col].reset_index(drop=True)
            for i in range(min(len(a), len(e))):
                if not _values_equal(a.iloc[i], e.iloc[i], tol=1e-9):
                    mismatches.append((col, i, a.iloc[i], e.iloc[i]))
                    if len(mismatches) >= 5:
                        break
            if len(mismatches) >= 5:
                break
        return self._params_expectation_result(
            params, "pattern_matches_oracle", not mismatches,
            f"mismatches={mismatches[:5]}", mismatches, [],
        )

    # --------------------------------------------------------------- decisions
    @staticmethod
    def _candidate_matches_row(cand, df, params):
        has_loc = any(
            params.get(k) is not None for k in ("at", "at_label", "at_time")
        )
        if has_loc:
            idx = ScenarioRunner._row_index(df, params)
            try:
                if cand.index != idx:
                    return False
            except Exception:
                return False
        if params.get("method") is not None:
            if str(cand.method).upper() != str(params["method"]).upper():
                return False
        if params.get("direction") is not None:
            try:
                if int(cand.direction) != int(params["direction"]):
                    return False
            except Exception:
                return False
        return True

    def _candidate_list(self, obs, df, params):
        ctx = obs.get("ctx")
        candidates = list(obs.get("candidates") or [])
        if not candidates and ctx is not None:
            candidates = list(getattr(ctx, "decision_candidates", []) or [])
        return [
            c for c in candidates if self._candidate_matches_row(c, df, params)
        ]

    def _p_candidate_stage_at(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cands = self._candidate_list(obs, df, params)
        expected = params.get("equals", params.get("stage"))
        if not cands:
            return self._params_expectation_result(
                params, "candidate_stage_at", False, "no matching candidate", [], expected
            )
        actual = [str(c.stage) for c in cands]
        passed = all(a == str(expected) for a in actual)
        return self._params_expectation_result(
            params, "candidate_stage_at", passed,
            f"stages={actual} expected={expected!r}", actual, expected,
        )

    def _p_candidate_executable_at(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cands = self._candidate_list(obs, df, params)
        expected = bool(params.get("equals", True))
        if not cands:
            return self._params_expectation_result(
                params, "candidate_executable_at", False, "no matching candidate", [], expected
            )
        actual = [bool(c.signal_executable) for c in cands]
        passed = all(a == expected for a in actual)
        return self._params_expectation_result(
            params, "candidate_executable_at", passed,
            f"executable={actual} expected={expected}", actual, expected,
        )

    def _p_candidate_block_contains(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cands = self._candidate_list(obs, df, params)
        token = str(params.get("value", params.get("contains", "")))
        if not cands:
            return self._params_expectation_result(
                params, "candidate_block_contains", False, "no matching candidate", [], token
            )
        actual = [str(c.signal_block_reason or "") for c in cands]
        passed = all(token in a for a in actual)
        return self._params_expectation_result(
            params, "candidate_block_contains", passed,
            f"block_reasons={actual} token={token!r}", actual, token,
        )

    def _p_candidate_rejection_contains(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cands = self._candidate_list(obs, df, params)
        token = str(params.get("value", params.get("contains", "")))
        if not cands:
            return self._params_expectation_result(
                params, "candidate_rejection_contains", False, "no matching candidate", [], token
            )
        actual = [list(c.rejection_reasons or []) for c in cands]
        passed = all(token in a for a in actual)
        return self._params_expectation_result(
            params, "candidate_rejection_contains", passed,
            f"reasons={actual} token={token!r}", actual, token,
        )

    def _p_candidate_proposed_at(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        cands = self._candidate_list(obs, df, params)
        expected = int(params.get("equals", params.get("value", 0)))
        if not cands:
            return self._params_expectation_result(
                params, "candidate_proposed_at", False, "no matching candidate", [], expected
            )
        actual = [int(c.proposed_signal or 0) for c in cands]
        passed = all(a == expected for a in actual)
        return self._params_expectation_result(
            params, "candidate_proposed_at", passed,
            f"proposed={actual} expected={expected}", actual, expected,
        )

    def _p_candidate_count(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        ctx = obs.get("ctx")
        all_cands = list(obs.get("candidates") or [])
        if not all_cands and ctx is not None:
            all_cands = list(getattr(ctx, "decision_candidates", []) or [])
        actual = len(all_cands)
        expected = params.get("equals")
        passed = actual == int(expected) if expected is not None else True
        if params.get("min") is not None:
            passed = passed and actual >= int(params["min"])
        if params.get("max") is not None:
            passed = passed and actual <= int(params["max"])
        return self._params_expectation_result(
            params, "candidate_count", passed,
            f"candidate_count={actual}", actual, expected if expected is not None else params,
        )

    def _count_candidates(self, params, obs, field_name, predicate):
        df = self._obs_df(obs)
        ctx = obs.get("ctx")
        all_cands = list(obs.get("candidates") or [])
        if not all_cands and ctx is not None:
            all_cands = list(getattr(ctx, "decision_candidates", []) or [])
        if field_name == "selected":
            actual = sum(1 for c in all_cands if bool(getattr(c, "selected", False)))
        elif field_name == "not_selected":
            actual = sum(1 for c in all_cands if str(c.stage) == "NOT_SELECTED")
        elif field_name == "executable":
            actual = sum(1 for c in all_cands if bool(c.signal_executable))
        elif field_name == "proposed":
            actual = sum(1 for c in all_cands if int(c.proposed_signal or 0) != 0)
        else:
            actual = len(all_cands)
        expected = params.get("equals")
        passed = actual == int(expected) if expected is not None else True
        if params.get("min") is not None:
            passed = passed and actual >= int(params["min"])
        if params.get("max") is not None:
            passed = passed and actual <= int(params["max"])
        return self._params_expectation_result(
            params, predicate, passed, f"{field_name} count={actual}", actual,
            expected if expected is not None else params,
        )

    def _p_selected_count(self, params, obs, spec, cfg, frame):
        return self._count_candidates(params, obs, "selected", "selected_count")

    def _p_not_selected_count(self, params, obs, spec, cfg, frame):
        return self._count_candidates(params, obs, "not_selected", "not_selected_count")

    def _p_executable_count(self, params, obs, spec, cfg, frame):
        return self._count_candidates(params, obs, "executable", "executable_count")

    def _p_proposed_signal_count(self, params, obs, spec, cfg, frame):
        return self._count_candidates(params, obs, "proposed", "proposed_signal_count")

    def _p_all_candidates_non_executable(self, params, obs, spec, cfg, frame):
        ctx = obs.get("ctx")
        cands = list(obs.get("candidates") or [])
        if not cands and ctx is not None:
            cands = list(getattr(ctx, "decision_candidates", []) or [])
        actual = [bool(c.signal_executable) for c in cands]
        derived = not any(actual)
        expected = bool(params.get("equals", True))
        passed = derived == expected and bool(cands)
        return self._params_expectation_result(
            params, "all_candidates_non_executable", passed,
            f"executables={actual}", derived, expected,
        )

    def _p_all_proposed_zero(self, params, obs, spec, cfg, frame):
        ctx = obs.get("ctx")
        cands = list(obs.get("candidates") or [])
        if not cands and ctx is not None:
            cands = list(getattr(ctx, "decision_candidates", []) or [])
        actual = [int(c.proposed_signal or 0) for c in cands]
        derived = all(x == 0 for x in actual)
        expected = bool(params.get("equals", True))
        passed = derived == expected and bool(cands)
        return self._params_expectation_result(
            params, "all_proposed_zero", passed,
            f"proposed={actual}", derived, expected,
        )

    def _p_funnel_stage_present(self, params, obs, spec, cfg, frame):
        funnel = obs.get("funnel")
        stage = str(params.get("stage", params.get("value", "")))
        calls = list(funnel.calls) if funnel is not None else list(obs.get("funnel_calls") or [])
        passed = stage in calls
        return self._params_expectation_result(
            params, "funnel_stage_present", passed,
            f"calls={calls} contains={stage!r}", calls, stage,
        )

    def _p_stage_oracle_agreement(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        ctx = obs.get("ctx")
        cands = list(obs.get("candidates") or [])
        if not cands and ctx is not None:
            cands = list(getattr(ctx, "decision_candidates", []) or [])
        check_exec = bool(params.get("check_executable", True))
        mismatches = []
        for cand in cands:
            if cand.index not in df.index:
                continue
            row = df.loc[cand.index].to_dict()
            expected = stage_oracle(
                row,
                direction=int(cand.direction),
                stage_early_adx_min=float(getattr(cfg, "stage_early_adx_min", 15.0)),
                stage_confirmed_adx_min=float(getattr(cfg, "stage_confirmed_adx_min", 22.0)),
                stage_strong_adx_min=float(getattr(cfg, "stage_strong_adx_min", 25.0)),
                strict_htf_conflict_veto=bool(getattr(cfg, "strict_htf_conflict_veto", True)),
                early_entries_enabled=bool(getattr(cfg, "early_entries_enabled", False)),
                section18_early_entry=bool(getattr(cfg, "section18_early_entry", True)),
            )
            if str(cand.stage) != expected["stage"]:
                mismatches.append(("stage", cand.index, cand.direction, cand.stage, expected["stage"]))
            if check_exec and bool(cand.signal_executable) != bool(expected["executable"]):
                mismatches.append((
                    "executable", cand.index, cand.direction,
                    cand.signal_executable, expected["executable"],
                ))
            if len(mismatches) >= 5:
                break
        return self._params_expectation_result(
            params, "stage_oracle_agreement", not mismatches,
            f"mismatches={mismatches[:5]}", mismatches, [],
        )

    # -------------------------------------------------------------- eligibility
    def _eligibility_candidate(self, obs, params):
        cands = list(obs.get("candidates") or [])
        if not cands:
            raise ValueError("No eligibility candidates in observations")
        if params.get("candidate_id") is not None:
            for c in cands:
                if c.candidate_id == params["candidate_id"]:
                    return c
        if any(params.get(k) is not None for k in ("at", "at_label", "at_time")):
            df = self._obs_df(obs)
            idx = self._row_index(df, params)
            for c in cands:
                if c.index == idx:
                    return c
        pos = int(params.get("candidate_index", params.get("index", 0)) or 0)
        if 0 <= pos < len(cands):
            return cands[pos]
        raise KeyError(f"Eligibility candidate not found: {params}")

    def _p_eligibility_eligible(self, params, obs, spec, cfg, frame):
        cand = self._eligibility_candidate(obs, params)
        actual = bool(cand.pattern_eligible)
        expected = bool(params.get("equals", True))
        passed = actual == expected
        return self._params_expectation_result(
            params, "eligibility_eligible", passed,
            f"pattern_eligible={actual} expected={expected}", actual, expected,
        )

    def _p_eligibility_reasons_equals(self, params, obs, spec, cfg, frame):
        cand = self._eligibility_candidate(obs, params)
        expected = list(params.get("equals", params.get("reasons", [])) or [])
        actual = list(cand.rejection_reasons or [])
        passed = actual == expected
        return self._params_expectation_result(
            params, "eligibility_reasons_equals", passed,
            f"reasons={actual} expected={expected}", actual, expected,
        )

    def _p_eligibility_reasons_contains(self, params, obs, spec, cfg, frame):
        cand = self._eligibility_candidate(obs, params)
        token = str(params.get("value", params.get("contains", "")))
        actual = list(cand.rejection_reasons or [])
        passed = token in actual
        return self._params_expectation_result(
            params, "eligibility_reasons_contains", passed,
            f"reasons={actual} token={token!r}", actual, token,
        )

    # ------------------------------------------------------------------ audit
    def _records(self, obs):
        return list(obs.get("audit_records") or obs.get("records") or [])

    def _p_audit_records_count(self, params, obs, spec, cfg, frame):
        records = self._records(obs)
        actual = len(records)
        expected = params.get("equals", params.get("count"))
        passed = actual == int(expected) if expected is not None else True
        if params.get("min") is not None:
            passed = passed and actual >= int(params["min"])
        if params.get("max") is not None:
            passed = passed and actual <= int(params["max"])
        return self._params_expectation_result(
            params, "audit_records_count", passed,
            f"records={actual} expected={expected if expected is not None else params}",
            actual, expected if expected is not None else params,
        )

    def _p_audit_field_order(self, params, obs, spec, cfg, frame):
        from trading_engine.monitoring.candidate_audit import CANDIDATE_AUDIT_FIELDS

        records = self._records(obs)
        expected = list(params.get("equals") or CANDIDATE_AUDIT_FIELDS)
        if not records:
            return self._params_expectation_result(
                params, "audit_field_order", False, "no audit records", None, expected
            )
        bad = []
        for i, rec in enumerate(records):
            keys = list(rec.keys())
            if keys != expected:
                bad.append((i, keys))
        return self._params_expectation_result(
            params, "audit_field_order", not bad,
            f"field order matches={not bad} bad={bad[:2]}", bad, expected,
        )

    def _p_audit_record_field_equals(self, params, obs, spec, cfg, frame):
        records = self._records(obs)
        idx = int(params.get("record_index", params.get("index", 0)) or 0)
        field_name = params.get("field")
        expected = params.get("equals", params.get("value"))
        if not (0 <= idx < len(records)):
            return self._params_expectation_result(
                params, "audit_record_field_equals", False,
                f"record index {idx} out of range ({len(records)})", None, expected,
            )
        actual = records[idx].get(field_name)
        passed = _values_equal(actual, expected)
        return self._params_expectation_result(
            params, "audit_record_field_equals", passed,
            f"record[{idx}][{field_name!r}]={actual!r} expected={expected!r}", actual, expected,
        )

    def _p_audit_candidate_id_equals_make(self, params, obs, spec, cfg, frame):
        from trading_engine.monitoring.candidate_audit import make_candidate_id

        records = self._records(obs)
        idx = int(params.get("record_index", params.get("index", 0)) or 0)
        if not (0 <= idx < len(records)):
            return self._params_expectation_result(
                params, "audit_candidate_id_equals_make", False,
                f"record index {idx} out of range", None, None,
            )
        rec = records[idx]
        expected = params.get("equals") or make_candidate_id(
            rec.get("instrument"), rec.get("timeframe"), rec.get("bar_end"),
            rec.get("candidate_direction"), rec.get("entry_method"),
        )
        actual = rec.get("candidate_id")
        passed = actual == expected
        return self._params_expectation_result(
            params, "audit_candidate_id_equals_make", passed,
            f"candidate_id={actual!r} expected={expected!r}", actual, expected,
        )

    def _p_audit_candidate_ids_unique(self, params, obs, spec, cfg, frame):
        records = self._records(obs)
        ids = [r.get("candidate_id") for r in records]
        passed = len(ids) == len(set(ids)) and bool(ids)
        return self._params_expectation_result(
            params, "audit_candidate_ids_unique", passed,
            f"ids={ids}", ids, "unique",
        )

    def _p_audit_one_line_per_candidate(self, params, obs, spec, cfg, frame):
        records = self._records(obs)
        ids = [r.get("candidate_id") for r in records]
        passed = bool(records) and len(ids) == len(set(ids))
        return self._params_expectation_result(
            params, "audit_one_line_per_candidate", passed,
            f"records={len(records)} unique_ids={len(set(ids))}", len(records), "unique ids",
        )

    def _p_shadow_summary_matched(self, params, obs, spec, cfg, frame):
        summary = obs.get("shadow_summary") or {}
        if not isinstance(summary, dict):
            return self._params_expectation_result(
                params, "shadow_summary_matched", False, "no shadow summary", None, params.get("equals")
            )
        expected = params.get("equals", params.get("matched", 0))
        actual = summary.get("matched")
        passed = _values_equal(actual, expected)
        return self._params_expectation_result(
            params, "shadow_summary_matched", passed,
            f"matched={actual!r} expected={expected!r}", actual, expected,
        )

    # --------------------------------------------------------------- HTF / diff
    def _p_htf_columns_lagged(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        anchor = obs.get("anchor")
        secondary = obs.get("secondary")
        if not isinstance(anchor, pd.DataFrame):
            return self._params_expectation_result(
                params, "htf_columns_lagged", False, "anchor observation missing"
            )
        lag = int(params.get("lag", getattr(cfg, "htf_lag_bars", 1) or 1))
        cols = [c for c in df.columns if str(c).startswith("htf") or str(c).startswith("htf2")]
        expected_cols = {"htf_trend", "htf_slope", "htf_strength"}
        if isinstance(secondary, pd.DataFrame) and secondary is not None:
            expected_cols |= {"htf2_trend", "htf2_slope", "htf2_strength"}
        missing = expected_cols - set(cols)
        mismatches = []
        if missing:
            mismatches.append(("missing_columns", sorted(missing)))
        for i in range(len(df)):
            for col in sorted(expected_cols & set(cols)):
                if col.startswith("htf2_"):
                    if isinstance(secondary, pd.DataFrame) and col.replace("htf2_", "htf_") in secondary.columns:
                        src = secondary[col.replace("htf2_", "htf_")]
                        src_val = src.iloc[i - lag] if i >= lag else (0 if col.endswith("trend") else 0.0)
                    else:
                        continue
                else:
                    if col not in anchor.columns:
                        continue
                    src_val = anchor[col].iloc[i - lag] if i >= lag else (0 if col.endswith("trend") else 0.0)
                actual = df.iloc[i][col]
                if not _values_equal(actual, src_val, tol=1e-9):
                    mismatches.append((col, i, actual, src_val))
                    if len(mismatches) >= 5:
                        break
            if len(mismatches) >= 5:
                break
        return self._params_expectation_result(
            params, "htf_columns_lagged", not mismatches,
            f"mismatches={mismatches[:5]}", mismatches, [],
        )

    def _p_legacy_signal_unchanged(self, params, obs, spec, cfg, frame):
        df = self._obs_df(obs)
        source = obs.get("input_df")
        if not isinstance(source, pd.DataFrame) or "signal" not in source.columns:
            return self._params_expectation_result(
                params, "legacy_signal_unchanged", False,
                "input_df has no legacy 'signal' column to compare",
            )
        if "signal" not in df.columns:
            return self._params_expectation_result(
                params, "legacy_signal_unchanged", False, "output has no signal column"
            )
        a = source["signal"].reset_index(drop=True)
        b = df["signal"].reset_index(drop=True)
        passed = len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
        return self._params_expectation_result(
            params, "legacy_signal_unchanged", passed,
            f"legacy signal unchanged={passed}", passed, True,
        )

    # --------------------------------------------------------- causality checks
    def _invariance_compare(self, spec, cfg, target, run_dir, params, frame, obs_full):
        full = self._obs_df(obs_full)
        cols = params.get("columns")
        if cols is None:
            if target == "orb":
                cols = ["orb_high", "orb_low", "orb_position", "orb_available"]
            elif target == "pattern_detector":
                cols = list(PATTERN_OUTPUT_COLUMNS)
            elif target == "decision_engine":
                cols = list(DIAGNOSTIC_COMPARE_COLUMNS)
            elif target == "ema_strategy":
                cols = [c for c in (
                    "signal", "entry_price", "stop_loss", "target",
                    "pattern", "signal_reason",
                ) if c in full.columns]
            else:
                cols = [c for c in ("signal", "value", "close") if c in full.columns] or ["close"]
        cols = [c for c in cols if c in full.columns]
        result_holder: Dict[str, Any] = {}
        return full, cols, result_holder

    def _run_variant_for_invariance(self, spec, cfg, target, frame_variant, run_dir, *, corrupt=False):
        cfg_v = self._clone_config_without_outputs(cfg)
        return self._execute_target(spec, frame_variant, cfg_v, None, target)

    @staticmethod
    def _clone_config_without_outputs(cfg):
        from trading_engine.models import BacktestConfig

        kwargs = {}
        for f in dataclass_fields(BacktestConfig):
            if f.name not in ("symbol", "start_date", "end_date", "timeframe"):
                try:
                    kwargs[f.name] = getattr(cfg, f.name)
                except Exception:
                    pass
        out = BacktestConfig(
            symbol=cfg.symbol,
            start_date=cfg.start_date,
            end_date=cfg.end_date,
            timeframe=cfg.timeframe,
            **{k: v for k, v in kwargs.items() if k in {f.name for f in dataclass_fields(BacktestConfig)} - {"symbol", "start_date", "end_date", "timeframe"}},
        )
        for key in ("shadow_output_dir", "candidate_audit_output_dir", "shadow_dir"):
            try:
                object.__setattr__(out, key, None)
            except Exception:
                pass
        return out

    def _compare_variant(self, spec, cfg, target, frame, full_obs, cut, cols, variant_obs, predicate):
        full = self._obs_df(full_obs)
        var = self._obs_df(variant_obs)
        mismatches = []
        n = min(cut, len(full), len(var))
        for col in cols:
            if col not in full.columns or col not in var.columns:
                continue
            for i in range(n):
                a = full.iloc[i][col]
                b = var.iloc[i][col]
                if not _values_equal(a, b, tol=1e-9):
                    mismatches.append((col, i, a, b))
                    if len(mismatches) >= 5:
                        break
            if len(mismatches) >= 5:
                break
        return mismatches

    def _p_prefix_invariance(self, params, obs, spec, cfg, frame, target):
        df_full = self._obs_df(obs)
        cut = int(params.get("cut", max(2, len(frame) // 2)))
        if cut >= len(frame):
            cut = max(1, len(frame) - 1)
        if cut <= 0:
            return self._params_expectation_result(
                params, "prefix_invariance", False, "not enough rows for prefix check"
            )
        cols = params.get("columns")
        if cols is None:
            if target == "orb":
                cols = ["orb_high", "orb_low", "orb_position", "orb_available"]
            elif target == "pattern_detector":
                cols = list(PATTERN_OUTPUT_COLUMNS)
            elif target == "decision_engine":
                cols = list(DIAGNOSTIC_COMPARE_COLUMNS)
            elif target == "ema_strategy":
                cols = [c for c in (
                    "signal", "entry_price", "stop_loss", "target",
                    "pattern", "signal_reason",
                ) if c in df_full.columns]
            else:
                cols = [c for c in ("signal", "close") if c in df_full.columns] or ["close"]
        prefix = frame.iloc[:cut].copy().reset_index(drop=True)
        prefix_obs = self._run_variant_for_invariance(
            spec, cfg, target, prefix, None, corrupt=False
        )
        mismatches = self._compare_variant(
            spec, cfg, target, frame, obs, cut, cols, prefix_obs, "prefix_invariance"
        )
        return self._params_expectation_result(
            params, "prefix_invariance", not mismatches,
            f"cut={cut} mismatches={mismatches[:5]}", mismatches, [],
        )

    def _p_no_future_leak(self, params, obs, spec, cfg, frame, target):
        df_full = self._obs_df(obs)
        cut = int(params.get("cut", max(2, len(frame) // 2)))
        if cut >= len(frame):
            cut = max(1, len(frame) - 1)
        if cut <= 0:
            return self._params_expectation_result(
                params, "no_future_leak", False, "not enough rows for future-leak check"
            )
        cols = params.get("columns")
        if cols is None:
            if target == "orb":
                cols = ["orb_high", "orb_low", "orb_position", "orb_available"]
            elif target == "pattern_detector":
                cols = list(PATTERN_OUTPUT_COLUMNS)
            elif target == "decision_engine":
                cols = list(DIAGNOSTIC_COMPARE_COLUMNS)
            elif target == "ema_strategy":
                cols = [c for c in ("signal", "entry_price", "stop_loss", "target")
                        if c in df_full.columns]
            else:
                cols = [c for c in ("signal", "close") if c in df_full.columns] or ["close"]
        mutated = frame.copy()
        for col in mutated.columns:
            if col == "datetime":
                continue
            if col in ("open", "high", "low", "close", "atr", "ema_fast", "ema_slow",
                       "ema_fast_slope_deg", "ema_slow_slope_deg", "exec_adx",
                       "exec_gap_atr", "htf_trend", "htf2_trend", "regime_dir"):
                try:
                    mutated.loc[mutated.index[cut:], col] = (
                        pd.to_numeric(mutated.loc[mutated.index[cut:], col], errors="coerce")
                        * -3.5 + 777.0
                    )
                except Exception:
                    try:
                        mutated.loc[mutated.index[cut:], col] = 777.0
                    except Exception:
                        pass
            elif col in (
                "bullish_pattern", "bearish_pattern", "bullish_pattern_raw",
                "bearish_pattern_raw", "market_state", "signal_stage",
            ):
                try:
                    mutated.loc[mutated.index[cut:], col] = "CORRUPTED_FUTURE"
                except Exception:
                    pass
        corrupted_obs = self._run_variant_for_invariance(
            spec, cfg, target, mutated, None, corrupt=True
        )
        mismatches = self._compare_variant(
            spec, cfg, target, frame, obs, cut, cols, corrupted_obs, "no_future_leak"
        )
        return self._params_expectation_result(
            params, "no_future_leak", not mismatches,
            f"cut={cut} mismatches={mismatches[:5]}", mismatches, [],
        )

    # --------------------------------------------------------------- artifacts
    def _write_artifacts(self, spec, result: ScenarioResult, run_dir: Path) -> None:
        try:
            (run_dir / "scenario.json").write_text(
                json.dumps(spec.to_dict(), indent=2, default=str), encoding="utf-8"
            )
            obs = result.observations or {}
            df = obs.get("df")
            if isinstance(df, pd.DataFrame) and (self.artifacts_dir is not None or spec.artifacts):
                df.to_csv(run_dir / f"signals_{spec.timeframe}.csv", index=False)
            records = obs.get("audit_records") or obs.get("records") or []
            if records:
                (run_dir / "candidate_audit.jsonl").write_text(
                    "\n".join(json.dumps(jsonable(r)) for r in records) + "\n",
                    encoding="utf-8",
                )
            write_report(result, run_dir)
        except Exception:
            # Artifact writing failure must not mask the scenario result.
            pass
