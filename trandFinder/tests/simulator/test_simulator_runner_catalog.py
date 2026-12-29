"""Simulator runner, report and catalog end-to-end tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from trading_engine.simulator.catalog import (
    iter_scenarios,
    scenarios_by_id,
)
from trading_engine.simulator.runner import ScenarioRunner
from trading_engine.simulator.spec import ScenarioSpec


def _orb_spec(**overrides) -> ScenarioSpec:
    data = {
        "id": "runner_orb_smoke",
        "timeframe": "1min",
        "mode": "raw",
        "sessions": [{"date": "2026-01-05", "open_label": "09:15", "bars": 26}],
        "segments": [{"type": "linear", "slope": 0.2, "volatility": 0.0}],
        "execution": {"target": "orb"},
        "config": {"orb_asof_enabled": True},
        "expect": [
            {"predicate": "orb_available", "at_label": "09:20", "equals": False},
            {"predicate": "orb_available", "at_label": "09:30", "equals": True},
            {"predicate": "orb_matches_oracle"},
            {"predicate": "prefix_invariance", "cut": 18},
            {"predicate": "no_future_leak", "cut": 18},
        ],
    }
    data.update(overrides)
    return ScenarioSpec.from_dict(data)


def test_runner_passes_and_writes_artifacts(tmp_path) -> None:
    spec = _orb_spec(id="runner_artifacts", artifacts=["signals"])
    runner = ScenarioRunner(artifacts_dir=tmp_path)
    result = runner.run(spec)
    assert result.passed, result.explain_failure()
    assert result.artifacts_dir is not None
    run_dir = Path(result.artifacts_dir)
    assert run_dir == tmp_path / "runner_artifacts"
    for name in ("report.json", "report.md", "scenario.json", "signals_1min.csv"):
        assert (run_dir / name).exists(), name
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["id"] == "runner_artifacts"
    assert report["passed"] is True
    assert report["observations"]["df"]["rows"] == 26
    assert isinstance(result.observations["df"], pd.DataFrame)


def test_runner_failure_reporting_and_errors() -> None:
    spec = _orb_spec(
        id="runner_fail",
        expect=[
            {"predicate": "orb_available", "at_label": "09:20", "equals": True},
            {"predicate": "unknown_predicate"},
        ],
    )
    result = ScenarioRunner(write_artifacts=False).run(spec)
    assert result.passed is False
    assert len(result.expectations) == 2
    assert result.expectations[0].passed is False
    assert "orb_available" in result.explain_failure()
    assert "Unknown expectation predicate" in result.expectations[1].message

    bad_cfg = _orb_spec(id="runner_bad_cfg", config={"not_a_real_key": 1})
    res2 = ScenarioRunner(write_artifacts=False).run(bad_cfg)
    assert res2.passed is False
    assert res2.error and "Unknown BacktestConfig key" in res2.error
    assert "ERROR in runner_bad_cfg" in res2.explain_failure()


def test_runner_historical_hybrid_source_integration(tmp_path) -> None:
    spec = ScenarioSpec.from_dict({
        "id": "runner_hybrid",
        "source": {
            "mode": "hybrid",
            "fixture": "warmup_1m.csv",
            "start": "2026-12-18",
            "end": "2026-12-18",
            "max_rows": 20,
            "synthetic_tail": {
                "sessions": 1,
                "bars": 10,
                "segments": [{"type": "linear", "slope": 0.5, "volatility": 0.0}],
            },
        },
        "execution": {"target": "frame"},
        "expect": [
            {"predicate": "row_count", "equals": 30},
            {"predicate": "value_not_nan", "column": "close", "at": 29},
        ],
    })
    result = ScenarioRunner(write_artifacts=False).run(spec)
    assert result.passed, result.explain_failure()
    assert len(result.observations["df"]) == 30


def test_catalog_scenarios_unique_and_all_pass() -> None:
    specs = iter_scenarios(include_grid=True)
    ids = [s.id for s in specs]
    assert len(ids) == len(set(ids))
    assert len(specs) >= 35
    by_id = scenarios_by_id(include_grid=True)
    assert "decision_stage_grid_oracle" in by_id
    assert "orb_1m_blind_then_visible" in by_id
    assert "full_session_shadow_audit" in by_id
    assert "historical_hybrid_warmup_tail" in by_id

    runner = ScenarioRunner(write_artifacts=False)
    failed = []
    covers = set()
    for spec in specs:
        covers.update(spec.covers)
        result = runner.run(spec)
        if not result.passed:
            failed.append(result.explain_failure())
    assert not failed, "\n".join(failed)

    # Required scenario families/tags are represented in the catalog.
    for tag in (
        "pattern.multi_reason",
        "pattern.ohlc.invalid",
        "orb.asof.1m",
        "orb.gap.incomplete",
        "htf.lag.columns",
        "decision.stage.matrix",
        "decision.hard_veto.chop",
        "decision.arbitration",
        "decision.not_selected",
        "eligibility.pin.wick",
        "eligibility.master.off",
        "audit.runtime.lifecycle",
        "audit.provisional.never_executes",
        "pipeline.shadow",
        "historical.hybrid",
    ):
        assert tag in covers, tag
