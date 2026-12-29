"""Built-in simulator scenarios and programmatic grids."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .spec import ScenarioSpec, load_scenarios


def scenarios_dir() -> Path:
    return Path(__file__).resolve().parent / "scenarios"


def load_yaml_scenarios() -> List[ScenarioSpec]:
    out: List[ScenarioSpec] = []
    folder = scenarios_dir()
    if not folder.exists():
        return out
    for path in sorted(folder.glob("*.yaml")) + sorted(folder.glob("*.yml")):
        out.extend(load_scenarios(path))
    return out


def _feature_row(ts: str, adx: float, htf: int, htf2: int,
                 market_state: str, regime_dir: int = 1,
                 regime_valid: bool = True) -> dict:
    return {
        "datetime": f"2026-01-05 {ts}:00+05:30",
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "atr": 1.0,
        "ema_fast": 105.0,
        "ema_slow": 100.0,
        "exec_adx": float(adx),
        "htf_trend": int(htf),
        "htf2_trend": int(htf2),
        "regime_dir": int(regime_dir),
        "regime_valid": bool(regime_valid),
        "market_state": market_state,
        "bullish_pattern_raw": "Bullish Pin Bar",
        "bearish_pattern_raw": "",
    }


def decision_stage_grid() -> ScenarioSpec:
    """Programmatic stage-classification grid checked against stage_oracle."""
    rows = []
    minute = 0
    for adx in (17.0, 23.0, 26.0):
        for htf in (-1, 0, 1):
            for htf2 in (0, 1):
                for market_state in (
                    "STRONG_UPTREND", "SIDEWAYS", "TRANSITION"
                ):
                    ts = f"10:{minute:02d}"
                    if minute >= 60:
                        hh = 10 + minute // 60
                        ts = f"{hh:02d}:{minute % 60:02d}"
                    rows.append(
                        _feature_row(ts, adx, htf, htf2, market_state)
                    )
                    minute += 1
    return ScenarioSpec.from_dict({
        "id": "decision_stage_grid_oracle",
        "description": "Programmatic ADX/HTF/market-state grid checked against stage_oracle",
        "mode": "feature",
        "execution": {"target": "decision_engine"},
        "config": {
            "signal_decision_engine_enabled": True,
            "early_entries_enabled": False,
            "strict_htf_conflict_veto": True,
        },
        "rows": rows,
        "expect": [
            {"predicate": "candidate_count", "equals": len(rows)},
            {"predicate": "stage_oracle_agreement", "check_executable": True},
        ],
        "covers": ["decision.stage.grid", "decision.oracle.agreement"],
    })


def eligibility_boundary_grid() -> ScenarioSpec:
    """Programmatic pass/fail boundary sweep for pin/body/extension thresholds."""
    rows = [
        # (open, high, low, close, atr, ema_fast, ema_slow)
        (100.0, 103.0, 99.0, 102.0, 1.0, 99.0, 99.0),     # big body good-ish
        (100.0, 101.0, 98.0, 100.5, 1.0, 99.0, 99.0),     # good pin
        (100.0, 100.3, 99.8, 100.2, 1.0, 99.0, 99.0),     # body_atr low
    ]
    return ScenarioSpec.from_dict({
        "id": "eligibility_boundary_grid",
        "description": "Eligibility thresholds evaluated cleanly under master flag",
        "mode": "feature",
        "execution": {
            "target": "pattern_eligibility",
            "candidates": [
                {"at": 0, "direction": 1, "method": "CANDLE_PATTERN",
                 "raw_pattern": "Bullish Big Body"},
                {"at": 1, "direction": 1, "method": "CANDLE_PATTERN",
                 "raw_pattern": "Bullish Pin Bar"},
                {"at": 2, "direction": 1, "method": "CANDLE_PATTERN",
                 "raw_pattern": "Bullish Big Body"},
            ],
        },
        "config": {
            "pattern_quality_filters_enabled": True,
            "big_body_close_location_enabled": True,
            "big_body_body_atr_min": 0.5,
            "pin_bar_quality_enabled": True,
            "pin_bar_wick_quality_enabled": True,
            "min_range_atr_mult": 0.2,
        },
        "rows": [
            {
                "datetime": f"2026-01-05 10:0{i}:00+05:30",
                "open": o, "high": h, "low": l, "close": c,
                "atr": atr, "ema_fast": ef, "ema_slow": es,
                "bullish_pattern_raw": "",
                "bearish_pattern_raw": "",
            }
            for i, (o, h, l, c, atr, ef, es) in enumerate(rows)
        ],
        "expect": [
            {"predicate": "eligibility_eligible", "candidate_index": 0, "equals": True},
            {"predicate": "eligibility_eligible", "candidate_index": 1, "equals": True},
            {"predicate": "eligibility_eligible", "candidate_index": 2, "equals": False},
            {"predicate": "eligibility_reasons_contains", "candidate_index": 2,
             "value": "BIG_BODY_BODY_ATR"},
        ],
        "covers": ["eligibility.boundary_grid"],
    })


def iter_scenarios(include_grid: bool = True) -> List[ScenarioSpec]:
    """Return all YAML scenarios plus programmatic grids (list of specs)."""
    specs = load_yaml_scenarios()
    if include_grid:
        specs.extend([decision_stage_grid(), eligibility_boundary_grid()])
    # Ensure IDs stay unique and deterministic.
    seen = set()
    out = []
    for s in specs:
        if s.id in seen:
            raise ValueError(f"Duplicate simulator scenario id: {s.id}")
        seen.add(s.id)
        out.append(s)
    return out


def get_scenario(scenario_id: str, include_grid: bool = True) -> Optional[ScenarioSpec]:
    for spec in iter_scenarios(include_grid=include_grid):
        if spec.id == scenario_id:
            return spec
    return None


def scenarios_by_id(include_grid: bool = True) -> Dict[str, ScenarioSpec]:
    return {s.id: s for s in iter_scenarios(include_grid=include_grid)}
