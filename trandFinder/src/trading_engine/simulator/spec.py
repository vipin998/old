"""Scenario dataclasses and YAML/JSON loaders for the simulator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml


def _filter_dataclass_fields(cls, data: dict) -> dict:
    allowed = {f.name for f in fields(cls)}
    out = {}
    unknown = []
    for key, value in data.items():
        if key in allowed:
            out[key] = value
        else:
            unknown.append(key)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} field(s): {unknown}")
    return out


@dataclass
class SessionSpec:
    """One or more trading sessions/slices used to generate labels."""

    date: Optional[str] = None
    dates: Optional[List[str]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    skip_weekends: bool = True
    session_open: str = "09:15"
    close_label: str = "15:30"
    open_label: Optional[str] = None
    bars: Optional[int] = None
    labels: Optional[List[str]] = None
    gap_labels: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "SessionSpec":
        return cls(**_filter_dataclass_fields(cls, dict(data or {})))


@dataclass
class SegmentSpec:
    """One path segment in a synthetic candle series."""

    kind: str = "linear"
    bars: Optional[int] = None
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "SegmentSpec":
        raw = dict(data or {})
        kind = raw.pop("type", raw.pop("kind", "linear"))
        bars = raw.pop("bars", None)
        # Allow either nested params or flattened parameters.
        nested = raw.pop("params", None)
        params = dict(raw)
        if nested:
            params.update(nested)
        return cls(kind=str(kind), bars=bars, params=params)


@dataclass
class InjectionSpec:
    """A deliberate fault/override applied to generated/source rows."""

    kind: str
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "InjectionSpec":
        raw = dict(data or {})
        kind = raw.pop("type", raw.pop("kind", None))
        if not kind:
            raise ValueError(f"Injection missing type/kind: {data!r}")
        nested = raw.pop("params", None)
        params = dict(raw)
        if nested:
            params.update(nested)
        return cls(kind=str(kind), params=params)


@dataclass
class DataSourceSpec:
    """Data source specification: synthetic, historical or hybrid."""

    mode: str = "synthetic"
    path: Optional[str] = None
    fixture: Optional[str] = None
    frame: Any = None  # direct DataFrame for programmatic use
    columns: Optional[Dict[str, str]] = None
    start: Optional[str] = None
    end: Optional[str] = None
    sessions: Optional[List[str]] = None
    label_mode: str = "as_is"
    validate_ohlc: bool = True
    dedupe: bool = False
    resample: Optional[str] = None
    max_rows: Optional[int] = None
    synthetic_tail: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: dict) -> "DataSourceSpec":
        return cls(**_filter_dataclass_fields(cls, dict(data or {})))


@dataclass
class Expectation:
    """One assertion evaluated by the scenario runner."""

    predicate: str
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "Expectation":
        if not isinstance(data, dict) or "predicate" not in data:
            raise ValueError(f"Expectation must be a dict with 'predicate': {data!r}")
        raw = dict(data)
        predicate = raw.pop("predicate")
        nested = raw.pop("params", None)
        params = dict(raw)
        if nested:
            params.update(nested)
        return cls(predicate=str(predicate), params=params)


@dataclass
class ScenarioSpec:
    """Declarative scenario description consumed by ScenarioRunner."""

    id: str
    description: str = ""
    seed: int = 7
    timeframe: str = "1min"
    mode: str = "raw"  # raw | feature | pipeline | audit_runtime | ...
    sessions: List[SessionSpec] = field(default_factory=list)
    source: DataSourceSpec = field(default_factory=DataSourceSpec)
    segments: List[SegmentSpec] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    injections: List[InjectionSpec] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    execution: Dict[str, Any] = field(default_factory=dict)
    expect: List[Expectation] = field(default_factory=list)
    covers: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "ScenarioSpec":
        raw = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = [k for k in raw if k not in known]
        if unknown:
            raise ValueError(f"Unknown ScenarioSpec field(s): {unknown}")
        if "id" not in raw:
            raise ValueError("ScenarioSpec requires 'id'")
        sessions = [
            s if isinstance(s, SessionSpec) else SessionSpec.from_dict(s)
            for s in (raw.pop("sessions", []) or [])
        ]
        source_raw = raw.pop("source", None)
        source = (
            source_raw
            if isinstance(source_raw, DataSourceSpec)
            else DataSourceSpec.from_dict(source_raw or {})
        )
        segments = [
            s if isinstance(s, SegmentSpec) else SegmentSpec.from_dict(s)
            for s in (raw.pop("segments", []) or [])
        ]
        injections = [
            i if isinstance(i, InjectionSpec) else InjectionSpec.from_dict(i)
            for i in (raw.pop("injections", []) or [])
        ]
        expect = [
            e if isinstance(e, Expectation) else Expectation.from_dict(e)
            for e in (raw.pop("expect", []) or [])
        ]
        return cls(
            sessions=sessions,
            source=source,
            segments=segments,
            injections=injections,
            expect=expect,
            **raw,
        )

    def to_dict(self) -> dict:
        def _seg(s: SegmentSpec) -> dict:
            return {"type": s.kind, "bars": s.bars, **dict(s.params)}

        def _inj(i: InjectionSpec) -> dict:
            return {"type": i.kind, **dict(i.params)}

        def _exp(e: Expectation) -> dict:
            return {"predicate": e.predicate, **dict(e.params)}

        def _source(s: DataSourceSpec) -> dict:
            out = {}
            for f in fields(DataSourceSpec):
                if f.name == "frame":
                    continue
                val = getattr(s, f.name)
                if val is not None and val != {} and val != []:
                    out[f.name] = val
            return out

        sessions = []
        for s in self.sessions:
            d = {}
            for f in fields(SessionSpec):
                val = getattr(s, f.name)
                if val is not None and val != [] and val is not False:
                    d[f.name] = val
                elif f.name == "skip_weekends":
                    d[f.name] = val
            sessions.append(d)
        return {
            "id": self.id,
            "description": self.description,
            "seed": self.seed,
            "timeframe": self.timeframe,
            "mode": self.mode,
            "sessions": sessions,
            "source": _source(self.source),
            "segments": [_seg(s) for s in self.segments],
            "rows": self.rows,
            "injections": [_inj(i) for i in self.injections],
            "config": self.config,
            "execution": self.execution,
            "expect": [_exp(e) for e in self.expect],
            "covers": self.covers,
            "artifacts": self.artifacts,
            "metadata": self.metadata,
        }

    @classmethod
    def from_yaml(cls, text: str) -> List["ScenarioSpec"]:
        data = yaml.safe_load(text)
        return _specs_from_loaded(data)

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> List["ScenarioSpec"]:
        p = Path(path)
        return cls.from_yaml(p.read_text(encoding="utf-8"))

    @classmethod
    def from_json(cls, text: str) -> List["ScenarioSpec"]:
        data = json.loads(text)
        return _specs_from_loaded(data)


def _specs_from_loaded(data: Any) -> List[ScenarioSpec]:
    if data is None:
        return []
    if isinstance(data, dict):
        # Either a single scenario or {"scenarios": [...]}
        if "scenarios" in data and isinstance(data["scenarios"], list):
            data = data["scenarios"]
        else:
            data = [data]
    if not isinstance(data, list):
        raise ValueError("Scenario YAML/JSON root must be a mapping or list")
    return [ScenarioSpec.from_dict(item) for item in data]


def load_scenarios(path: str | Path) -> List[ScenarioSpec]:
    """Load scenarios from a YAML/JSON file (single or list)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return ScenarioSpec.from_json(text)
    return ScenarioSpec.from_yaml(text)
