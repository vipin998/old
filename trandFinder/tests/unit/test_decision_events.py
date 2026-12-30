"""Unit tests for structured decision events (change plan §10).

One JSON object per (run_id, scan_id, preset, tf, candle_close_ts); events
are append-only, JSONL, and include the authorization outcome with reason
codes (the plan §10 schema example).
"""

from __future__ import annotations

import json

from trading_engine.engine.decision_gate import (
    ACTION_BLOCK,
    Eligibility,
    build_decision,
)
from trading_engine.monitoring.decision_events import (
    DecisionEventWriter,
    default_decision_events_path,
)


def _decision(preset=14, ranked=14):
    return build_decision(
        run_id="replay_20261228_091500", symbol="NIFTY",
        candle_close_ts="2026-12-28T09:15:00+05:30", preset_id=preset,
        timeframe="1min", signal_id="s-129", side="SELL",
        signal_stage="DETECTED", ranked_winner_id=ranked,
        stability_status="ACTIVE",
        performance_eligibility_result=Eligibility.INSUFFICIENT,
        risk_approved=True, action=ACTION_BLOCK,
        reason_codes=("INSUFFICIENT_CLOSED_TRADES",),
    )


def test_emits_one_json_object_per_decision(tmp_path):
    writer = DecisionEventWriter(str(tmp_path / "events.jsonl"))
    writer.emit(_decision(), scan_id=129)
    events = writer.read_all()
    assert len(events) == 1
    e = events[0]
    # Plan §10 schema example fields.
    for key in ("run_id", "scan_id", "preset_id", "timeframe", "symbol",
                "signal_stage", "stability_status",
                "performance_eligibility", "ranked_winner", "authorized",
                "decision", "reason_codes"):
        assert key in e, f"missing event field {key}"
    assert e["scan_id"] == 129
    assert e["decision"] == ACTION_BLOCK
    assert e["authorized"] is False
    assert "INSUFFICIENT_CLOSED_TRADES" in e["reason_codes"]


def test_events_append_and_never_overwrite(tmp_path):
    path = str(tmp_path / "events.jsonl")
    writer = DecisionEventWriter(path)
    writer.emit(_decision(preset=1), scan_id=1)
    writer.emit(_decision(preset=2), scan_id=2)
    writer.emit(_decision(preset=3), scan_id=3)
    events = writer.read_all()
    assert [e["scan_id"] for e in events] == [1, 2, 3]
    with open(path, encoding="utf-8") as fh:
        assert len([ln for ln in fh if ln.strip()]) == 3


def test_each_line_is_standalone_json(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = DecisionEventWriter(str(path))
    writer.emit(_decision(), scan_id=1)
    writer.emit(_decision(preset=3, ranked=3), scan_id=2)
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        obj = json.loads(line)
        assert obj["decision"] == ACTION_BLOCK


def test_missing_file_reads_empty(tmp_path):
    assert DecisionEventWriter(str(tmp_path / "nope.jsonl")).read_all() == []


def test_extra_fields_do_not_clobber_core(tmp_path):
    writer = DecisionEventWriter(str(tmp_path / "events.jsonl"))
    writer.emit(_decision(), scan_id=1,
                extra={"run_id": "clobber", "worker_id": 7})
    e = writer.read_all()[0]
    assert e["run_id"] == "replay_20261228_091500"  # core fields win
    assert e["worker_id"] == 7


def test_default_path_is_per_run(tmp_path):
    path = default_decision_events_path(str(tmp_path), "run_1")
    assert path.endswith("run_1.jsonl")
    assert "decision_events" in path
