"""Candidate audit JSONL + Section 18 lifecycle/audit integration tests.

Covers implementation plan task 2.3 / §6 ("Candidate audit JSONL fields +
stable CAND- IDs", "Forming-bar preview never executes").
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from trading_engine.engine.section18_runtime import Section18Runtime
from trading_engine.monitoring.candidate_audit import (
    CANDIDATE_AUDIT_FIELDS,
    join_early_entry_state,
    make_candidate_id,
)
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.signal_decision_engine import SignalDecisionEngine
from trading_engine.strategies.sweep_context import SweepContext

TZ = "Asia/Kolkata"


class _Clock:
    def __init__(self, ts: pd.Timestamp | None = None) -> None:
        self._ts = ts or pd.Timestamp("2026-01-05 10:00:00").tz_localize(TZ)

    def now(self) -> pd.Timestamp:
        return self._ts


def _runtime(tmp_path: Path, name: str = "session", **overrides) -> Section18Runtime:
    defaults = dict(
        section18_signal_registry=False,
        section18_shadow_mode=True,
    )
    defaults.update(overrides)
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-05",
        **defaults,
    )
    for key, value in overrides.items():
        if key not in (
            "section18_signal_registry", "section18_shadow_mode"
        ):
            object.__setattr__(cfg, key, value)
    return Section18Runtime(cfg, str(tmp_path / name), _Clock())


def _audit_lines(rt: Section18Runtime) -> list[dict]:
    assert rt.candidate_audit is not None
    path = Path(rt.candidate_audit.path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _event(
    signal_id: str,
    ts: pd.Timestamp,
    *,
    direction: str = "LONG",
    timeframe: str = "1min",
    reason: str = "setup_armed_completed",
    completed: bool = True,
    price: float = 101.0,
) -> dict:
    return {
        "signal_id": signal_id,
        "direction": direction,
        "timeframe": timeframe,
        "timestamp": str(ts),
        "reason": reason,
        "completed_candle": completed,
        "price": price,
    }


# ------------------------------------------------------ runtime audit lifecycle


def test_runtime_audit_stable_candidate_id_and_bar_end_across_lifecycle(
    tmp_path,
) -> None:
    rt = _runtime(tmp_path, "s_lifecycle")
    ts0 = pd.Timestamp("2026-01-05 10:00:00").tz_localize(TZ)
    ts1 = ts0 + pd.Timedelta(minutes=1)

    data = _event("EE-lifecycle000001", ts0)
    rt._record_candidate_audit_event(data, "READY")
    assert _audit_lines(rt) == []  # non-terminal states stay pending
    assert len(rt._candidate_audit_pending) == 1

    rt._record_candidate_audit_event(
        dict(data, timestamp=str(ts1), reason="completed_candle_confirmed"),
        "CONFIRMED",
    )
    rows = _audit_lines(rt)
    assert len(rows) == 1
    rec = rows[0]
    assert list(rec.keys()) == list(CANDIDATE_AUDIT_FIELDS)
    expected_id = make_candidate_id(
        "NIFTY", "1min", str(ts0), 1, "EARLY_ENTRY"
    )
    assert rec["candidate_id"] == expected_id
    # bar_end stays at the candidate's first event timestamp.
    assert rec["bar_end"] == str(ts0)
    assert rec["candidate_id"] != make_candidate_id(
        "NIFTY", "1min", str(ts1), 1, "EARLY_ENTRY"
    )
    assert rec["entry_method"] == "EARLY_ENTRY"
    assert rec["candidate_direction"] == 1
    assert rec["signal_stage"] == "CONFIRMED"
    assert rec["early_entry_state"] == "CONFIRMED"
    assert rec["signal_executable"] is True
    assert rec["proposed_signal"] == 1
    assert rec["legacy_signal"] == 0
    assert rec["hard_gate_passed"] is True
    assert rec["pattern_eligible"] is True
    assert rec["signal_block_reason"] == ""
    assert rec["feature_available_at"] == str(ts1)
    assert rt._candidate_audit_pending == {}
    assert rt.flush_candidate_audit() == 0
    assert len(_audit_lines(rt)) == 1
    rt.close()
    assert len(_audit_lines(rt)) == 1


def test_runtime_terminal_flush_is_selective_one_line_per_candidate(
    tmp_path,
) -> None:
    rt = _runtime(tmp_path, "s_selective")
    ts0 = pd.Timestamp("2026-01-05 10:00:00").tz_localize(TZ)
    a = _event("EE-candidateAAAA01", ts0)
    b = _event("EE-candidateBBBB02", ts0 + pd.Timedelta(minutes=2))

    rt._record_candidate_audit_event(a, "READY")
    rt._record_candidate_audit_event(b, "WATCH")
    assert len(rt._candidate_audit_pending) == 2
    assert _audit_lines(rt) == []

    # Terminal event for A flushes only A; B stays in-flight.
    rt._record_candidate_audit_event(
        dict(
            a,
            timestamp=str(ts0 + pd.Timedelta(minutes=1)),
            reason="completed_candle_confirmed",
        ),
        "CONFIRMED",
    )
    rows = _audit_lines(rt)
    assert len(rows) == 1
    assert rows[0]["candidate_id"] == make_candidate_id(
        "NIFTY", "1min", str(ts0), 1, "EARLY_ENTRY"
    )
    assert len(rt._candidate_audit_pending) == 1

    # Terminal event for B flushes B as a second single row.
    rt._record_candidate_audit_event(
        dict(
            b,
            timestamp=str(ts0 + pd.Timedelta(minutes=3)),
            reason="direction_flip",
            completed=False,
        ),
        "REJECTED",
    )
    rows = _audit_lines(rt)
    assert len(rows) == 2
    assert len({r["candidate_id"] for r in rows}) == 2
    rejected = rows[1]
    assert rejected["candidate_id"] == make_candidate_id(
        "NIFTY", "1min", str(b["timestamp"]), 1, "EARLY_ENTRY"
    )
    assert rejected["signal_stage"] == "REJECTED"
    assert rejected["early_entry_state"] == "REJECTED"
    assert rejected["signal_executable"] is False
    assert rejected["proposed_signal"] == 0
    assert rejected["hard_gate_passed"] is False
    assert rejected["pattern_eligible"] is False
    assert rejected["signal_block_reason"] == "direction_flip"
    assert rt._candidate_audit_pending == {}
    assert rt.flush_candidate_audit() == 0
    assert len(_audit_lines(rt)) == 2
    rt.close()
    assert len(_audit_lines(rt)) == 2


def test_runtime_non_terminal_flush_and_provisional_preview_never_executes(
    tmp_path,
) -> None:
    rt = _runtime(tmp_path, "s_provisional")
    ts0 = pd.Timestamp("2026-01-05 10:00:00").tz_localize(TZ)
    prov = _event(
        "EE-provisional0001", ts0, reason="provisional_trigger",
        completed=False,
    )
    rt._record_candidate_audit_event(prov, "TRIGGERED")
    assert _audit_lines(rt) == []
    assert rt.flush_candidate_audit() == 1
    rows = _audit_lines(rt)
    assert len(rows) == 1
    rec = rows[0]
    assert rec["early_entry_state"] == "TRIGGERED"
    assert rec["signal_stage"] == "EARLY"
    assert rec["signal_executable"] is False
    assert rec["proposed_signal"] == 0
    assert rec["signal_block_reason"] == "EARLY_NOT_CONFIRMED"
    assert rec["hard_gate_passed"] is True

    # A pending non-terminal candidate is flushed exactly once at close().
    watch = _event(
        "EE-watchpending0002", ts0 + pd.Timedelta(minutes=5),
        reason="watch_setup_detected", completed=True,
    )
    rt._record_candidate_audit_event(watch, "WATCH")
    rt.close()
    rows = _audit_lines(rt)
    assert len(rows) == 2
    assert rows[1]["early_entry_state"] == "WATCH"
    assert rows[1]["signal_stage"] == "EARLY"
    assert rows[1]["signal_executable"] is False
    assert rows[1]["proposed_signal"] == 0
    assert rows[1]["signal_block_reason"] == "EARLY_NOT_CONFIRMED"


def test_runtime_creates_audit_writer_only_for_shadow_or_decision_engine(
    tmp_path,
) -> None:
    plain = Section18Runtime(
        BacktestConfig(
            symbol="NIFTY",
            start_date="2026-01-05",
            end_date="2026-01-05",
            section18_signal_registry=False,
        ),
        str(tmp_path / "plain"),
        _Clock(),
    )
    assert plain.candidate_audit is None

    decision = _runtime(
        tmp_path, "decision", section18_shadow_mode=False,
        signal_decision_engine_enabled=True,
    )
    assert decision.candidate_audit is not None
    shadow = _runtime(tmp_path, "shadow")
    assert shadow.candidate_audit is not None


# ------------------------------------------------------------- join semantics


def test_join_early_entry_state_latest_event_before_bar_with_filters() -> None:
    events = [
        {
            "signal_id": "EE-1", "direction": "LONG", "timeframe": "1min",
            "state": "WATCH", "timestamp": "2026-01-05 10:00:00+05:30",
        },
        {
            "signal_id": "EE-1", "direction": "LONG", "timeframe": "1min",
            "state": "TRIGGERED", "timestamp": "2026-01-05 10:01:00",
        },
        {
            "signal_id": "EE-1", "direction": "LONG", "timeframe": "1min",
            "state": "CONFIRMED", "timestamp": "2026-01-05 10:02:00+05:30",
        },
        {
            "signal_id": "EE-1", "direction": "LONG", "timeframe": "1min",
            "state": "REJECTED", "timestamp": "2026-01-05 10:05:00+05:30",
        },
        {
            "signal_id": "EE-2", "direction": "SHORT", "timeframe": "1min",
            "state": "READY", "timestamp": "2026-01-05 10:02:00+05:30",
        },
    ]

    def record(bar_end, direction=1, timeframe="1min", state="", cid="CAND-x"):
        return {
            "candidate_id": cid,
            "instrument": "NIFTY",
            "timeframe": timeframe,
            "bar_end": bar_end,
            "entry_method": "EARLY_ENTRY",
            "candidate_direction": direction,
            "raw_pattern": "",
            "pattern_eligible": True,
            "execution_alignment": "ALIGNED",
            "htf_alignment": "",
            "regime_alignment": "",
            "chop_veto": False,
            "market_state": "",
            "early_entry_state": state,
            "signal_stage": "EARLY",
            "hard_gate_passed": True,
            "signal_executable": False,
            "legacy_signal": 0,
            "proposed_signal": 0,
            "signal_block_reason": "",
            "feature_available_at": bar_end,
        }

    out = join_early_entry_state(
        [
            record("2026-01-05 09:59:00+05:30", cid="r0"),
            record("2026-01-05 10:00:00+05:30", cid="r1"),
            record("2026-01-05 10:01:00+05:30", cid="r2"),
            record("2026-01-05 10:03:00+05:30", cid="r3"),
            record("2026-01-05 10:03:00+05:30", direction=-1, cid="r4"),
            record("2026-01-05 10:03:00+05:30", timeframe="5min", cid="r5"),
            record(
                "2026-01-05 10:03:00+05:30", state="EXPIRED", cid="r6"
            ),
        ],
        events,
    )
    joined = {r["candidate_id"]: r["early_entry_state"] for r in out}
    assert joined == {
        "r0": "",
        "r1": "WATCH",
        "r2": "TRIGGERED",  # naive event timestamp normalized to IST
        "r3": "CONFIRMED",
        "r4": "READY",  # picks SHORT event, not the newer LONG CONFIRMED
        "r5": "",  # timeframe mismatch
        "r6": "EXPIRED",  # explicit state is preserved
    }
    assert all(list(r.keys()) == list(CANDIDATE_AUDIT_FIELDS) for r in out)


# ------------------------------------------------------ engine finalize/audit


def _engine_frame() -> pd.DataFrame:
    idx = pd.date_range("2026-01-05 10:00", periods=5, freq="1min", tz=TZ)
    df = pd.DataFrame(
        {
            "datetime": idx,
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "atr": [1.0] * 5,
            "ema_fast": [105.0] * 5,
            "ema_slow": [100.0] * 5,
            "exec_adx": [23.0] * 5,
            "htf_trend": [1] * 5,
            "htf2_trend": [1] * 5,
            "regime_dir": [1] * 5,
            "regime_valid": [True] * 5,
            "market_state": ["STRONG_UPTREND"] * 5,
            "bullish_pattern_raw": [""] * 5,
            "bearish_pattern_raw": [""] * 5,
        }
    )
    df.loc[2, "bullish_pattern_raw"] = "Bullish Pin Bar"
    return df


def _engine_ctx(tmp_path, df: pd.DataFrame, **overrides) -> SweepContext:
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-05",
        timeframe=TimeFrame.M1,
        signal_decision_engine_enabled=True,
    )
    object.__setattr__(cfg, "shadow_output_dir", str(tmp_path / "shadow"))
    for key, value in overrides.items():
        object.__setattr__(cfg, key, value)
    ctx = SweepContext(
        df=df, config=cfg, tf_name="1min", fast=9, slow=15,
        atr_period=14, warmup_bars=0, handling="warn_only",
        partial_summary={},
    )
    ctx.raw_pattern_long = df["bullish_pattern_raw"] != ""
    ctx.raw_pattern_short = df["bearish_pattern_raw"] != ""
    ctx.raw_methods = {}
    return ctx


def test_finalize_writes_audit_and_shadow_comparison(tmp_path) -> None:
    df = _engine_frame()
    df["signal"] = [0, 0, 1, 0, 0]
    df["entry_price"] = [100.5] * 5
    ctx = _engine_ctx(tmp_path, df)
    SignalDecisionEngine.evaluate(ctx)
    SignalDecisionEngine.finalize(ctx)

    out_dir = tmp_path / "shadow"
    audit_path = out_dir / "candidate_audit.jsonl"
    assert audit_path.exists()
    assert (out_dir / "shadow_comparison.jsonl").exists()
    assert (out_dir / "shadow_summary.json").exists()
    lines = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    rec = lines[0]
    assert list(rec.keys()) == list(CANDIDATE_AUDIT_FIELDS)
    ts = df.loc[2, "datetime"]
    assert rec["candidate_id"] == make_candidate_id(
        "NIFTY", "1min", ts, 1, "CANDLE_PATTERN"
    )
    assert rec["candidate_id"].startswith("CAND-")
    assert rec["instrument"] == "NIFTY"
    assert rec["timeframe"] == "1min"
    assert rec["bar_end"] == str(ts)
    assert rec["entry_method"] == "CANDLE_PATTERN"
    assert rec["candidate_direction"] == 1
    assert rec["raw_pattern"] == "Bullish Pin Bar"
    assert rec["pattern_eligible"] is True
    assert rec["execution_alignment"] == "ALIGNED"
    assert rec["htf_alignment"] == "ALIGNED"
    assert rec["regime_alignment"] == "ALIGNED"
    assert rec["chop_veto"] is False
    assert rec["market_state"] == "STRONG_UPTREND"
    assert rec["early_entry_state"] == ""
    assert rec["signal_stage"] == "CONFIRMED"
    assert rec["hard_gate_passed"] is True
    assert rec["signal_executable"] is True
    assert rec["legacy_signal"] == 1
    assert rec["proposed_signal"] == 1
    assert rec["signal_block_reason"] == ""
    assert rec["feature_available_at"] == str(ts)

    # Final signal column is untouched; legacy_signal mirrors it.
    assert df["signal"].tolist() == [0, 0, 1, 0, 0]
    assert df["legacy_signal"].tolist() == [0, 0, 1, 0, 0]
    summary = ctx.decision_summary["shadow_summary"]
    assert summary["matched"] == 1
    assert summary["parity_rate"] == pytest.approx(1.0)


def test_audit_retains_all_candidates_including_not_selected(tmp_path) -> None:
    df = _engine_frame()
    df.loc[1, "bullish_pattern_raw"] = "Bullish Pin Bar"
    df["signal"] = 0
    plong = pd.Series(False, index=df.index)
    plong.iloc[2] = True
    ctx = _engine_ctx(tmp_path, df)
    ctx.raw_methods = {"plong": plong}
    SignalDecisionEngine.evaluate(ctx)
    SignalDecisionEngine.finalize(ctx)

    audit_path = tmp_path / "shadow" / "candidate_audit.jsonl"
    rows = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 3  # one line per candidate, not per bar
    assert len({r["candidate_id"] for r in rows}) == 3
    assert all(r["candidate_id"].startswith("CAND-") for r in rows)
    assert all(list(r.keys()) == list(CANDIDATE_AUDIT_FIELDS) for r in rows)

    by_method = {}
    for row in rows:
        by_method.setdefault(row["entry_method"], []).append(row)
    assert len(by_method["CANDLE_PATTERN"]) == 2
    losers = by_method["PULLBACK"]
    assert len(losers) == 1
    loser = losers[0]
    assert loser["signal_stage"] == "NOT_SELECTED"
    assert loser["signal_executable"] is False
    assert loser["proposed_signal"] == 0
    assert loser["signal_block_reason"] == "NOT_SELECTED"
    # Winning CANDLE_PATTERN on the same bar remains executable.
    second_bar = [
        r for r in by_method["CANDLE_PATTERN"]
        if r["bar_end"] == loser["bar_end"]
    ][0]
    assert second_bar["signal_stage"] == "CONFIRMED"
    assert second_bar["signal_executable"] is True
    assert second_bar["proposed_signal"] == 1
    # The proposed side never overwrites the legacy signal column.
    assert (df["signal"] == 0).all()
