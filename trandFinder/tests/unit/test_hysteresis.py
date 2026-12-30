"""Unit tests for stability switching hysteresis (change plan §7).

Invariants:
* unchanged inputs cannot flip-flop the selected preset (7<->16 churn);
* promotion requires consecutive eligible scans; the counter resets when
  the challenger changes;
* demotion starts a cooldown that blocks instant re-promotion;
* snapshots are monotonic (a stale replay timestamp is rejected);
* state survives restart (save/load round-trip).
"""

from __future__ import annotations

import pytest

from trading_engine.stability.hysteresis import (
    STATUS_ACTIVE,
    STATUS_COOLDOWN,
    STATUS_INSUFFICIENT,
    STATUS_OBSERVE,
    STATUS_OFF,
    PresetTransitionState,
    StabilityTransitionTracker,
    load_transition_states,
    save_transition_states,
)

_GOOD = {"closed_trades": 30, "pf_20": 1.6, "max_dd": 20.0}
_SCAN = "2026-12-28T09:15:00+05:30"


def _tracker(**kw):
    return StabilityTransitionTracker(
        promotion_improvement_pct=10.0,
        min_scans_before_promotion=3,
        cooldown_minutes=15,
        **kw,
    )


def _ts(minutes: int) -> str:
    import datetime as _dt
    base = _dt.datetime.fromisoformat(_SCAN)
    return (base + _dt.timedelta(minutes=minutes)).isoformat()


class TestPromotion:
    def test_promotion_needs_consecutive_scans(self):
        t = _tracker()
        state = PresetTransitionState(preset="7")
        # Scan 1: evidence starts accumulating.
        rec = t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD,
                      scan_ts=_SCAN)
        assert rec.incumbent_kept is True
        assert state.status == STATUS_INSUFFICIENT  # not yet promoted
        # Scans 2..3 accumulate; on the 3rd the promotion happens.
        t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD, scan_ts=_ts(1))
        rec3 = t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD,
                       scan_ts=_ts(2))
        assert rec3.new_status == STATUS_ACTIVE
        assert state.status == STATUS_ACTIVE

    def test_improvement_margin_prevents_flip_flop(self):
        t = _tracker()
        state = PresetTransitionState(
            preset="7", status=STATUS_ACTIVE, risk_adjusted_score=100.0,
            as_of=_SCAN,
        )
        # Challenger 9% better: within the 10% margin -> incumbent kept.
        rec = t.apply(state, status=STATUS_ACTIVE,
                      metrics={"closed_trades": 30, "pf_20": 1.63,
                               "max_dd": 10.0},
                      challenger_score=109.0, scan_ts=_ts(1))
        assert rec.incumbent_kept is True
        assert state.status == STATUS_ACTIVE

    def test_sufficient_improvement_promotes_after_scans(self):
        t = _tracker()
        state = PresetTransitionState(
            preset="16", status=STATUS_OBSERVE, risk_adjusted_score=100.0,
            as_of=_SCAN,
        )
        better = {"closed_trades": 30, "pf_20": 2.0, "max_dd": 10.0}
        for i in range(3):
            rec = t.apply(state, status=STATUS_ACTIVE, metrics=better,
                          scan_ts=_ts(i))
        assert rec.new_status == STATUS_ACTIVE


class TestCooldown:
    def test_demotion_blocks_instant_repromotion(self):
        t = _tracker()
        state = PresetTransitionState(
            preset="7", status=STATUS_ACTIVE, as_of=_SCAN)
        t.apply(state, status=STATUS_OFF, metrics=_GOOD, scan_ts=_ts(1))
        assert state.status == STATUS_OFF
        # Metrics recover immediately, but the cooldown is active.
        for i in range(3):
            rec = t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD,
                          scan_ts=_ts(2 + i))
        assert rec.incumbent_kept is True
        assert state.status == STATUS_OFF

    def test_cooldown_expiry_allows_promotion(self):
        t = _tracker()
        state = PresetTransitionState(
            preset="7", status=STATUS_ACTIVE, as_of=_SCAN)
        t.apply(state, status=STATUS_OFF, metrics=_GOOD, scan_ts=_ts(1))
        # 20 minutes later the cooldown (15 min) has expired.
        for i in range(3):
            rec = t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD,
                          scan_ts=_ts(21 + i))
        assert rec.new_status == STATUS_ACTIVE
        assert state.status == STATUS_ACTIVE


class TestLeakageGuard:
    def test_stale_snapshot_rejected(self):
        t = _tracker()
        state = PresetTransitionState(preset="7", as_of=_ts(10))
        with pytest.raises(ValueError, match="stale snapshot"):
            t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD,
                    scan_ts=_SCAN)

    def test_monotonic_application_ok(self):
        t = _tracker()
        state = PresetTransitionState(preset="7", as_of=_ts(1))
        rec = t.apply(state, status=STATUS_ACTIVE, metrics=_GOOD,
                      scan_ts=_ts(2))
        assert rec.incumbent_kept is True


class TestPersistence:
    def test_round_trip_preserves_state(self, tmp_path):
        path = str(tmp_path / "transitions.json")
        states = {
            "7": PresetTransitionState(
                preset="7", status=STATUS_ACTIVE, status_since=_SCAN,
                eligible_scans=3, as_of=_SCAN),
            "16": PresetTransitionState(
                preset="16", status=STATUS_COOLDOWN, demoted_at=_ts(5),
                as_of=_ts(5)),
        }
        save_transition_states(path, states)
        restored = load_transition_states(path)
        assert restored["7"].status == STATUS_ACTIVE
        assert restored["7"].eligible_scans == 3
        assert restored["16"].status == STATUS_COOLDOWN
        assert restored["16"].as_of == _ts(5)

    def test_corrupt_file_loads_empty(self, tmp_path):
        path = tmp_path / "transitions.json"
        path.write_text("{broken", encoding="utf-8")
        assert load_transition_states(str(path)) == {}

    def test_missing_file_loads_empty(self, tmp_path):
        assert load_transition_states(str(tmp_path / "nope.json")) == {}


class TestStatuses:
    def test_observe_and_insufficient_flow(self):
        t = _tracker()
        state = PresetTransitionState(preset="3")
        rec = t.apply(state, status=STATUS_OBSERVE, metrics={}, scan_ts=_SCAN)
        assert rec.new_status == STATUS_OBSERVE
        rec2 = t.apply(state, status=STATUS_INSUFFICIENT, metrics={},
                       scan_ts=_ts(1))
        assert rec2.new_status == STATUS_INSUFFICIENT

    def test_off_incumbent_stays_off_for_reporting(self):
        t = _tracker()
        state = PresetTransitionState(preset="7", status=STATUS_OFF,
                                      as_of=_SCAN)
        rec = t.apply(state, status=STATUS_OFF, metrics=_GOOD, scan_ts=_ts(1))
        assert rec.new_status == STATUS_OFF
        # An OFF incumbent remains visible for diagnostics (plan §7) - the
        # decision gate, not this tracker, keeps it from executing.
