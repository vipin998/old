"""Unit tests for entry-only circuit breakers and risk sizing (plan §4).

Key properties:
* breakers stop NEW entries only - evaluation never mutates breaker state;
* zero/negative stop distance or non-positive risk yields quantity 0;
* kill switch, loss limits, cooldowns and rate limits all block entries;
* breaker state persists and restores (restart safety).
"""

from __future__ import annotations

from trading_engine.risk.entry_breakers import (
    BreakerState,
    EntryCircuitBreaker,
    load_breaker_state,
    risk_sized_quantity,
    save_breaker_state,
)


class TestRiskSizing:
    def test_floor_quantity(self):
        # 2000 rupees risk, 20-point stop, no costs -> 100 units.
        assert risk_sized_quantity(25000.0, 24980.0, 2000.0) == 100

    def test_zero_stop_distance_rejected(self):
        assert risk_sized_quantity(25000.0, 25000.0, 2000.0) == 0

    def test_negative_stop_distance_rejected(self):
        assert risk_sized_quantity(25000.0, 25020.0, 2000.0) == 0

    def test_negative_risk_rejected(self):
        assert risk_sized_quantity(25000.0, 24980.0, -1.0) == 0

    def test_lot_size_clamps_down(self):
        assert risk_sized_quantity(25000.0, 24980.0, 2000.0, lot_size=75) == 75

    def test_max_quantity_clamps(self):
        assert risk_sized_quantity(25000.0, 24980.0, 2000.0,
                                   max_quantity=30) == 30

    def test_costs_reduce_quantity(self):
        # per-unit cost 1 rupee: per unit = 20 + 1 -> floor(2000/21) = 95.
        assert risk_sized_quantity(25000.0, 24980.0, 2000.0,
                                   cost_per_unit=1.0) == 95

    def test_junk_inputs_yield_zero(self):
        assert risk_sized_quantity("x", 1.0, 10.0) == 0
        assert risk_sized_quantity(10.0, 1.0, "x") == 0


class TestEntryCircuitBreaker:
    def _breaker(self, **kw):
        defaults = dict(
            daily_loss_limit_rupees=1000.0,
            max_consecutive_losses=3,
            cooldown_minutes=15,
            max_positions=5,
            max_entries_per_session=100,
            min_seconds_between_entries=5.0,
        )
        defaults.update(kw)
        return EntryCircuitBreaker(**defaults)

    def test_fresh_state_allows_entry(self):
        b = self._breaker()
        assert b.evaluate_entry(BreakerState()).ok is True

    def test_kill_switch_blocks_new_entries(self):
        b = self._breaker()
        state = BreakerState()
        b.trip(state, "manual")
        assessment = b.evaluate_entry(state)
        assert assessment.ok is False
        assert "KILL_SWITCH" in assessment.reasons[0]

    def test_daily_loss_limit_blocks(self):
        b = self._breaker()
        state = BreakerState(realized_day_pnl=-900.0)
        # realized -900 plus -200 worst-case open = -1100 <= -1000.
        assert b.evaluate_entry(
            state, worst_case_open_pnl=-200.0).ok is False

    def test_worst_case_open_loss_counts_toward_limit(self):
        b = self._breaker()
        state = BreakerState(realized_day_pnl=0.0)
        assert b.evaluate_entry(
            state, worst_case_open_pnl=-1000.0).ok is False

    def test_consecutive_losses_trigger_cooldown(self):
        b = self._breaker()
        state = BreakerState()
        b.record_close(state, -10.0, now_ts="2026-12-28T10:00:00+05:30")
        b.record_close(state, -10.0, now_ts="2026-12-28T10:05:00+05:30")
        b.record_close(state, -10.0, now_ts="2026-12-28T10:10:00+05:30")
        assessment = b.evaluate_entry(state, now_ts="2026-12-28T10:12:00+05:30")
        assert assessment.ok is False
        assert any("COOLDOWN" in r or "CONSECUTIVE" in r
                   for r in assessment.reasons)

    def test_win_resets_loss_streak(self):
        b = self._breaker()
        state = BreakerState()
        for _ in range(2):
            b.record_close(state, -10.0, now_ts="2026-12-28T10:00:00+05:30")
        b.record_close(state, 15.0, now_ts="2026-12-28T10:05:00+05:30")
        assert state.consecutive_losses == 0
        assert state.cooldown_until is None

    def test_order_rate_limit_blocks(self):
        b = self._breaker()
        state = BreakerState()
        b.record_entry(state, "2026-12-28T10:00:00+05:30")
        assessment = b.evaluate_entry(state, now_ts="2026-12-28T10:00:02+05:30")
        assert assessment.ok is False
        assert "ORDER_RATE_LIMIT" in assessment.reasons

    def test_max_positions_blocks(self):
        b = self._breaker(max_positions=2)
        assessment = b.evaluate_entry(BreakerState(), open_positions=2)
        assert assessment.ok is False
        assert "MAX_POSITIONS_REACHED" in assessment.reasons

    def test_evaluation_never_mutates_state(self):
        b = self._breaker()
        state = BreakerState(realized_day_pnl=-900.0)
        before = state.to_dict()
        b.evaluate_entry(state, worst_case_open_pnl=-200.0)
        assert state.to_dict() == before

    def test_persistence_round_trip(self, tmp_path):
        path = str(tmp_path / "breakers.json")
        state = BreakerState(realized_day_pnl=-50.0, consecutive_losses=2,
                             kill_switch=True, kill_reason="daily_loss")
        save_breaker_state(path, state)
        restored = load_breaker_state(path)
        assert restored.kill_switch is True
        assert restored.kill_reason == "daily_loss"
        assert restored.consecutive_losses == 2

    def test_corrupt_state_loads_fresh_fail_closed(self, tmp_path):
        path = tmp_path / "breakers.json"
        path.write_text("{not json", encoding="utf-8")
        restored = load_breaker_state(str(path))
        assert restored.kill_switch is False
        assert restored.realized_day_pnl == 0.0

    def test_missing_state_file_loads_fresh(self, tmp_path):
        restored = load_breaker_state(str(tmp_path / "nope.json"))
        assert restored.kill_switch is False
