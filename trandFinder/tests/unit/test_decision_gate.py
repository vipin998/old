"""Unit tests for the decision gate v2 (change plan §3).

The invariants under test:
* a ranked winner is a REPORTING result, never an execution permission;
* ALLOW requires CONFIRMED signal + ACTIVE stability + ELIGIBLE performance
  + fresh data + hard gates + risk approval;
* missing/stale data yields WAIT, never implicit approval;
* blocked decisions still retain the ranked candidate for reports.
"""

from __future__ import annotations

import json

import pytest

from trading_engine.engine.decision_gate import (
    ACTION_ALLOW,
    ACTION_BLOCK,
    ACTION_WAIT,
    Decision,
    Eligibility,
    FreshnessAssessment,
    RiskAssessment,
    authorize,
    build_decision,
    performance_eligibility,
)


class TestPerformanceEligibility:
    def test_zero_trades_is_insufficient(self):
        elig, reasons = performance_eligibility({"closed_trades": 0})
        assert elig is Eligibility.INSUFFICIENT
        assert "INSUFFICIENT_CLOSED_TRADES" in reasons

    def test_under_minimum_sample_is_insufficient(self):
        elig, reasons = performance_eligibility(
            {"closed_trades": 19, "pf_20": 3.0}, min_closed_trades=20)
        assert elig is Eligibility.INSUFFICIENT
        assert any("19_LT_20" in r for r in reasons)

    def test_all_losing_trades_observe(self):
        m = {"closed_trades": 30, "pf_20": 0.0, "expectancy_20": -50.0,
             "loss_streak": 0}
        elig, reasons = performance_eligibility(m)
        assert elig is Eligibility.OBSERVE
        assert "PF_BELOW_MINIMUM" in reasons
        assert "EXPECTANCY_NOT_POSITIVE" in reasons

    def test_good_sample_is_eligible(self):
        m = {"closed_trades": 30, "pf_20": 1.6, "expectancy_20": 12.0,
             "loss_streak": 1}
        elig, reasons = performance_eligibility(m)
        assert elig is Eligibility.ELIGIBLE
        assert reasons == ()

    def test_off_stability_always_off(self):
        elig, reasons = performance_eligibility(
            {"closed_trades": 30, "pf_20": 3.0}, stability_status="OFF")
        assert elig is Eligibility.OFF
        assert "STABILITY_OFF" in reasons

    def test_nan_metrics_are_never_healthy(self):
        m = {"closed_trades": 30, "pf_20": float("nan"),
             "expectancy_20": float("nan"), "loss_streak": 0}
        elig, _ = performance_eligibility(m)
        assert elig is Eligibility.OBSERVE

    def test_missing_metrics_default_safe(self):
        elig, reasons = performance_eligibility({})
        assert elig is Eligibility.INSUFFICIENT


class TestAuthorize:
    def test_all_conditions_met_allows(self):
        action, reasons = authorize(
            "CONFIRMED", "ACTIVE", Eligibility.ELIGIBLE,
            RiskAssessment(ok=True),
        )
        assert action == ACTION_ALLOW
        assert reasons == ()

    def test_strong_stage_satisfies_confirmed(self):
        action, _ = authorize(
            "STRONG", "ACTIVE", Eligibility.ELIGIBLE,
            RiskAssessment(ok=True),
        )
        assert action == ACTION_ALLOW

    @pytest.mark.parametrize("stage", ["EARLY", "REJECTED", "NO_SIGNAL", ""])
    def test_unconfirmed_signal_blocks(self, stage):
        action, reasons = authorize(
            stage, "ACTIVE", Eligibility.ELIGIBLE, RiskAssessment(ok=True))
        assert action == ACTION_BLOCK
        assert "SIGNAL_NOT_CONFIRMED" in reasons

    @pytest.mark.parametrize("status", ["OFF", "OBSERVE", "WARNING",
                                        "COOLDOWN", "INSUFFICIENT_DATA"])
    def test_non_active_stability_blocks(self, status):
        action, reasons = authorize(
            "CONFIRMED", status, Eligibility.ELIGIBLE,
            RiskAssessment(ok=True))
        assert action == ACTION_BLOCK
        assert "STABILITY_NOT_ACTIVE" in reasons

    @pytest.mark.parametrize("elig", [Eligibility.INSUFFICIENT,
                                      Eligibility.OBSERVE,
                                      Eligibility.OFF])
    def test_non_eligible_performance_blocks(self, elig):
        action, reasons = authorize(
            "CONFIRMED", "ACTIVE", elig, RiskAssessment(ok=True))
        assert action == ACTION_BLOCK
        assert f"PERFORMANCE_NOT_ELIGIBLE_{elig.value}" in reasons

    def test_risk_failure_blocks_with_its_reasons(self):
        risk = RiskAssessment(ok=False, reasons=("DAILY_LOSS_LIMIT",))
        action, reasons = authorize(
            "CONFIRMED", "ACTIVE", Eligibility.ELIGIBLE, risk)
        assert action == ACTION_BLOCK
        assert "DAILY_LOSS_LIMIT" in reasons

    def test_hard_gates_block(self):
        action, reasons = authorize(
            "CONFIRMED", "ACTIVE", Eligibility.ELIGIBLE,
            RiskAssessment(ok=True), hard_gates=("INVALID_OHLC",))
        assert action == ACTION_BLOCK
        assert "INVALID_OHLC" in reasons

    def test_stale_data_waits_never_blocks_implicitly(self):
        action, reasons = authorize(
            "CONFIRMED", "ACTIVE", Eligibility.ELIGIBLE,
            RiskAssessment(ok=True),
            freshness=FreshnessAssessment(ok=False, reasons=("STALE_BARS",)),
        )
        assert action == ACTION_WAIT
        assert "STALE_BARS" in reasons

    def test_reasons_are_ordered_and_deduplicated(self):
        risk = RiskAssessment(ok=False, reasons=("DAILY_LOSS_LIMIT",
                                                 "DAILY_LOSS_LIMIT"))
        _, reasons = authorize(
            "EARLY", "OFF", Eligibility.INSUFFICIENT, risk)
        assert reasons == tuple(dict.fromkeys(reasons))
        assert reasons[0] == "SIGNAL_NOT_CONFIRMED"


class TestDecisionRecord:
    def test_blocked_decision_keeps_ranked_winner_for_reporting(self):
        d = build_decision(
            run_id="replay_20261228_091500", symbol="NIFTY",
            candle_close_ts="2026-12-28T09:15:00+05:30", preset_id=7,
            timeframe="10min", signal_id="s-1", side="SELL",
            signal_stage="CONFIRMED", ranked_winner_id=7,
            stability_status="OFF",
            performance_eligibility_result=Eligibility.INSUFFICIENT,
            risk_approved=False, action=ACTION_BLOCK,
            reason_codes=("STABILITY_NOT_ACTIVE",
                          "PERFORMANCE_NOT_ELIGIBLE_INSUFFICIENT"),
        )
        assert d.ranked_winner_id == 7
        assert d.action == ACTION_BLOCK
        event = d.to_event(scan_id=129)
        assert event["ranked_winner"] is True
        assert event["authorized"] is False
        assert event["decision"] == ACTION_BLOCK
        # The event is JSON-serializable (plan §10 observability).
        json.dumps(event)

    def test_ranked_winner_flag_false_for_other_presets(self):
        d = build_decision(
            run_id="r", symbol="N", candle_close_ts="t", preset_id=14,
            timeframe=None, signal_id=None, side=None, signal_stage="DETECTED",
            ranked_winner_id=3, stability_status="OBSERVE",
            performance_eligibility_result=Eligibility.INSUFFICIENT,
            risk_approved=True, action=ACTION_BLOCK, reason_codes=("X",),
        )
        assert d.to_event()["ranked_winner"] is False

    def test_decision_is_frozen(self):
        d = Decision(
            run_id="r", symbol="N", candle_close_ts="t", preset_id=None,
            timeframe=None, signal_id=None, side=None, signal_stage="",
            ranked_winner_id=None, stability_status="",
            performance_eligibility=Eligibility.INSUFFICIENT,
            risk_approved=False, action=ACTION_BLOCK,
        )
        with pytest.raises(Exception):
            d.action = ACTION_ALLOW  # type: ignore[misc]
