"""Section 18 unit tests: latency percentiles, operational metrics, shadow mode.

Covers 18.8 (latency P50/P95/P99 - measured, never claimed without samples),
18.12 (operational monitoring snapshot + structured log) and 18.14 (shadow
baseline-vs-improved comparison with explicit parity reporting).
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from trading_engine.monitoring.candidate_audit import (
    CANDIDATE_AUDIT_FIELDS,
    CandidateAuditWriter,
    build_audit_record,
    make_candidate_id,
    normalize_direction,
)
from trading_engine.monitoring.latency import LatencyMonitor
from trading_engine.monitoring.operational import OperationalMonitor
from trading_engine.monitoring.shadow import (
    ShadowModeComparator,
    _norm_signal,
    baseline_signals_from_state,
)


class TestLatencyMonitor:
    def test_percentiles(self):
        m = LatencyMonitor()
        for v in range(1, 6):
            m.record("decision_ms", float(v))
        stats = m.percentiles("decision_ms")
        assert stats["samples"] == 5 and stats["count"] == 5
        assert stats["p50"] == pytest.approx(3.0)
        assert stats["p95"] == pytest.approx(4.8)
        assert stats["p99"] == pytest.approx(4.96)
        assert stats["min"] == 1.0 and stats["max"] == 5.0
        assert stats["mean"] == pytest.approx(3.0)

    def test_empty_stage(self):
        m = LatencyMonitor()
        stats = m.percentiles("order_route_ms")
        assert stats["samples"] == 0 and stats["p50"] is None

    def test_ignores_nan_and_non_numeric(self):
        m = LatencyMonitor()
        m.record("decision_ms", float("nan"))
        m.record("decision_ms", None)
        m.record("decision_ms", "bad")
        assert m.percentiles("decision_ms")["samples"] == 0

    def test_single_sample(self):
        m = LatencyMonitor()
        m.record("decision_ms", 7.0)
        stats = m.percentiles("decision_ms")
        assert stats["p50"] == 7.0 and stats["p99"] == 7.0


class TestOperationalMonitor:
    def test_snapshot_structure(self):
        mon = OperationalMonitor(mode="PAPER", data_mode="LIVE",
                                 execution_mode="paper", paper_trading=True,
                                 live_orders_enabled=False)
        mon.record_latency("decision_ms", 1.5)
        mon.increment("signals_blocked_stale_feed")
        snap = mon.snapshot()
        assert snap["mode"] == "PAPER"
        assert snap["paper_trading"] is True
        assert snap["live_orders_enabled"] is False
        assert snap["feed_health"]["state"] == "HEALTHY"
        assert snap["feed_health"]["positions_preserved"] is True
        assert snap["counters"]["signals_blocked_stale_feed"] == 1
        assert snap["latency"]["decision_ms"]["samples"] == 1

    def test_write_snapshot_atomic_json(self, tmp_path):
        mon = OperationalMonitor(mode="PAPER", data_mode="LIVE",
                                 execution_mode="paper")
        path = tmp_path / "ops.json"
        mon.write_snapshot(str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["mode"] == "PAPER"
        assert not (tmp_path / "ops.json.tmp").exists()

    def test_feed_state_change_logged(self):
        transitions = []
        mon = OperationalMonitor(
            mode="PAPER", data_mode="LIVE", execution_mode="paper",
            stale_timeout_sec=30.0,
            clock=_FakeClock().now,
            logger=transitions.append,
        )
        mon.health.on_disconnect()
        assert mon.counter("feed_state_transitions") == 1
        assert any("STALE" in msg and "positions_preserved=True" in msg
                   for msg in transitions)


class _FakeClock:
    def __init__(self):
        import pandas as pd
        from trading_engine.utils.timezone import IST
        self._ts = pd.Timestamp("2026-12-21 09:30").tz_localize(IST)

    def now(self):
        return self._ts


class TestShadowMode:
    def _baseline(self):
        return [
            {"signal_id": "b1", "direction": "LONG", "timeframe": "1min",
             "timestamp": "2026-12-21 09:16:00+05:30", "price": 101.0},
            {"signal_id": "b2", "direction": "SHORT", "timeframe": "1min",
             "timestamp": "2026-12-21 09:20:00+05:30", "price": 99.0},
        ]

    def test_match_baseline_only_candidate_only(self, tmp_path):
        comp = ShadowModeComparator(str(tmp_path / "shadow"))
        baseline = self._baseline()
        candidate = [
            {"signal_id": "c1", "direction": "LONG", "timeframe": "1min",
             "timestamp": "2026-12-21 09:16:00+05:30", "price": 101.0},
            {"signal_id": "c2", "direction": "LONG", "timeframe": "1min",
             "timestamp": "2026-12-21 09:30:00+05:30", "price": 103.0},
        ]
        summary = comp.compare(baseline, candidate, window="w")
        assert summary.matched == 1
        assert summary.baseline_only == 1
        assert summary.candidate_only == 1
        assert summary.parity_rate == pytest.approx(0.5)
        assert summary.baseline_only_ids == ["b2"]
        assert summary.candidate_only_ids == ["c2"]
        assert (tmp_path / "shadow" / "shadow_comparison.jsonl").exists()
        assert (tmp_path / "shadow" / "shadow_summary.json").exists()
        assert comp.latest_summary()["matched"] == 1

    def test_price_mismatch_flagged(self, tmp_path):
        comp = ShadowModeComparator(str(tmp_path / "shadow"))
        baseline = self._baseline()
        candidate = [
            {"signal_id": "c1", "direction": "LONG", "timeframe": "1min",
             "timestamp": "2026-12-21 09:16:00+05:30", "price": 108.0},
        ]
        summary = comp.compare(baseline, candidate, window="w")
        assert summary.matched == 1
        assert summary.price_mismatches == 1
        assert summary.price_mismatch_details[0]["delta"] == pytest.approx(7.0)

    def test_baseline_extraction_from_state(self):
        state = {
            "open_positions": [{"entry_time": "t1", "entry_price": 101.0,
                                "direction": "BUY", "best_tf": "1min"}],
            "closed_positions": [{"entry_time": "t2", "entry_price": 99.0,
                                  "direction": "SELL", "best_tf": "1min"}],
            "executed_signals": [{"key": "2026-12-21 09:16|BUY|101.0",
                                  "best_tf": "1min"}],
        }
        sigs = baseline_signals_from_state(state)
        assert len(sigs) == 3
        assert sigs[0]["state"] == "OPEN" and sigs[0]["direction"] == "LONG"
        assert sigs[1]["state"] == "CLOSED" and sigs[1]["direction"] == "SHORT"
        assert sigs[2]["state"] == "CONFIRMED" and sigs[2]["price"] == "101.0"

    def test_norm_signal_keeps_six_field_signature(self):
        raw = {
            "signal_id": "s1", "side": "BUY", "best_tf": "1min",
            "entry_time": "2026-12-21 09:16:00+05:30",
            "entry_price": "101.5", "state": "confirmed",
            "extra_unrelated": "ignored",
        }
        norm = _norm_signal(raw)
        assert list(norm.keys()) == [
            "signal_id", "direction", "timeframe", "timestamp", "price", "state"
        ]
        assert norm["direction"] == "LONG"
        assert norm["timeframe"] == "1min"
        assert norm["price"] == pytest.approx(101.5)
        assert norm["state"] == "CONFIRMED"
        assert norm["timestamp"] == pd.Timestamp(
            "2026-12-21 09:16:00+05:30"
        )
        # The comparator still consumes the 6-field normalized shape.
        assert set(norm) == {
            "signal_id", "direction", "timeframe", "timestamp", "price", "state"
        }


class TestCandidateAuditContract:
    def test_audit_fields_exact_order(self):
        assert list(CANDIDATE_AUDIT_FIELDS) == [
            "candidate_id", "instrument", "timeframe", "bar_end",
            "entry_method", "candidate_direction", "raw_pattern",
            "pattern_eligible", "execution_alignment", "htf_alignment",
            "regime_alignment", "chop_veto", "market_state",
            "early_entry_state", "signal_stage", "hard_gate_passed",
            "signal_executable", "legacy_signal", "proposed_signal",
            "signal_block_reason", "feature_available_at",
        ]
        assert len(CANDIDATE_AUDIT_FIELDS) == 21

    def test_candidate_id_is_deterministic_and_normalizes_direction(self):
        ts = "2026-12-21 09:16:00+05:30"
        cid = make_candidate_id("NIFTY", "1min", ts, 1, "CANDLE_PATTERN")
        assert cid.startswith("CAND-")
        assert len(cid) == len("CAND-") + 16
        assert cid == make_candidate_id(
            "NIFTY", "1min", ts, "LONG", "CANDLE_PATTERN"
        )
        assert cid == make_candidate_id(
            "NIFTY", "1min", ts, "+1", "CANDLE_PATTERN"
        )
        assert cid != make_candidate_id(
            "NIFTY", "1min", ts, -1, "CANDLE_PATTERN"
        )
        assert cid != make_candidate_id(
            "NIFTY", "1min", ts, 1, "PULLBACK"
        )
        # Distinct prefix from early-entry EE- ids.
        assert not cid.startswith("EE-")
        assert normalize_direction("SELL") == "-1"
        assert normalize_direction(None) == ""
        # Optional disambiguator keeps the id deterministic and distinct.
        dis = make_candidate_id(
            "NIFTY", "1min", ts, 1, "CANDLE_PATTERN", disambiguator="row-2"
        )
        assert dis.startswith("CAND-") and dis != cid
        assert dis == make_candidate_id(
            "NIFTY", "1min", ts, 1, "CANDLE_PATTERN", disambiguator="row-2"
        )

    def test_build_audit_record_and_writer_roundtrip(self, tmp_path):
        ts = pd.Timestamp("2026-12-21 09:16:00+05:30")
        rec = build_audit_record(
            instrument="NIFTY",
            timeframe="1min",
            bar_end=ts,
            entry_method="CANDLE_PATTERN",
            candidate_direction=1,
            raw_pattern="Bullish Pin Bar",
            pattern_eligible=True,
            execution_alignment="ALIGNED",
            htf_alignment="ALIGNED",
            regime_alignment="ALIGNED",
            chop_veto=False,
            market_state="STRONG_UPTREND",
            early_entry_state="",
            signal_stage="STRONG",
            hard_gate_passed=True,
            signal_executable=True,
            legacy_signal=1,
            proposed_signal=1,
            signal_block_reason="",
        )
        assert list(rec.keys()) == list(CANDIDATE_AUDIT_FIELDS)
        assert rec["candidate_id"] == make_candidate_id(
            "NIFTY", "1min", ts, 1, "CANDLE_PATTERN"
        )
        assert rec["bar_end"] == str(ts)
        assert rec["feature_available_at"] == str(ts)
        # Timestamp strings survive JSON serialization.
        json.dumps(rec)

        writer = CandidateAuditWriter(str(tmp_path / "audit"))
        writer.write(rec)
        writer.write(rec)
        rows = writer.read_all()
        assert len(rows) == 2
        assert list(rows[0].keys()) == list(CANDIDATE_AUDIT_FIELDS)
        assert rows[0]["candidate_id"] == rec["candidate_id"]
        assert rows[0]["signal_stage"] == "STRONG"
        raw_text = (
            tmp_path / "audit" / "candidate_audit.jsonl"
        ).read_text(encoding="utf-8")
        assert len([line for line in raw_text.splitlines() if line.strip()]) == 2
