"""Integration tests for the sweep-level decision gate v2 (plan §3/§5/§10).

These exercise ``SweepDecisionV2Mixin._apply_decision_gate_v2`` against a
synthetic ranked comparison frame, covering:

* flag-off no-op (legacy reporting untouched);
* OFF / INSUFFICIENT presets never authorize - but stay ranked (reporting);
* ACTIVE + ELIGIBLE + signals authorizes (ALLOW);
* qualified TF separate from the research best TF (WAIT below the floor);
* breaker state (kill switch) blocks new entries;
* one JSON decision event per row.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from trading_engine.engine.sweep_decision_v2 import (
    ANNOTATION_COLUMNS,
    SweepDecisionV2Mixin,
)
from trading_engine.models import BacktestConfig


class _Sweep(SweepDecisionV2Mixin):
    def __init__(self, now):
        self._now_ts = now

    def _now(self):
        return self._now_ts


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31",
        **overrides,
    )


def _rows():
    return pd.DataFrame([
        {
            "preset": 33, "label": "A", "status": "ACTIVE",
            "best_tf": "5min", "export_dir": "", "closed_trades": 30,
            "pf_20": 1.6, "expectancy_20": 8.0, "loss_streak": 1,
            "total_signals": 4, "open_positions": 1,
            "open_unrealized_pnl": 0.0, "smoothed_score": 40.0,
        },
        {
            "preset": 7, "label": "B", "status": "OFF",
            "best_tf": "10min", "export_dir": "", "closed_trades": 2,
            "pf_20": 0.0, "expectancy_20": -93.0, "loss_streak": 2,
            "total_signals": 1, "open_positions": 0,
            "open_unrealized_pnl": 0.0, "smoothed_score": -3.3,
        },
        {
            "preset": 14, "label": "C", "status": "ACTIVE",
            "best_tf": "1min", "export_dir": "", "closed_trades": 0,
            "pf_20": 0.0, "expectancy_20": 0.0, "loss_streak": 0,
            "total_signals": 2, "open_positions": 0,
            "open_unrealized_pnl": 0.0, "smoothed_score": 0.0,
        },
    ])


class TestFlagOff:
    def test_flag_off_is_noop(self, tmp_path):
        df = _rows()
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(), str(tmp_path))
        assert not any(c in df.columns for c in ANNOTATION_COLUMNS)


class TestGate:
    def test_off_preset_ranked_but_blocked(self, tmp_path):
        df = _rows()
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True), str(tmp_path))
        off_row = df[df["preset"] == 7].iloc[0]
        assert off_row["performance_eligibility"] == "OFF"
        assert off_row["authorized"] is False
        assert off_row["decision_action"] == "BLOCK"
        assert "STABILITY_NOT_ACTIVE" in off_row["decision_reason_codes"]

    def test_zero_trade_active_preset_is_insufficient(self, tmp_path):
        df = _rows()
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True), str(tmp_path))
        row = df[df["preset"] == 14].iloc[0]
        assert row["performance_eligibility"] == "INSUFFICIENT"
        assert row["authorized"] is False
        # ACTIVE label does NOT imply eligibility (plan §3 invariant 5).
        assert row["status"] == "ACTIVE"

    def test_eligible_active_preset_allows(self, tmp_path):
        df = _rows()
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True), str(tmp_path))
        row = df[df["preset"] == 33].iloc[0]
        assert row["performance_eligibility"] == "ELIGIBLE"
        assert row["authorized"] is True
        assert row["decision_action"] == "ALLOW"
        assert row["ranked_winner"] is True

    def test_events_written_per_row(self, tmp_path):
        df = _rows()
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True), str(tmp_path), run_id="run_1")
        import json
        import os
        path = os.path.join(str(tmp_path), "decision_events", "run_1.jsonl")
        assert os.path.isfile(path)
        with open(path, encoding="utf-8") as fh:
            events = [json.loads(ln) for ln in fh if ln.strip()]
        assert len(events) == 3
        assert events[0]["ranked_winner"] is True
        assert events[0]["authorized"] is True
        assert events[1]["decision"] == "BLOCK"

    def test_kill_switch_blocks_entries(self, tmp_path):
        from trading_engine.risk.entry_breakers import BreakerState, save_breaker_state
        import os
        save_breaker_state(
            os.path.join(str(tmp_path), "entry_breakers.json"),
            BreakerState(kill_switch=True, kill_reason="daily_loss"),
        )
        df = _rows()
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True), str(tmp_path))
        row = df[df["preset"] == 33].iloc[0]
        assert row["authorized"] is False
        # The CSV-facing column is a "|"-flattened string.
        assert "KILL_SWITCH" in str(row["decision_reason_codes"])


class TestQualifiedTf:
    def _write_trades(self, tmp_path, preset, tf, n_closed, n_open=0):
        import os
        export_dir = os.path.join(str(tmp_path), f"preset{preset}")
        os.makedirs(export_dir, exist_ok=True)
        rows = []
        for i in range(n_closed):
            rows.append({"entry_time": f"2026-12-28 09:{15+i:02d}:00",
                         "exit_time": f"2026-12-28 10:{15+i:02d}:00",
                         "pnl": 10.0})
        for i in range(n_open):
            rows.append({"entry_time": f"2026-12-28 11:{i:02d}:00",
                         "exit_time": "", "pnl": 0.0})
        pd.DataFrame(rows).to_csv(
            os.path.join(export_dir, f"trades_{tf}.csv"), index=False)
        return export_dir

    def test_best_tf_qualifies(self, tmp_path):
        export_dir = self._write_trades(tmp_path, 33, "5min", 25)
        df = _rows()
        df.loc[df["preset"] == 33, "export_dir"] = export_dir
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True, qualified_tf_v2=True),
            str(tmp_path))
        row = df[df["preset"] == 33].iloc[0]
        assert row["best_available_tf"] == "5min"
        assert row["qualified_tf"] == "5min"

    def test_best_tf_below_floor_waits(self, tmp_path):
        export_dir = self._write_trades(tmp_path, 33, "5min", 5)
        df = _rows()
        df.loc[df["preset"] == 33, "export_dir"] = export_dir
        _Sweep(datetime(2026, 12, 28, 9, 15))._apply_decision_gate_v2(
            df, _cfg(decision_gate_v2=True, qualified_tf_v2=True),
            str(tmp_path))
        row = df[df["preset"] == 33].iloc[0]
        assert row["best_available_tf"] == "5min"   # research answer kept
        assert row["qualified_tf"] is None           # execution answer: WAIT
        assert row["authorized"] is False
        assert row["decision_action"] == "WAIT"
        assert "QUALIFIED_TF_NONE" in row["decision_reason_codes"]
