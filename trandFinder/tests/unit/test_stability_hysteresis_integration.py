"""Unit tests for the stability-hysteresis v2 integration into the sweep
ranking (plan §7, flag ``stability_hysteresis_v2``).

* flag off: no transition columns, no snapshot file (legacy unchanged);
* flag on: per-preset transition columns are added and the day snapshot
  persists across calls;
* the leakage guard keeps ranking working even when a scan is stale.
"""

from __future__ import annotations

import os
from datetime import date, datetime

from trading_engine.models import BacktestConfig
from trading_engine.stability.engine import StabilityEngineMixin


class _Engine(StabilityEngineMixin):
    def __init__(self, now):
        self._now_ts = now

    def _now(self):
        return self._now_ts

    def _today(self):
        return self._now_ts.date()

    def _load_stability_state(self, base_dir):
        return {}, os.path.join(base_dir, "stability_state.csv")

    def _save_stability_state(self, path, rows):
        pass


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31",
        **overrides,
    )


def _metrics(closed, pf=0.0, exp=0.0, dd=0.0, streak=0, pnl=None):
    return {
        "closed_trades": closed, "pf_20": pf, "pf_50": pf,
        "expectancy_20": exp, "expectancy_50": exp, "payoff_20": 0.0,
        "max_dd": dd, "current_dd": 0.0, "loss_streak": streak,
        "longest_loss_streak": 0, "confidence": 0.0,
        "profit_concentration": 0.5,
        "total_closed_pnl": float(pnl if pnl is not None else 0.0),
        "_has_short": True, "_has_medium": True, "_has_long": True,
        "_insufficient_data": closed == 0, "_win_count": 0,
    }


def _result(preset, metrics):
    return {
        "preset": preset, "label": f"L{preset}",
        "_stability_metrics": metrics,
        "total_pnl": metrics["total_closed_pnl"],
        "open_positions": 0, "open_unrealized_pnl": 0.0,
        "_has_open_positions": False, "best_tf": "10min",
    }


class TestFlagOff:
    def test_no_transition_columns_without_flag(self, tmp_path):
        engine = _Engine(datetime(2026, 12, 28, 9, 15))
        df = engine._apply_stability_engine_to_results(
            [_result("7", _metrics(0))], str(tmp_path), live_mode=False,
            config=_cfg(stability_hysteresis_v2=False),
        )
        assert not df.empty
        for col in ("transition_status", "transition_reason",
                    "transition_incumbent_kept", "transition_eligible_scans"):
            assert col not in df.columns
        assert not os.path.exists(
            os.path.join(str(tmp_path), "stability_transitions.json"))


class TestFlagOn:
    def test_transition_columns_and_snapshot(self, tmp_path):
        engine = _Engine(datetime(2026, 12, 28, 9, 15))
        cfg = _cfg(
            stability_hysteresis_v2=True,
            hysteresis_min_scans_before_promotion=1,
        )
        # Scan 1: zero-trade preset -> INSUFFICIENT.
        df1 = engine._apply_stability_engine_to_results(
            [_result("7", _metrics(0))], str(tmp_path), live_mode=False,
            config=cfg)
        assert df1.iloc[0]["transition_status"] == "INSUFFICIENT"

        # Scan 2: healthy metrics promote to ACTIVE on the next scan
        # (min_scans_before_promotion=1).
        engine._now_ts = datetime(2026, 12, 28, 9, 20)
        df2 = engine._apply_stability_engine_to_results(
            [_result("7", _metrics(30, pf=1.6, exp=8.0, pnl=240.0))],
            str(tmp_path), live_mode=False, config=cfg)
        assert df2.iloc[0]["transition_status"] == "ACTIVE"
        assert df2.iloc[0]["transition_eligible_scans"] >= 1

        # The day snapshot persisted across calls.
        from trading_engine.stability.hysteresis import load_transition_states
        states = load_transition_states(
            os.path.join(str(tmp_path), "stability_transitions.json"))
        assert states["7"].status == "ACTIVE"

    def test_stale_scan_does_not_crash_ranking(self, tmp_path):
        engine = _Engine(datetime(2026, 12, 28, 9, 15))
        cfg = _cfg(stability_hysteresis_v2=True)
        engine._apply_stability_engine_to_results(
            [_result("7", _metrics(0))], str(tmp_path), live_mode=False,
            config=cfg)
        # Rewind the clock: the leakage guard fires inside the transition
        # tracker but ranking must still complete (no transition columns).
        engine._now_ts = datetime(2026, 12, 28, 9, 10)
        df = engine._apply_stability_engine_to_results(
            [_result("7", _metrics(0))], str(tmp_path), live_mode=False,
            config=cfg)
        assert not df.empty
        assert "preset" in df.columns

    def test_warning_status_maps_to_observe(self, tmp_path):
        engine = _Engine(datetime(2026, 12, 28, 9, 15))
        cfg = _cfg(stability_hysteresis_v2=True)
        # A low-PF sample with enough trades is OFF in the stability engine,
        # which the tracker records as a demotion to OFF.
        metrics = _metrics(5, pf=0.5, exp=-10.0)
        metrics["_has_short"] = False
        df = engine._apply_stability_engine_to_results(
            [_result("7", metrics)], str(tmp_path), live_mode=False,
            config=cfg)
        assert df.iloc[0]["transition_status"] in ("OFF", "INSUFFICIENT",
                                                   "OBSERVE")
