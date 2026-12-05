"""Tests for the live risk guard: stop floor, regime envelope, edge gate."""

import pytest

from src.application import Application
from src.models import BacktestConfig
from src.services.trade_executor import TradeExecutor
from src.ui.input_handler import apply_preset_feature_overrides


def _cfg(**overrides):
    defaults = dict(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02")
    defaults.update(overrides)
    return BacktestConfig(**defaults)


class _FakeRepo:
    def place_order(self, **kwargs):
        return {}

    def cancel_order(self, oid):
        pass

    def get_order_status(self, oid):
        return {}


class TestLiveStopFloor:
    def test_live_preset_14_widened_and_tp_scaled(self, monkeypatch):
        monkeypatch.delenv("LIVE_MIN_ATR_SL_MULT", raising=False)
        cfg = _cfg(
            use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75,
            high_winrate_mode=True, live_mode=True,
        )
        out = apply_preset_feature_overrides(cfg, "14", live=True)
        assert out.atr_sl_mult == pytest.approx(1.0)
        assert out.atr_tp_mult == pytest.approx(1.5)

    def test_floor_is_env_tunable(self, monkeypatch):
        monkeypatch.setenv("LIVE_MIN_ATR_SL_MULT", "1.25")
        cfg = _cfg(use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75)
        out = apply_preset_feature_overrides(cfg, "14", live=True)
        assert out.atr_sl_mult == pytest.approx(1.25)
        assert out.atr_tp_mult == pytest.approx(1.875)

    def test_non_live_run_is_untouched(self, monkeypatch):
        monkeypatch.setenv("LIVE_MIN_ATR_SL_MULT", "1.25")
        cfg = _cfg(use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75)
        out = apply_preset_feature_overrides(cfg, "14", live=False)
        assert out.atr_sl_mult == pytest.approx(0.5)
        assert out.atr_tp_mult == pytest.approx(0.75)

    def test_live_envelope_enables_regime_and_loss_locks(self):
        cfg = _cfg(use_atr_sl_tp=True, atr_sl_mult=1.0, atr_tp_mult=1.5)
        out = apply_preset_feature_overrides(cfg, "1", live=True)
        assert out.regime_detection_enabled is True
        assert out.regime_router_enabled is True
        assert out.regime_require_valid_entry is False
        assert out.regime_scalp_only_in_range is False
        assert out.trend_engine_enabled is False
        assert out.chop_veto_enabled is True
        assert out.max_same_direction_losses == 2
        assert out.direction_lock_minutes == 60
        assert out.cooldown_enabled is True
        assert out.cooldown_bars == 2
        assert out.mtf_anchor_1m_primary == "5min"
        assert out.mtf_anchor_1m_secondary == "15min"

    def test_preset_32_keeps_trend_engine(self):
        cfg = _cfg(use_atr_sl_tp=True, atr_sl_mult=1.8, atr_tp_mult=5.0)
        out = apply_preset_feature_overrides(cfg, "32", live=True)
        assert out.trend_engine_enabled is True
        assert out.regime_require_valid_entry is True
        assert out.regime_scalp_only_in_range is True
        assert out.trend_sl_atr_mult == pytest.approx(1.8)


class TestTrendRunnerPreset:
    def test_preset_33_registered_with_wide_sl_and_no_fixed_tp(self):
        from src.ui.input_handler import RR_PRESETS

        label, _desc, sl, tp, rr, use_atr, high_wr = RR_PRESETS["33"]
        assert label == "Trend Runner"
        assert sl == pytest.approx(1.8)
        assert tp == pytest.approx(20.0)
        assert rr == pytest.approx(20.0 / 1.8, rel=1e-3)
        assert use_atr is True
        assert high_wr is False

    def test_preset_33_enables_atr_trailing_and_no_fixed_tp(self):
        cfg = _cfg(
            use_atr_sl_tp=True, atr_sl_mult=1.8, atr_tp_mult=20.0,
            risk_reward_ratio=11.11,
        )
        out = apply_preset_feature_overrides(cfg, "33", live=True)
        assert out.trend_engine_enabled is True
        assert out.trend_sl_atr_mult == pytest.approx(1.8)
        assert out.trend_trail_atr_mult == pytest.approx(1.5)
        assert out.trend_breakeven_atr == pytest.approx(2.0)
        assert out.trend_tp_atr_mult == pytest.approx(20.0)
        assert out.atr_trail_all_engines is True
        assert out.atr_trail_mult_default == pytest.approx(1.5)
        assert out.atr_tp_mult == pytest.approx(20.0)

    @pytest.mark.parametrize("preset_key", ["8", "13", "15", "18", "23", "28", "30"])
    def test_wide_presets_get_atr_trailing(self, preset_key):
        out = apply_preset_feature_overrides(_cfg(), preset_key, live=False)
        assert out.atr_trail_all_engines is True
        assert out.atr_trail_mult_default == pytest.approx(1.5)
        assert out.atr_breakeven_mult_default == pytest.approx(2.0)


class TestAtrTrailSettings:
    def test_scalp_entry_uses_default_trail_when_enabled(self):
        from src.services.backtest_service import BacktestService

        cfg = _cfg(atr_trail_all_engines=True, atr_trail_mult_default=1.5)
        enabled, mult, be = BacktestService._atr_trail_settings(cfg, "scalp")
        assert enabled is True
        assert mult == pytest.approx(1.5)
        assert be == pytest.approx(1.0)

    def test_trend_entry_uses_trend_trail(self):
        from src.services.backtest_service import BacktestService

        cfg = _cfg(
            atr_trail_all_engines=False,
            trend_atr_trail_enabled=True,
            trend_trail_atr_mult=1.8,
            trend_breakeven_atr=1.2,
        )
        enabled, mult, be = BacktestService._atr_trail_settings(cfg, "trend")
        assert enabled is True
        assert mult == pytest.approx(1.8)
        assert be == pytest.approx(1.2)

    def test_scalp_entry_disabled_by_default(self):
        from src.services.backtest_service import BacktestService

        enabled, _, _ = BacktestService._atr_trail_settings(_cfg(), "scalp")
        assert enabled is False


class TestEdgeGate:
    def test_noise_winner_rejected(self, monkeypatch):
        monkeypatch.delenv("LIVE_MIN_PROFIT_FACTOR", raising=False)
        monkeypatch.delenv("LIVE_MIN_SMOOTHED_SCORE", raising=False)
        ok, reason = Application()._winner_passes_edge_gate(
            {"profit_factor": 1.01, "smoothed_score": 33.38}
        )
        assert ok is False
        assert "profit_factor" in reason

    def test_low_score_rejected(self, monkeypatch):
        monkeypatch.delenv("LIVE_MIN_PROFIT_FACTOR", raising=False)
        monkeypatch.delenv("LIVE_MIN_SMOOTHED_SCORE", raising=False)
        ok, reason = Application()._winner_passes_edge_gate(
            {"profit_factor": 1.5, "smoothed_score": 30.0}
        )
        assert ok is False
        assert "smoothed_score" in reason

    def test_strong_winner_passes(self):
        ok, reason = Application()._winner_passes_edge_gate(
            {"profit_factor": 1.5, "smoothed_score": 55.0}
        )
        assert ok is True
        assert reason == ""

    def test_thresholds_are_env_tunable(self, monkeypatch):
        monkeypatch.setenv("LIVE_MIN_PROFIT_FACTOR", "0")
        monkeypatch.setenv("LIVE_MIN_SMOOTHED_SCORE", "0")
        ok, _ = Application()._winner_passes_edge_gate(
            {"profit_factor": 1.01, "smoothed_score": 33.38}
        )
        assert ok is True


class TestExecutorEdgeGate:
    @pytest.fixture
    def executor(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EXECUTION_MODE", "paper")
        monkeypatch.delenv("LIVE_MIN_PROFIT_FACTOR", raising=False)
        monkeypatch.delenv("LIVE_MIN_SMOOTHED_SCORE", raising=False)
        return TradeExecutor(_FakeRepo(), state_dir=str(tmp_path / "state"))

    @staticmethod
    def _winner(**overrides):
        winner = {
            "smoothed_score": 80, "profit_factor": 2.0, "total_pnl": 5000,
            "preset": "1", "label": "test", "best_tf": "5min",
            "status": "ACTIVE", "size_multiplier": 1.0,
            "total_closed_pnl": 5000, "max_dd": 2000, "current_dd": 500,
            "pf_20": 2.0, "loss_streak": 0, "closed_trades": 20,
            "expectancy_20": 100,
        }
        winner.update(overrides)
        return winner

    def test_noise_winner_cannot_trade(self, executor):
        can_trade, reason = executor._can_trade(
            self._winner(profit_factor=1.01, smoothed_score=33.38)
        )
        assert can_trade is False
        assert "edge_filter" in reason

    def test_strong_winner_can_trade(self, executor):
        can_trade, _ = executor._can_trade(self._winner())
        assert can_trade is True

    def test_gate_can_be_disabled_with_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EXECUTION_MODE", "paper")
        monkeypatch.setenv("LIVE_MIN_PROFIT_FACTOR", "0")
        monkeypatch.setenv("LIVE_MIN_SMOOTHED_SCORE", "0")
        ex = TradeExecutor(_FakeRepo(), state_dir=str(tmp_path / "state2"))
        can_trade, reason = ex._can_trade(
            self._winner(profit_factor=1.01, smoothed_score=33.38)
        )
        assert can_trade is True, reason
