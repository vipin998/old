"""Unit tests for Risk/Reward presets and live feature overrides."""

from __future__ import annotations

import pytest

from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.risk.presets import (
    RR_PRESETS,
    apply_preset_feature_overrides,
)


def _base(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02", **overrides
    )


def test_presets_are_valid_pairs() -> None:
    for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in RR_PRESETS.items():
        assert label and desc
        if key != "6":
            assert isinstance(p_sl, float) and isinstance(p_tp, float)
            assert isinstance(p_rr, float)
            assert p_sl > 0 and p_tp > 0 and p_rr > 0
            assert isinstance(p_use_atr, bool) and isinstance(p_high_wr, bool)


def test_custom_preset_skipped_by_sweep() -> None:
    assert RR_PRESETS["6"][2:] == (None, None, None, None, None)


def test_live_stop_floor_widens_tight_scalp() -> None:
    cfg = _base(use_atr_sl_tp=True, atr_sl_mult=0.6, atr_tp_mult=0.9)
    out = apply_preset_feature_overrides(cfg, "10", live=True)
    assert out.atr_sl_mult == pytest.approx(1.0)
    assert out.atr_tp_mult == pytest.approx(1.5)  # scaled to preserve R:R


def test_live_stop_floor_skips_wide_stops() -> None:
    cfg = _base(use_atr_sl_tp=True, atr_sl_mult=2.0, atr_tp_mult=3.0)
    out = apply_preset_feature_overrides(cfg, "13", live=True)
    assert out.atr_sl_mult == pytest.approx(2.0)
    assert out.atr_tp_mult == pytest.approx(3.0)


def test_live_envelope_applied_to_regular_presets(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_REGIME_ROUTER", raising=False)
    cfg = _base()
    out = apply_preset_feature_overrides(cfg, "1", live=True)
    assert out.regime_detection_enabled is True
    assert out.regime_router_enabled is True
    assert out.chop_veto_enabled is True
    assert out.trend_engine_enabled is False
    assert out.cooldown_enabled is True
    assert out.cooldown_bars == 2
    assert out.mtf_anchor_1m_primary == "5min"
    assert out.mtf_anchor_1m_secondary == "15min"
    assert out.breakout_use_fractal_levels is True
    assert out.pullback_require_established_trend is True
    # Loss lock never weakened below the live floor.
    assert out.max_same_direction_losses >= 2
    assert out.direction_lock_minutes >= 60


@pytest.mark.parametrize("value", ["0", "false", "no", "off"])
def test_live_regime_router_can_be_disabled(monkeypatch, value) -> None:
    monkeypatch.setenv("LIVE_REGIME_ROUTER", value)
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.regime_router_enabled is False
    # The rest of the live envelope stays intact.
    assert out.regime_detection_enabled is True
    assert out.chop_veto_enabled is True
    assert out.cooldown_enabled is True


def test_live_volume_filter_removed_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_VOLUME_FILTER", raising=False)
    cfg = _base(volume_filter={"enabled": True, "volume_sma_period": 20,
                               "volume_multiplier": 1.2})
    out = apply_preset_feature_overrides(cfg, "11", live=True)
    assert out.volume_filter["enabled"] is False
    # SMA period / multiplier are preserved for a future re-enable.
    assert out.volume_filter["volume_sma_period"] == 20
    assert out.volume_filter["volume_multiplier"] == 1.2


def test_live_volume_filter_can_be_re_enabled(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_VOLUME_FILTER", "1")
    cfg = _base(volume_filter={"enabled": True, "volume_sma_period": 20,
                               "volume_multiplier": 1.2})
    out = apply_preset_feature_overrides(cfg, "11", live=True)
    assert out.volume_filter["enabled"] is True


def test_live_slope_accel_removed_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_SLOPE_ACCEL_LOOKBACK", raising=False)
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.slope_acceleration_lookback == 0


def test_live_slope_accel_env_lookback(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_SLOPE_ACCEL_LOOKBACK", "3")
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.slope_acceleration_lookback == 3


def test_live_sideways_filter_relaxed_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_SIDEWAYS_FILTER", raising=False)
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.avoid_sideways_market is False


def test_live_sideways_filter_can_be_re_enabled(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_SIDEWAYS_FILTER", "1")
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.avoid_sideways_market is True


def test_non_live_keeps_sideways_default() -> None:
    out = apply_preset_feature_overrides(_base(), "11", live=False)
    assert out.avoid_sideways_market is True


@pytest.mark.parametrize("key", ["3", "7", "10", "14", "16", "19", "22", "27"])
def test_live_scalp_presets_scoped_to_fast_tfs(key) -> None:
    out = apply_preset_feature_overrides(_base(), key, live=True)
    assert out.selected_timeframes == [
        TimeFrame.M1, TimeFrame.M2, TimeFrame.M3, TimeFrame.M5,
    ]


def test_live_non_scalp_presets_keep_tf_scope() -> None:
    cfg = _base(selected_timeframes=[TimeFrame.M2, TimeFrame.M10])
    out = apply_preset_feature_overrides(cfg, "11", live=True)
    assert out.selected_timeframes == [TimeFrame.M2, TimeFrame.M10]


def test_live_ema_alignment_on_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_EMA_ALIGNMENT", raising=False)
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.require_ema_alignment is True


def test_live_ema_alignment_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_EMA_ALIGNMENT", "0")
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.require_ema_alignment is False


def test_live_min_trades_for_ranking_env_override(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_MIN_TRADES_FOR_RANKING", "1")
    out = apply_preset_feature_overrides(_base(min_trades_for_ranking=5), "11", live=True)
    assert out.min_trades_for_ranking == 1


def test_live_min_trades_for_ranking_keeps_config_default(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_MIN_TRADES_FOR_RANKING", raising=False)
    out = apply_preset_feature_overrides(_base(min_trades_for_ranking=5), "11", live=True)
    assert out.min_trades_for_ranking == 5


def test_live_regime_threshold_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_REGIME_ADX_TREND_MIN", "12.0")
    monkeypatch.setenv("LIVE_REGIME_DI_SPREAD_MIN", "0.02")
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.regime_adx_trend_min == pytest.approx(12.0)
    assert out.regime_di_spread_min == pytest.approx(0.02)


def test_live_regime_thresholds_keep_config_defaults(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_REGIME_ADX_TREND_MIN", raising=False)
    monkeypatch.delenv("LIVE_REGIME_DI_SPREAD_MIN", raising=False)
    cfg = _base(regime_adx_trend_min=22.0, regime_di_spread_min=0.05)
    out = apply_preset_feature_overrides(cfg, "11", live=True)
    assert out.regime_adx_trend_min == pytest.approx(22.0)
    assert out.regime_di_spread_min == pytest.approx(0.05)


@pytest.mark.parametrize("key", ["3", "7", "10", "14", "16", "19", "22", "27"])
def test_live_scalp_presets_get_relaxed_tf_suitability(key, monkeypatch) -> None:
    monkeypatch.delenv("LIVE_TF_MIN_TP_SL", raising=False)
    out = apply_preset_feature_overrides(_base(), key, live=True)
    # Post-floor TP/SL for these presets is 1.25-1.43; the 1.2 floor lets
    # them run on sub-10min TFs instead of being skipped everywhere.
    assert out.tf_suitability_min_tp_sl_ratio == pytest.approx(1.2)


def test_live_non_scalp_presets_keep_tf_suitability_default(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_TF_MIN_TP_SL", raising=False)
    out = apply_preset_feature_overrides(_base(), "11", live=True)
    assert out.tf_suitability_min_tp_sl_ratio == pytest.approx(1.5)


def test_live_tf_min_tp_sl_env_override(monkeypatch) -> None:
    monkeypatch.setenv("LIVE_TF_MIN_TP_SL", "1.1")
    out = apply_preset_feature_overrides(_base(), "7", live=True)
    assert out.tf_suitability_min_tp_sl_ratio == pytest.approx(1.1)


def test_non_live_keeps_volume_and_accel(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_VOLUME_FILTER", raising=False)
    monkeypatch.delenv("LIVE_SLOPE_ACCEL_LOOKBACK", raising=False)
    cfg = _base(volume_filter={"enabled": True, "volume_sma_period": 20,
                               "volume_multiplier": 1.2})
    out = apply_preset_feature_overrides(cfg, "11", live=False)
    assert out.volume_filter["enabled"] is True
    assert out.slope_acceleration_lookback == 2  # untouched off-live


def test_live_envelope_respects_explicit_risk_lock() -> None:
    cfg = _base(max_same_direction_losses=5, direction_lock_minutes=120)
    out = apply_preset_feature_overrides(cfg, "1", live=True)
    assert out.max_same_direction_losses == 5
    assert out.direction_lock_minutes == 120


def test_preset_32_trend_ignition() -> None:
    cfg = _base(atr_sl_mult=1.8, atr_tp_mult=5.0)
    out = apply_preset_feature_overrides(cfg, "32", live=True)
    assert out.trend_engine_enabled is True
    assert out.regime_scalp_only_in_range is True
    assert out.regime_require_valid_entry is True
    assert out.mtf_anchor_1m_primary == "5min"
    assert out.mtf_strength_mode == "rolling"
    assert out.mtf_slope_mode == "atr"


def test_preset_33_trend_runner() -> None:
    cfg = _base(atr_sl_mult=1.8, atr_tp_mult=20.0)
    out = apply_preset_feature_overrides(cfg, "33", live=True)
    assert out.trend_engine_enabled is True
    assert out.atr_trail_all_engines is True
    assert TimeFrame.M3 not in out.selected_timeframes
    assert TimeFrame.M1 in out.selected_timeframes


def test_preset_34_ride_the_trend() -> None:
    out = apply_preset_feature_overrides(_base(), "34", live=True)
    assert out.ride_trend_mode is True
    assert out.trend_engine_enabled is False
    assert out.sl_buffer_mult == pytest.approx(0.15)


def test_non_live_keeps_original_behaviour() -> None:
    cfg = _base(use_atr_sl_tp=True, atr_sl_mult=0.6, atr_tp_mult=0.9)
    out = apply_preset_feature_overrides(cfg, "10", live=False)
    assert out.atr_sl_mult == pytest.approx(0.6)  # no live floor off-live
    assert out.regime_detection_enabled is False  # no live envelope off-live
