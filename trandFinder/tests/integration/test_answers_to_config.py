"""Integration: the answers file drives the exact Quick-Live configuration."""

from __future__ import annotations

import pytest


@pytest.mark.integration
def test_answers_produce_expected_quick_live_config(
    collect_with_answers, collect_answers, monkeypatch
) -> None:
    # The live envelope now turns trailing stop / partial exits ON by default
    # (they are prompt-gated OFF in the interactive flow). Pin the prompt-level
    # contract here; the live-envelope defaults are covered elsewhere.
    monkeypatch.setenv("LIVE_TRAILING_STOP", "0")
    monkeypatch.setenv("LIVE_PARTIAL_EXITS", "0")
    cfg = collect_with_answers(list(collect_answers))
    assert cfg.symbol == "NIFTY"
    assert cfg.data_source == "dhan_live_feed"
    assert cfg.live_feed_enabled is True
    assert cfg.live_feed_mode == "incremental"
    assert cfg.live_feed_warmup_days == 10
    assert cfg.live_feed_feed_mode == "full"
    assert cfg.live_feed_recompute_on == "bar_close"
    assert cfg.live_feed_run_until == "market_close"
    assert cfg.live_feed_trigger_tf == "1min"
    assert cfg.run_plan == "gradual"
    assert cfg.ema_fast_period == 9
    assert cfg.ema_slow_period == 15
    assert cfg.min_slope_degrees == 5.0
    assert cfg.run_all_presets is True
    assert cfg.preset_key == "1"
    assert cfg.preset_label == "Balanced (recommended)"
    assert cfg.min_trades_for_ranking == 5
    assert cfg.allow_long is True and cfg.allow_short is True
    assert cfg.evaluation_mode == "both"
    assert cfg.quantity == 1
    assert cfg.initial_capital == 100000.0
    assert cfg.live_mode is True
    assert cfg.today_only is True

    # Trade improvement features from the answers.
    assert cfg.trailing_stop["enabled"] is False
    assert cfg.breakeven_stop["enabled"] is False
    assert cfg.volume_filter["enabled"] is True
    assert cfg.volume_filter["volume_sma_period"] == 20
    assert cfg.volume_filter["volume_multiplier"] == 1.2
    assert cfg.partial_exits["enabled"] is False
    assert cfg.stagnation_exit_enabled is False
    # The prompt answer is "n", but the live envelope re-enables cooldown
    # (2 bars) for every regular preset - preserved behaviour.
    assert cfg.cooldown_enabled is True
    assert cfg.cooldown_bars == 2

    # Enhanced entry methods from the answers.
    assert cfg.allow_crossover_entry is True
    assert cfg.crossover_min_slope == 5.0
    assert cfg.allow_pullback_entry is True
    assert cfg.pullback_max_distance_atr == 0.5
    assert cfg.allow_breakout_entry is True
    assert cfg.breakout_lookback_bars == 5
    assert cfg.allow_pattern_free_entry is True
    assert cfg.pattern_free_strength_mult == 1.5
    assert cfg.pattern_free_allowed_timeframes == ["1min", "2min"]
    assert cfg.pattern_free_max_extension_atr == 1.5
    assert cfg.pattern_free_momentum_lead is True
    assert cfg.blocked_patterns == []

    # Live envelope from apply_preset_feature_overrides(preset 1, live=True).
    assert cfg.regime_detection_enabled is True
    assert cfg.chop_veto_enabled is True
    assert cfg.max_same_direction_losses >= 2
    assert cfg.direction_lock_minutes >= 60


@pytest.mark.integration
def test_answers_path_not_found_preserves_original_behaviour(
    collect_with_answers, collect_answers, monkeypatch, tmp_path
):
    """The canonical answers give a CWD-relative template path; the original
    flow prints 'File not found' and continues WITHOUT the advanced target
    config. The extracted engine must preserve exactly that behaviour."""
    # Per-preset target profiles post-date this contract: disable them so the
    # "template not found -> empty targets" behavior stays the test target.
    monkeypatch.setenv("LIVE_TARGET_PROFILES", "0")
    monkeypatch.setenv("LIVE_REGIME_TARGET_SCALING", "0")
    monkeypatch.chdir(tmp_path)  # no max_target_template.json at CWD
    cfg = collect_with_answers(list(collect_answers))
    assert cfg.multiple_take_profit == {}
    assert cfg.trailing_target == {}
    assert cfg.dynamic_targets == {}
    assert cfg.target_ranges_per_timeframe == {}
    assert cfg.max_target_per_timeframe == {}


@pytest.mark.integration
def test_data_source_prompt_is_live_only(collect_with_answers, collect_answers) -> None:
    """The historical-REST option is gone, but the prompt still consumes
    exactly one answer line so the original answers file keeps working.
    Whatever value is fed, the engine is live-feed only."""
    # Original answers file answers "2" - works.
    cfg = collect_with_answers(list(collect_answers))
    assert cfg.live_feed_enabled is True
    assert cfg.data_source == "dhan_live_feed"

    # Even answering "1" (the old historical choice) selects the live feed.
    answers = list(collect_answers)
    answers[1] = "1"
    cfg2 = collect_with_answers(answers)
    assert cfg2.live_feed_enabled is True
    assert cfg2.data_source == "dhan_live_feed"


@pytest.mark.integration
def test_single_preset_flow_config(collect_with_answers, collect_answers) -> None:
    """A preset-10 answers flow must produce preset-10 risk values."""
    answers = list(collect_answers)
    answers[13] = "10"  # preset selector
    cfg = collect_with_answers(answers)
    assert cfg.run_all_presets is False
    assert cfg.preset_label == "Quick Profit Lock"
    assert cfg.use_atr_sl_tp is True
    # Live stop floor widened 0.6 -> 1.0 and scaled TP 0.9 -> 1.5.
    assert cfg.atr_sl_mult == 1.0
    assert cfg.atr_tp_mult == 1.5
    assert cfg.risk_reward_ratio == 1.5
    assert cfg.high_winrate_mode is False
