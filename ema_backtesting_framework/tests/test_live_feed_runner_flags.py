"""Tests for the headless live-feed runner CLI flags (no feed connection)."""

import sys
from unittest.mock import patch

import pytest

from runners import live_feed_backtest as runner


def _config(argv):
    with patch.object(sys, "argv", ["live_feed_backtest.py", *argv]):
        with patch.object(runner, "Application") as app_cls:
            runner.main()
    return app_cls.return_value.run_live_feed_backtest.call_args[0][0]


def test_side_target_template_and_trailing_flags():
    cfg = _config([
        "--side", "sell",
        "--preset", "2",
        "--timeframes", "5m",
        "--target-template", "config/max_target_template.json",
        "--trailing",
        "--trail-after", "0.002",
        "--trail-distance", "0.0015",
    ])

    assert cfg.allow_long is False
    assert cfg.allow_short is True
    assert cfg.preset_key == "2"
    assert [tf.value for tf in cfg.selected_timeframes] == ["5min"]
    assert cfg.trailing_stop == {
        "enabled": True,
        "trail_after_profit_pct": 0.002,
        "trail_distance_pct": 0.0015,
    }
    assert cfg.dynamic_targets.get("enabled") is True
    assert cfg.multiple_take_profit.get("enabled") is True
    assert cfg.validation_rules.get("max_target_to_sl_ratio") == 10.0


@pytest.mark.parametrize("value", ["1.5", "0.5", "0.1"])
def test_invalid_trailing_fraction_is_rejected(value):
    with pytest.raises(SystemExit):
        _config(["--trailing", "--trail-after", value])


def test_file_backed_replay_and_crossover_flags(tmp_path):
    warm = tmp_path / "warmup_1m.csv"
    bars = tmp_path / "bars_1m.csv"
    header = "datetime,open,high,low,close,volume,volume_quality\n"
    warm.write_text(header, encoding="utf-8")
    bars.write_text(header, encoding="utf-8")

    cfg = _config([
        "--replay-date", "2026-11-11",
        "--replay-warmup-file", str(warm),
        "--replay-bars-file", str(bars),
        "--crossover-entry",
        "--crossover-min-slope", "12.5",
    ])

    assert cfg.replay_warmup_file == str(warm)
    assert cfg.replay_bars_file == str(bars)
    assert cfg.allow_crossover_entry is True
    assert cfg.crossover_min_slope == 12.5


def test_replay_input_files_must_exist(tmp_path):
    with pytest.raises(SystemExit):
        _config([
            "--replay-date", "2026-11-11",
            "--replay-bars-file", str(tmp_path / "missing.csv"),
        ])


def test_replay_input_files_require_replay_date(tmp_path):
    bars = tmp_path / "bars_1m.csv"
    bars.write_text(
        "datetime,open,high,low,close,volume,volume_quality\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        _config(["--replay-bars-file", str(bars)])


def test_legacy_entries_bundle():
    cfg = _config([
        "--legacy-entries",
        "--crossover-entry",
        "--pattern-free-entry",
    ])

    assert cfg.legacy_entry_mode is True
    assert cfg.require_htf2_alignment is True
    assert cfg.min_slope_degrees == 45
    assert cfg.pattern_free_strength_mult == 1.0
    assert cfg.pattern_free_max_extension_atr == 0.0
    assert cfg.crossover_min_slope == 60.0
    assert cfg.max_same_direction_losses == 9
    assert cfg.direction_lock_minutes == 1440
    assert set(cfg.blocked_patterns) == {"Bullish Pin Bar", "Bearish Pin Bar"}


def test_legacy_entries_merges_user_blocked_patterns():
    cfg = _config([
        "--legacy-entries",
        "--block-patterns", "Bullish Engulfing",
    ])
    assert set(cfg.blocked_patterns) == {
        "Bullish Pin Bar", "Bearish Pin Bar", "Bullish Engulfing",
    }


def test_pattern_free_momentum_lead_flag():
    cfg = _config(["--pattern-free-entry"])
    assert cfg.allow_pattern_free_entry is True
    assert cfg.pattern_free_momentum_lead is True

    cfg_off = _config([
        "--pattern-free-entry",
        "--pattern-free-no-momentum-lead",
    ])
    assert cfg_off.pattern_free_momentum_lead is False
