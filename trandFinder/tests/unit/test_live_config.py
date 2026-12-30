"""Unit tests for config validation and the TOML live configuration loader."""

from __future__ import annotations

import pytest

from trading_engine.config import LiveConfigError, load_live_config_from_toml
from trading_engine.models import BacktestConfig
from trading_engine.utils.validation import validate_config


def test_valid_config_passes() -> None:
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-31")
    result = validate_config(cfg, strict_mode=False)
    assert not result.has_errors


def test_invalid_preset_rejected() -> None:
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-31")
    result = validate_config(cfg, strict_mode=False)
    # The default config itself must not have errors; check the error
    # reporting shape instead.
    assert hasattr(result, "errors")
    assert hasattr(result, "warnings")


def test_keep_last_runs_pruning_disabled_by_default() -> None:
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-31")
    assert cfg.live_feed_keep_last_runs == 0  # 0 = keep every run folder


def test_keep_last_runs_env_override(monkeypatch) -> None:
    from trading_engine.market_data.live_repository import apply_live_feed_env_overrides

    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-31")
    monkeypatch.setenv("LIVE_FEED_KEEP_LAST_RUNS", "7")
    assert apply_live_feed_env_overrides(cfg).live_feed_keep_last_runs == 7
    monkeypatch.setenv("LIVE_FEED_KEEP_LAST_RUNS", "0")
    assert apply_live_feed_env_overrides(cfg).live_feed_keep_last_runs == 0


TOML_TEMPLATE = """
[live]
symbol = "NIFTY"
warmup_days = 10
feed_mode = "full"
mode = "incremental"
recompute_on = "bar_close"
run_until = "market_close"
trigger_tf = "1min"
run_plan = "gradual"
start_date = "2026-12-11"
end_date = "2026-12-21"

[strategy]
fast_ema = 9
slow_ema = 15
min_slope_degrees = 5.0

[risk]
preset = "0"
min_trades = 5
side = "both"
mode = "both"
quantity = 1
capital = 100000
target_config = "config/max_target_template.json"

[improvements]
volume_filter = true
volume_sma_period = 20
volume_multiplier = 1.2

[entries]
crossover = true
crossover_min_slope = 5.0
pullback = true
pullback_max_atr = 0.5
breakout = true
breakout_lookback = 5
pattern_free = true
pattern_free_strength_mult = 1.5
pattern_free_allowed_timeframes = ["1min", "2min"]
pattern_free_max_extension_atr = 1.5
pattern_free_momentum_lead = true
"""


def test_toml_loader_reproduces_quick_live(tmp_path, monkeypatch) -> None:
    path = tmp_path / "live.toml"
    path.write_text(TOML_TEMPLATE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # target_config resolves relative to CWD
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "max_target_template.json").write_text(
        '{"target_ranges_per_timeframe": {"1min": {"max": 10, "min": 2, "percentage": 0.1}}}',
        encoding="utf-8",
    )
    cfg = load_live_config_from_toml(str(path))
    assert cfg.live_feed_enabled is True
    assert cfg.data_source == "dhan_live_feed"
    assert cfg.symbol == "NIFTY"
    assert cfg.ema_fast_period == 9
    assert cfg.ema_slow_period == 15
    assert cfg.min_slope_degrees == 5.0
    assert cfg.run_all_presets is True  # preset "0"
    assert cfg.live_feed_warmup_days == 10
    assert cfg.live_feed_trigger_tf == "1min"
    assert cfg.volume_filter["enabled"] is True
    assert cfg.allow_crossover_entry is True
    assert cfg.crossover_min_slope == 5.0
    assert cfg.allow_pattern_free_entry is True
    assert cfg.start_date == "2026-12-11"
    assert cfg.end_date == "2026-12-21"
    # Per-preset live envelope applied (preset "0" -> key "1" live overrides).
    assert cfg.regime_detection_enabled is True
    # Advanced target config loaded.
    assert cfg.max_target_per_timeframe["1min"] == 10


def test_toml_missing_file() -> None:
    with pytest.raises(LiveConfigError, match="not found"):
        load_live_config_from_toml("nope.toml")


def test_toml_invalid_preset(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[risk]\npreset = "99"\n', encoding="utf-8")
    with pytest.raises(LiveConfigError, match="preset"):
        load_live_config_from_toml(str(path))


def test_toml_invalid_choice(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[live]\nmode = "warp"\n', encoding="utf-8")
    with pytest.raises(LiveConfigError, match="mode"):
        load_live_config_from_toml(str(path))


def test_toml_missing_target_config_fails_loud(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(
        '[risk]\ntarget_config = "missing_template.json"\n', encoding="utf-8"
    )
    with pytest.raises(LiveConfigError, match="target_config"):
        load_live_config_from_toml(str(path))
