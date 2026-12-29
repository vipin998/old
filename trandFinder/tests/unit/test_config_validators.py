"""Unit tests for typed config validators, schema rules and defaults.

Covers implementation plan §4 (config registry) and task 1.1:
type coercion, zero/None semantics, NaN/inf/type rejection, the
strict/shadow ``resolve_config_value`` bridge and schema/dataclass
agreement for every new field.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trading_engine.models import BacktestConfig
from trading_engine.utils.guards import (
    get_boolean,
    get_nonnegative_float,
    get_nonnegative_int,
    get_positive_float,
    get_positive_int,
    resolve_config_value,
)
from trading_engine.utils.validation import validate_config

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "config" / "schema.json"

# Authoritative config registry from docs/improvment_implimentation.md §4.
SECTION4_KEYS = (
    "pattern_position_atr_mult",
    "big_body_multiplier",
    "min_atr_filter",
    "risk_reward_ratio",
    "slope_acceleration_lookback",
    "min_slope_degrees",
    "nan_guard_min_warmup_mult",
    "trend_strength_mult",
    "absolute_min_slope",
    "live_chop_veto_max_chop",
    "chop_veto_enabled",
    "preserve_raw_patterns",
    "pattern_diagnostics_enabled",
    "pattern_detector_v2_enabled",
    "signal_decision_engine_enabled",
    "early_entries_enabled",
    "pattern_quality_filters_enabled",
    "raw_candidates_enabled",
    "config_validation_strict",
    "strict_htf_conflict_veto",
    "engulfing_same_session_only",
    "engulf_min_body_ratio",
    "engulf_strict",
    "big_body_lookback",
    "big_body_min_history",
    "bull_close_location_min",
    "bear_close_location_max",
    "body_position_enabled",
    "buy_body_above_ema_pct",
    "sell_body_below_ema_pct",
    "body_position_ema_mode",
    "stage_early_adx_min",
    "stage_confirmed_adx_min",
    "stage_strong_adx_min",
    "candidate_method_priority",
)

# Phase-4 per-filter flags also live in the schema/config surface.
EXTRA_QUALITY_KEYS = (
    "big_body_historical_baseline_enabled",
    "big_body_close_location_enabled",
    "big_body_body_atr_min",
    "pin_bar_quality_enabled",
    "pin_bar_wick_quality_enabled",
    "engulfing_quality_enabled",
    "ema_extension_evidence_enabled",
)


def _cfg(**overrides) -> BacktestConfig:
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-05"
    )
    for key, value in overrides.items():
        object.__setattr__(cfg, key, value)
    return cfg


def _ns(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


# ---------------------------------------------------------------- scalar getters


def test_nonnegative_float_preserves_zero_and_defaults() -> None:
    assert get_nonnegative_float(_ns(x=0), "x", 2.5) == 0.0
    assert get_nonnegative_float(_ns(x="0"), "x", 2.5) == 0.0
    assert get_nonnegative_float(_ns(x=1.25), "x", 2.5) == 1.25
    assert get_nonnegative_float(_ns(x=None), "x", 2.5) == 2.5
    assert get_nonnegative_float(_ns(x=""), "x", 2.5) == 2.5
    assert get_nonnegative_float(_ns(), "x", 2.5) == 2.5


@pytest.mark.parametrize(
    "bad", [-0.01, float("nan"), float("inf"), float("-inf"), True, "abc", object()]
)
def test_nonnegative_float_rejects_invalid(bad) -> None:
    with pytest.raises(ValueError) as exc:
        get_nonnegative_float(_ns(x=bad), "x", 1.0)
    assert "x" in str(exc.value)


def test_positive_float_preserves_positive_and_rejects_zero() -> None:
    assert get_positive_float(_ns(x=0.5), "x", 1.2) == 0.5
    assert get_positive_float(_ns(x=None), "x", 1.2) == 1.2
    for bad in (0, 0.0, -1.0, float("nan"), float("inf"), True, "x"):
        with pytest.raises(ValueError):
            get_positive_float(_ns(x=bad), "x", 1.2)


def test_nonnegative_int_preserves_zero_and_rejects_fractions() -> None:
    assert get_nonnegative_int(_ns(x=0), "x", 10) == 0
    assert get_nonnegative_int(_ns(x="0"), "x", 10) == 0
    assert get_nonnegative_int(_ns(x=2.0), "x", 10) == 2
    assert get_nonnegative_int(_ns(x="3"), "x", 10) == 3
    assert get_nonnegative_int(_ns(x=None), "x", 10) == 10
    for bad in (-1, 2.5, "2.5", True, float("inf"), float("nan"), "x"):
        with pytest.raises(ValueError):
            get_nonnegative_int(_ns(x=bad), "x", 10)


def test_positive_int_requires_positive() -> None:
    assert get_positive_int(_ns(x=1), "x", 10) == 1
    assert get_positive_int(_ns(), "x", 10) == 10
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            get_positive_int(_ns(x=bad), "x", 10)
    # Explicit None uses the default, which is valid when positive.
    assert get_positive_int(_ns(x=None), "x", 10) == 10


@pytest.mark.parametrize(
    "raw,expected",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("YES", True),
        ("on", True),
        ("1", True),
        ("false", False),
        ("no", False),
        ("off", False),
        ("0", False),
    ],
)
def test_boolean_coercion(raw, expected) -> None:
    assert get_boolean(_ns(flag=raw), "flag", not expected) is expected


@pytest.mark.parametrize("bad", [2, -1, 0.5, "maybe", [], {}])
def test_boolean_rejects_invalid(bad) -> None:
    with pytest.raises(ValueError):
        get_boolean(_ns(flag=bad), "flag", False)


def test_boolean_missing_uses_default() -> None:
    assert get_boolean(_ns(flag=None), "flag", True) is True
    assert get_boolean(_ns(flag=""), "flag", False) is False
    assert get_boolean(_ns(), "flag", True) is True


# ------------------------------------------------------- strict/shadow migration


def test_resolve_config_value_strict_returns_typed_and_raises() -> None:
    cfg = _ns(config_validation_strict=True, x=0)
    assert resolve_config_value(
        cfg, "x", 2.0, get_nonnegative_float, 2.0
    ) == 0.0

    bad = _ns(config_validation_strict=True, x=-1.0)
    with pytest.raises(ValueError):
        resolve_config_value(bad, "x", 2.0, get_nonnegative_float, 2.0)


def test_resolve_config_value_nonstrict_keeps_legacy_and_logs_mismatch(caplog) -> None:
    cfg = _ns(config_validation_strict=False, pattern_position_atr_mult=0)
    caplog.set_level(logging.WARNING, logger="trading_engine.utils.guards")
    out = resolve_config_value(
        cfg,
        "pattern_position_atr_mult",
        1.5,
        get_nonnegative_float,
        1.5,  # legacy `or` behaviour swallows 0
    )
    assert out == 1.5  # legacy result preserved
    text = caplog.text
    assert "[config-shadow]" in text
    assert "field=pattern_position_atr_mult" in text
    assert "legacy=1.5" in text
    assert "strict=0.0" in text


def test_resolve_config_value_nonstrict_logs_error_and_keeps_legacy(caplog) -> None:
    cfg = _ns(config_validation_strict=False, x="bad")
    caplog.set_level(logging.WARNING, logger="trading_engine.utils.guards")
    out = resolve_config_value(cfg, "x", 1.0, get_positive_float, 1.0)
    assert out == 1.0
    assert "strict=ERROR(" in caplog.text


def test_resolve_config_value_nonstrict_no_warning_when_agree(caplog) -> None:
    cfg = _ns(config_validation_strict=False, x=2.0)
    caplog.set_level(logging.WARNING, logger="trading_engine.utils.guards")
    assert resolve_config_value(cfg, "x", 1.0, get_positive_float, 2.0) == 2.0
    assert "[config-shadow]" not in caplog.text


# ------------------------------------------------------- schema/dataclass surface


def test_section4_keys_exist_in_dataclass_and_schema() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    fields = schema["fields"]
    cfg = _cfg()
    for key in SECTION4_KEYS + EXTRA_QUALITY_KEYS:
        assert hasattr(cfg, key), f"{key} missing from BacktestConfig"
        assert key in fields, f"{key} missing from config/schema.json"


def test_canonical_defaults_and_flag_defaults() -> None:
    cfg = _cfg()
    # Canonical default resolved in Phase 0 (task 0.3 / 1.2).
    assert cfg.pattern_position_atr_mult == 1.5
    assert cfg.big_body_multiplier == 1.5
    assert cfg.min_atr_filter == 0.0
    assert cfg.risk_reward_ratio == 2.0
    # Existing dataclass defaults preserved per task 1.7.
    assert cfg.slope_acceleration_lookback == 2
    assert cfg.trend_strength_mult == 1.0
    assert cfg.min_slope_degrees == 30.0
    assert cfg.nan_guard_min_warmup_mult == 2
    assert cfg.absolute_min_slope == 0.0
    assert cfg.live_chop_veto_max_chop == 0.0
    assert cfg.chop_veto_enabled is True

    # Safe additive defaults.
    assert cfg.preserve_raw_patterns is True
    assert cfg.pattern_diagnostics_enabled is True
    assert cfg.orb_asof_enabled is True
    assert cfg.strict_htf_conflict_veto is True
    assert cfg.engulfing_same_session_only is True

    # New behaviour/quality flags default off.
    for flag in (
        "pattern_detector_v2_enabled",
        "signal_decision_engine_enabled",
        "early_entries_enabled",
        "pattern_quality_filters_enabled",
        "raw_candidates_enabled",
        "config_validation_strict",
        "engulf_strict",
        "body_position_enabled",
        "big_body_historical_baseline_enabled",
        "big_body_close_location_enabled",
        "pin_bar_quality_enabled",
        "pin_bar_wick_quality_enabled",
        "engulfing_quality_enabled",
        "ema_extension_evidence_enabled",
    ):
        assert getattr(cfg, flag) is False, flag

    assert cfg.engulf_min_body_ratio == 1.2
    assert cfg.big_body_lookback == 10
    assert cfg.big_body_min_history == 10
    assert cfg.bull_close_location_min == 0.75
    assert cfg.bear_close_location_max == 0.25
    assert cfg.buy_body_above_ema_pct == 75.0
    assert cfg.sell_body_below_ema_pct == 75.0
    assert cfg.body_position_ema_mode == "BOTH_EMAS"
    assert cfg.stage_early_adx_min == 15.0
    assert cfg.stage_confirmed_adx_min == 22.0
    assert cfg.stage_strong_adx_min == 25.0
    assert cfg.candidate_method_priority == [
        "CANDLE_PATTERN", "TREND_ENGINE", "BREAKOUT",
        "PULLBACK", "EMA_CROSSOVER", "PATTERN_FREE",
    ]


def test_default_config_validates_clean() -> None:
    result = validate_config(_cfg(), schema_path=str(SCHEMA_PATH))
    assert not result.has_errors, [e.message for e in result.errors]
    assert not result.has_warnings, [w.message for w in result.warnings]


@pytest.mark.parametrize(
    "overrides,param",
    [
        ({"big_body_lookback": True}, "big_body_lookback"),
        ({"big_body_lookback": 0}, "big_body_lookback"),
        ({"pattern_position_atr_mult": float("nan")}, "pattern_position_atr_mult"),
        ({"pattern_position_atr_mult": float("inf")}, "pattern_position_atr_mult"),
        ({"risk_reward_ratio": 0.0}, "risk_reward_ratio"),
        ({"risk_reward_ratio": 0.005}, "risk_reward_ratio"),
        ({"body_position_ema_mode": "NOPE"}, "body_position_ema_mode"),
        ({"candidate_method_priority": ["CANDLE_PATTERN", "BOGUS"]},
         "candidate_method_priority"),
        ({"body_position_enabled": "yes"}, "body_position_enabled"),
        ({"engulf_min_body_ratio": 0.0}, "engulf_min_body_ratio"),
        ({"bull_close_location_min": 1.5}, "bull_close_location_min"),
        ({"buy_body_above_ema_pct": 101.0}, "buy_body_above_ema_pct"),
    ],
)
def test_schema_rejects_out_of_range_or_wrong_type(overrides, param) -> None:
    result = validate_config(_cfg(**overrides), schema_path=str(SCHEMA_PATH))
    assert any(issue.param == param for issue in result.errors), [
        (e.param, e.message) for e in result.errors
    ]


def test_risk_reward_ratio_minimum_matches_typed_positive_float() -> None:
    ok = validate_config(_cfg(risk_reward_ratio=0.01), schema_path=str(SCHEMA_PATH))
    assert not ok.has_errors
    bad = validate_config(_cfg(risk_reward_ratio=0.0), schema_path=str(SCHEMA_PATH))
    assert any(e.param == "risk_reward_ratio" for e in bad.errors)


def test_cross_rule_early_entries_requires_section18_early_entry() -> None:
    bad = validate_config(
        _cfg(early_entries_enabled=True, section18_early_entry=False),
        schema_path=str(SCHEMA_PATH),
    )
    assert any(
        e.param == "early_entries_requires_section18_early_entry"
        and e.level == "error"
        for e in bad.errors
    )
    good = validate_config(
        _cfg(early_entries_enabled=True, section18_early_entry=True),
        schema_path=str(SCHEMA_PATH),
    )
    assert not any(
        e.param == "early_entries_requires_section18_early_entry"
        for e in good.errors
    )


def test_cross_rule_body_position_requires_quality_filters_warns() -> None:
    result = validate_config(
        _cfg(body_position_enabled=True, pattern_quality_filters_enabled=False),
        schema_path=str(SCHEMA_PATH),
    )
    assert not result.has_errors
    assert any(
        w.param == "body_position_requires_quality_filters"
        for w in result.warnings
    )
    enabled = validate_config(
        _cfg(body_position_enabled=True, pattern_quality_filters_enabled=True),
        schema_path=str(SCHEMA_PATH),
    )
    assert not any(
        w.param == "body_position_requires_quality_filters"
        for w in enabled.warnings
    )


def test_schema_has_allowed_list_for_priority_and_ema_mode() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    fields = schema["fields"]
    assert fields["body_position_ema_mode"]["allowed"] == [
        "FAST_ONLY", "SLOW_ONLY", "BOTH_EMAS", "EITHER_EMA",
    ]
    assert fields["candidate_method_priority"]["allowed_items"] == [
        "CANDLE_PATTERN", "TREND_ENGINE", "BREAKOUT",
        "PULLBACK", "EMA_CROSSOVER", "PATTERN_FREE",
    ]
    assert fields["risk_reward_ratio"]["min"] == 0.01
    assert fields["pattern_position_atr_mult"]["min"] == 0.0


def test_every_section4_field_rejects_wrong_type_or_nonfinite_value() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    fields = schema["fields"]
    for key in SECTION4_KEYS + EXTRA_QUALITY_KEYS:
        spec = fields[key]
        kind = spec["type"]
        if kind == "bool":
            bad = "not-a-bool"
        elif kind == "int":
            bad = True  # bool must not pass as int
        elif kind == "float":
            bad = float("nan")
        elif kind == "str":
            bad = "NOT_A_VALID_ENUM_VALUE"
        elif kind == "list":
            bad = ["NOT_A_VALID_METHOD"]
        else:
            pytest.fail(f"unexpected schema type {kind} for {key}")
        result = validate_config(_cfg(**{key: bad}), schema_path=str(SCHEMA_PATH))
        assert any(issue.param == key for issue in result.errors), (
            key, kind, [(e.param, e.message) for e in result.errors]
        )


def test_zero_semantics_allow_zero_only_for_nonnegative_fields() -> None:
    zero_allowed = (
        "pattern_position_atr_mult",
        "min_atr_filter",
        "slope_acceleration_lookback",
        "min_slope_degrees",
        "trend_strength_mult",
        "absolute_min_slope",
        "live_chop_veto_max_chop",
        "bull_close_location_min",
        "bear_close_location_max",
        "buy_body_above_ema_pct",
        "sell_body_below_ema_pct",
        "stage_early_adx_min",
        "stage_confirmed_adx_min",
        "stage_strong_adx_min",
        "big_body_body_atr_min",
    )
    for key in zero_allowed:
        result = validate_config(_cfg(**{key: 0}), schema_path=str(SCHEMA_PATH))
        assert not any(e.param == key for e in result.errors), key

    zero_rejected = (
        "big_body_multiplier",
        "risk_reward_ratio",
        "engulf_min_body_ratio",
        "big_body_lookback",
        "big_body_min_history",
        "nan_guard_min_warmup_mult",
    )
    for key in zero_rejected:
        result = validate_config(_cfg(**{key: 0}), schema_path=str(SCHEMA_PATH))
        assert any(e.param == key for e in result.errors), key


def test_typed_getters_zero_semantics_match_schema() -> None:
    cfg = _cfg(
        pattern_position_atr_mult=0,
        min_atr_filter=0,
        slope_acceleration_lookback=0,
        min_slope_degrees=0,
        absolute_min_slope=0.0,
        live_chop_veto_max_chop=0,
        trend_strength_mult=0,
    )
    assert get_nonnegative_float(cfg, "pattern_position_atr_mult", 1.5) == 0.0
    assert get_nonnegative_float(cfg, "min_atr_filter", 0.0) == 0.0
    assert get_nonnegative_int(cfg, "slope_acceleration_lookback", 2) == 0
    assert get_nonnegative_float(cfg, "min_slope_degrees", 30.0) == 0.0
    assert get_nonnegative_float(cfg, "absolute_min_slope", 0.0) == 0.0
    assert get_nonnegative_float(cfg, "live_chop_veto_max_chop", 0.0) == 0.0
    assert get_nonnegative_float(cfg, "trend_strength_mult", 1.0) == 0.0

    for key in ("big_body_multiplier", "risk_reward_ratio"):
        with pytest.raises(ValueError):
            get_positive_float(_cfg(**{key: 0}), key, 1.0)
    for key in ("big_body_lookback", "big_body_min_history", "nan_guard_min_warmup_mult"):
        with pytest.raises(ValueError):
            get_positive_int(_cfg(**{key: 0}), key, 1)
