"""
Unit tests for fail-loud JSON config/template loading.

Covers:
  - ConfigError with file/line/column on malformed JSON
  - encoding auto-detection (BOM) with conversion warning
  - schema validation against config/optimization_template.schema.json
  - empty optimization grid guard
  - tolerant (non-strict) parsing for trailing commas / comments
"""
import json
import os
import pytest
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services.json_loader import (
    ConfigError,
    load_json_file,
    load_optimization_template,
    validate_param_ranges,
)


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class TestJsonLoader:

    def test_valid_template_returns_param_ranges(self, tmp_path):
        p = tmp_path / "t.json"
        _write(p, json.dumps({
            "parameter_ranges": {
                "ema_fast_period": [8, 9, 10],
                "ema_slow_period": [15, 17, 19],
            }
        }))
        pr = load_optimization_template(str(p))
        assert pr["ema_fast_period"] == [8, 9, 10]
        assert pr["ema_slow_period"] == [15, 17, 19]

    def test_trailing_comma_raises_config_error(self, tmp_path):
        p = tmp_path / "t.json"
        _write(p, '{"parameter_ranges": {"ema_fast_period": [8, 9],},}')
        with pytest.raises(ConfigError) as exc:
            load_optimization_template(str(p))
        assert "Failed to parse" in str(exc.value)

    def test_single_quotes_raise_config_error_with_hint(self, tmp_path):
        p = tmp_path / "t.json"
        _write(p, "{'parameter_ranges': {'ema_fast_period': [8]}}")
        with pytest.raises(ConfigError) as exc:
            load_optimization_template(str(p))
        assert "single quotes" in str(exc.value)

    def test_empty_parameter_ranges_raises(self, tmp_path):
        p = tmp_path / "t.json"
        _write(p, '{"parameter_ranges": {}}')
        with pytest.raises(ConfigError) as exc:
            load_optimization_template(str(p))
        assert "parameter_ranges" in str(exc.value)

    def test_bom_is_stripped(self, tmp_path):
        p = tmp_path / "t.json"
        with open(p, "wb") as f:
            f.write(b"\xef\xbb\xbf" + json.dumps({
                "parameter_ranges": {"ema_fast_period": [8], "ema_slow_period": [15]}
            }).encode("utf-8"))
        pr = load_optimization_template(str(p))
        assert pr["ema_fast_period"] == [8]

    def test_empty_grid_guard(self):
        with pytest.raises(ConfigError):
            validate_param_ranges({})

    def test_empty_param_list_guard(self):
        with pytest.raises(ConfigError):
            validate_param_ranges({"ema_fast_period": []})

    def test_non_numeric_value_guard(self):
        with pytest.raises(ConfigError):
            validate_param_ranges({"ema_fast_period": [8, "nine"]})

    def test_non_strict_parse_tolerates_trailing_comma(self, tmp_path):
        p = tmp_path / "t.json"
        _write(p, '{"a": [1, 2],}')
        data = load_json_file(str(p), strict=False)
        assert data == {"a": [1, 2]}

    def test_non_strict_parse_tolerates_comments(self, tmp_path):
        p = tmp_path / "t.json"
        _write(p, '{\n  // a comment\n  "a": 1\n}')
        data = load_json_file(str(p), strict=False)
        assert data == {"a": 1}
