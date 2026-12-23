"""Unit tests for fail-loud JSON loading."""

from __future__ import annotations

import json

import pytest

from trading_engine.utils.json_loader import (
    ConfigError,
    load_json_file,
    validate_json_schema,
    validate_param_ranges,
)


def test_load_valid_json(tmp_path) -> None:
    path = tmp_path / "ok.json"
    path.write_text('{"a": 1}', encoding="utf-8")
    assert load_json_file(str(path)) == {"a": 1}


def test_trailing_comma_fails_loud(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"a": 1,}', encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_json_file(str(path))
    assert "trailing comma" in str(exc_info.value)
    assert "line 1" in str(exc_info.value)


def test_single_quotes_hint(tmp_path) -> None:
    path = tmp_path / "quotes.json"
    path.write_text("{'a': 1}", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_json_file(str(path))
    assert "single quotes" in str(exc_info.value)


def test_tolerant_mode_recovers(tmp_path) -> None:
    path = tmp_path / "tolerant.json"
    path.write_text("{'a': 1, // comment\n}", encoding="utf-8")
    assert load_json_file(str(path), strict=False) == {"a": 1}


def test_top_level_must_be_object(tmp_path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="must contain a JSON object"):
        load_json_file(str(path))


def test_bom_utf8_sig(tmp_path) -> None:
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"a": 1}).encode("utf-8"))
    assert load_json_file(str(path)) == {"a": 1}


def test_schema_validation(tmp_path) -> None:
    schema = {
        "type": "object",
        "required": ["name"],
        "properties": {"name": {"type": "string"}},
        "additionalProperties": False,
    }
    assert validate_json_schema({"name": "x"}, schema) == []
    errors = validate_json_schema({"name": 3}, schema)
    assert any("name" in e for e in errors)


def test_validate_param_ranges() -> None:
    validate_param_ranges({"fast": [8, 9, 10]})
    with pytest.raises(ConfigError, match="empty"):
        validate_param_ranges({})
    with pytest.raises(ConfigError, match="non-numeric"):
        validate_param_ranges({"fast": [1, "x"]})
