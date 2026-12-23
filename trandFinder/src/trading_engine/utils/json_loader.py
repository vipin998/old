"""
Fail-loud JSON config/template loading.

Replaces the pattern where a malformed ``config/full_optimization_template.json``
is caught by a broad ``except Exception`` and silently turned into an empty
parameter grid. Instead of producing a misleading "0 combinations tested", this
module:

  * detects the file encoding (BOM and, when available, ``chardet``) and
    converts to UTF-8 with a warning;
  * re-raises ``json.JSONDecodeError`` as a :class:`ConfigError` with the file,
    line, column, offending source line and a human hint for common mistakes
    (trailing comma, single quotes, comments);
  * validates the parsed JSON against a JSON-Schema definition;
  * pre-flights an optimization template by generating the first N parameter
    combinations and validating each value against ``config/schema.json``.

All behaviour is gated by the ``BacktestConfig`` fields
``json_strict_parse``, ``json_schema_validate``, ``json_encoding_autodetect``
and ``json_preflight_combinations``.
"""

import itertools
import json
import re


class ConfigError(Exception):
    """Raised when a JSON config/template file cannot be parsed or validated."""


# ---------------------------------------------------------------------------
# Encoding detection
# ---------------------------------------------------------------------------

_BOMS = (
    (b"\xff\xfe\x00\x00", "utf-32-le"),
    (b"\x00\x00\xfe\xff", "utf-32-be"),
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
    (b"\xef\xbb\xbf", "utf-8-sig"),
)


def _chardet_encoding(raw: bytes):
    try:
        import chardet
    except ImportError:
        return None
    try:
        det = chardet.detect(raw)
    except Exception:
        return None
    if det and det.get("encoding") and (det.get("confidence") or 0.0) > 0.5:
        return det["encoding"]
    return None


def _decode_bytes(raw: bytes, path: str, autodetect: bool):
    for bom, enc in _BOMS:
        if not raw.startswith(bom):
            continue
        stripped = raw[len(bom):]
        decode_enc = "utf-8" if enc == "utf-8-sig" else enc
        try:
            text = stripped.decode(decode_enc, errors="strict")
        except UnicodeDecodeError as exc:
            raise ConfigError(f"Failed to decode {path} as {enc}: {exc}") from exc
        return text, enc

    if autodetect:
        detected = _chardet_encoding(raw)
        if detected:
            norm = detected.lower().replace("-", "").replace("_", "")
            if norm not in ("utf8", "utf8sig", "ascii"):
                try:
                    return raw.decode(detected, errors="strict"), detected
                except (UnicodeDecodeError, LookupError):
                    pass

    try:
        return raw.decode("utf-8", errors="strict"), "utf-8"
    except UnicodeDecodeError as exc:
        raise ConfigError(
            f"Config file {path} is not valid UTF-8 and no BOM was found. "
            f"Re-save the file as UTF-8. ({exc})"
        ) from exc


# ---------------------------------------------------------------------------
# Human-readable JSON errors
# ---------------------------------------------------------------------------

def _common_json_hint(text: str, err: json.JSONDecodeError) -> str:
    lines = text.splitlines()
    line = lines[err.lineno - 1] if 1 <= err.lineno <= len(lines) else ""
    col = err.colno

    if col <= len(line) and line[col - 1] in "}]":
        before = line[: col - 1].rstrip()
        if before.endswith(","):
            return "trailing comma after last item - remove the comma before the closing bracket/brace"
    if "'" in line:
        return "single quotes are not valid JSON - use double quotes"
    if "//" in text or "/*" in text:
        return "comments are not allowed in strict JSON - remove '//' or '/* */'"
    return ""


def _format_json_error(path: str, text: str, err: json.JSONDecodeError) -> str:
    msg = (
        f"Failed to parse {path}: {err.msg} at line {err.lineno}, column {err.colno}"
    )
    hint = _common_json_hint(text, err)
    if hint:
        msg += f" ({hint})"
    lines = text.splitlines()
    if 1 <= err.lineno <= len(lines):
        msg += f"\n    {lines[err.lineno - 1]}"
        caret = " " * max(err.colno - 1, 0)
        msg += f"\n    {caret}^"
    return msg


# ---------------------------------------------------------------------------
# Best-effort tolerant parse (used only when json_strict_parse is False)
# ---------------------------------------------------------------------------

def _strip_json_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    in_string = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _strip_trailing_commas(text: str) -> str:
    return _TRAILING_COMMA.sub(r"\1", text)


def _fix_single_quotes(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    in_double = False
    in_single = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_double:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            i += 1
            continue
        if in_single:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == "'":
                out.append('"')
                in_single = False
            elif ch == '"':
                out.append('\\"')
            else:
                out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
        elif ch == "'":
            in_single = True
            out.append('"')
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _tolerant_json_load(text: str):
    cleaned = _strip_json_comments(text)
    cleaned = _strip_trailing_commas(cleaned)
    cleaned = _fix_single_quotes(cleaned)
    return json.loads(cleaned)


# ---------------------------------------------------------------------------
# Minimal JSON-Schema validator (no external dependency)
# ---------------------------------------------------------------------------

def _short(value) -> str:
    if isinstance(value, str) and len(value) > 40:
        return value[:37] + "..."
    return repr(value)


def _type_name(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _type_matches(value, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _validate_schema_node(instance, schema, path, errors):
    if not isinstance(schema, dict):
        return

    expected_type = schema.get("type")
    if expected_type and not _type_matches(instance, expected_type):
        errors.append(
            f"{path}: expected {expected_type}, got {_type_name(instance)} {_short(instance)}"
        )
        return

    if "enum" in schema and not any(instance == e for e in schema["enum"]):
        errors.append(f"{path}: value {_short(instance)} not in allowed set {schema['enum']}")

    if isinstance(instance, dict):
        if "required" in schema:
            for req in schema["required"]:
                if req not in instance:
                    errors.append(f"{path}: missing required field '{req}'")
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in instance:
                _validate_schema_node(instance[key], sub, f"{path}.{key}", errors)
        if schema.get("additionalProperties") is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{path}: unexpected field '{key}'")

    if isinstance(instance, list):
        item_schema = schema.get("items")
        for idx, item in enumerate(instance):
            if item_schema:
                _validate_schema_node(item, item_schema, f"{path}[{idx}]", errors)
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: expected at least {schema['minItems']} items, got {len(instance)}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: expected at most {schema['maxItems']} items, got {len(instance)}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} above maximum {schema['maximum']}")


def validate_json_schema(instance, schema) -> list:
    """Return a list of human-readable schema violation strings (empty = valid)."""
    errors = []
    _validate_schema_node(instance, schema, "root", errors)
    return errors


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_json_file(
    path,
    *,
    strict: bool = True,
    schema_validate: bool = False,
    schema_path: str = None,
    encoding_autodetect: bool = True,
    retry_attempts: int = 3,
    backoff_ms: int = 100,
):
    """Load and (optionally) validate a JSON file, failing loudly on any error."""
    from ..storage.file_io import read_bytes

    raw = read_bytes(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
    text, encoding = _decode_bytes(raw, path, encoding_autodetect)

    if encoding_autodetect and encoding != "utf-8":
        print(
            f"  [JSON] Config file encoding is {encoding}, expected UTF-8. "
            f"Conversion applied."
        )

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        if not strict:
            try:
                data = _tolerant_json_load(text)
            except json.JSONDecodeError:
                raise ConfigError(_format_json_error(path, text, exc)) from exc
        else:
            raise ConfigError(_format_json_error(path, text, exc)) from exc

    if not isinstance(data, dict):
        raise ConfigError(
            f"Config file {path} must contain a JSON object at the top level, "
            f"got {_type_name(data)}."
        )

    if schema_validate and schema_path:
        schema = load_json_file(
            schema_path,
            strict=True,
            schema_validate=False,
            encoding_autodetect=encoding_autodetect,
        )
        errors = validate_json_schema(data, schema)
        if errors:
            raise ConfigError(
                f"Schema validation failed for {path}:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )
    return data


def _cfg(config, name, default):
    if config is None:
        return default
    try:
        return getattr(config, name, default)
    except Exception:
        return default


def validate_param_ranges(param_ranges, path: str = "parameter ranges"):
    """Refuse an empty/invalid optimization grid with a specific message."""
    if not isinstance(param_ranges, dict) or not param_ranges:
        raise ConfigError(
            f"{path}: the optimization grid is empty. Check that the config/template "
            f"file loaded correctly and defines a non-empty 'parameter_ranges' object."
        )
    for name, values in param_ranges.items():
        if not isinstance(values, (list, tuple)) or len(values) == 0:
            raise ConfigError(
                f"{path}: parameter '{name}' must be a non-empty list, got {_short(values)}"
            )
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(
                    f"{path}: parameter '{name}' contains non-numeric value {_short(value)}"
                )


def _preflight_combinations(param_ranges, path, config_schema_path, count):
    if count <= 0:
        return

    field_schemas = {}
    try:
        cfg_schema = load_json_file(
            config_schema_path, strict=True, schema_validate=False, encoding_autodetect=True
        )
        field_schemas = cfg_schema.get("fields", {}) or {}
    except (ConfigError, OSError):
        field_schemas = {}

    names = list(param_ranges.keys())
    values = [list(v) for v in param_ranges.values()]
    combos = list(itertools.islice(itertools.product(*values), count))

    errors = []
    for combo in combos:
        for name, val in zip(names, combo):
            fs = field_schemas.get(name)
            if not fs:
                continue
            fs_type = fs.get("type")
            if fs_type == "int" and (isinstance(val, bool) or not isinstance(val, int)):
                errors.append(f"parameter '{name}' expects int, got {_short(val)}")
            elif fs_type == "float":
                try:
                    float(val)
                except (TypeError, ValueError):
                    errors.append(f"parameter '{name}' expects float, got {_short(val)}")
            mn = fs.get("min")
            mx = fs.get("max")
            if mn is not None and isinstance(val, (int, float)) and not isinstance(val, bool) and val < mn:
                errors.append(f"parameter '{name}' value {val} is below minimum {mn}")
            if mx is not None and isinstance(val, (int, float)) and not isinstance(val, bool) and val > mx:
                errors.append(f"parameter '{name}' value {val} exceeds maximum {mx}")
        if errors:
            break

    if errors:
        dedup = list(dict.fromkeys(errors))
        raise ConfigError(
            f"Template {path} pre-flight failed (validated first {count} combinations):\n"
            + "\n".join(f"  - {e}" for e in dedup)
        )


def load_optimization_template(
    path,
    config=None,
    schema_path: str = "config/optimization_template.schema.json",
    config_schema_path: str = "config/schema.json",
) -> dict:
    """Load ``parameter_ranges`` from an optimization template, with pre-flight checks."""
    strict = _cfg(config, "json_strict_parse", True)
    schema_validate = _cfg(config, "json_schema_validate", True)
    encoding_autodetect = _cfg(config, "json_encoding_autodetect", True)
    preflight_count = int(_cfg(config, "json_preflight_combinations", 5))

    data = load_json_file(
        path,
        strict=strict,
        schema_validate=schema_validate,
        schema_path=schema_path if schema_validate else None,
        encoding_autodetect=encoding_autodetect,
    )

    param_ranges = data.get("parameter_ranges")
    if not isinstance(param_ranges, dict):
        raise ConfigError(
            f"Template {path} has no 'parameter_ranges' object. "
            f"Add a non-empty 'parameter_ranges' mapping before optimizing."
        )
    if not param_ranges:
        raise ConfigError(
            f"Template {path} has an empty 'parameter_ranges' object. "
            f"Define at least one parameter with a non-empty list of values."
        )

    validate_param_ranges(param_ranges, path=f"Template {path}")
    _preflight_combinations(param_ranges, path, config_schema_path, preflight_count)
    return param_ranges
