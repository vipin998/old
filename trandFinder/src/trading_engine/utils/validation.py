import logging
import math
import os
from dataclasses import fields
from typing import List, Optional, Tuple

_validation_log = logging.getLogger(__name__)


_ERROR = "error"
_WARNING = "warning"


class ValidationIssue:
    def __init__(self, level: str, param: str, message: str):
        self.level = level
        self.param = param
        self.message = message


class ValidationResult:
    def __init__(self):
        self.errors: List[ValidationIssue] = []
        self.warnings: List[ValidationIssue] = []

    def add(self, level: str, param: str, message: str):
        issue = ValidationIssue(level, param, message)
        if level == _ERROR:
            self.errors.append(issue)
        else:
            self.warnings.append(issue)

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    @property
    def is_clean(self) -> bool:
        return not self.has_errors and not self.has_warnings


def _load_schema(schema_path: Optional[str] = None) -> dict:
    if schema_path is None:
        schema_path = os.path.join("config", "schema.json")
    if not os.path.isfile(schema_path):
        return {}
    try:
        from ..storage.file_io import cached_json
        return cached_json(schema_path)
    except (ValueError, OSError):
        return {}


def validate_config(config, strict_mode: bool = False, schema_path: Optional[str] = None) -> ValidationResult:
    result = ValidationResult()
    schema = _load_schema(schema_path)

    _validate_field_ranges(config, schema, result, strict_mode)
    _validate_cross_parameter_rules(config, schema, result, strict_mode)
    try:
        from .guards import validate_trailing_config

        for trailing_err in validate_trailing_config(config):
            result.add(_ERROR, "trailing_config", trailing_err)
    except Exception as exc:  # defensive: validation itself must not crash
        result.add(_ERROR, "trailing_config", f"trailing config validation failed: {exc}")

    if strict_mode and result.has_warnings:
        for w in result.warnings:
            result.add(_ERROR, w.param,
                       f"[STRICT MODE] {w.message}")

    _validation_log.debug(
        "[validate] config checked | strict=%s errors=%d warnings=%d",
        strict_mode, len(result.errors), len(result.warnings),
    )
    return result


def _validate_field_ranges(config, schema: dict, result: ValidationResult, strict_mode: bool):
    field_schemas = schema.get("fields", {})
    if not field_schemas:
        return

    for param_name, param_schema in field_schemas.items():
        if not hasattr(config, param_name):
            continue

        value = getattr(config, param_name)
        param_type = param_schema.get("type")

        if param_schema.get("required") and value is None:
            result.add(_ERROR, param_name, f"Required field '{param_name}' is None")
            continue

        if value is None:
            continue

        if param_type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' expected int, got {type(value).__name__}: {value}")
                continue
            _check_min_max(value, param_name, param_schema, result, strict_mode, as_int=True)

        elif param_type == "float":
            if isinstance(value, bool):
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' expected float, got {type(value).__name__}: {value}")
                continue
            try:
                coerced = float(value)
            except (TypeError, ValueError):
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' expected float, got {type(value).__name__}: {value}")
                continue
            if not math.isfinite(coerced):
                result.add(_ERROR, param_name,
                           f"'{param_name}' must be finite, got {value}")
                continue
            _check_min_max(coerced, param_name, param_schema, result, strict_mode, as_int=False)

        elif param_type == "str":
            if not isinstance(value, str):
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' expected str, got {type(value).__name__}: {value}")
                continue
            allowed = param_schema.get("allowed")
            if allowed and value not in allowed:
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' value '{value}' not in allowed set: {allowed}")
            min_len = param_schema.get("min_len")
            if min_len is not None and len(value) < min_len:
                result.add(_ERROR, param_name,
                           f"'{param_name}' length {len(value)} < minimum {min_len}")

        elif param_type == "bool":
            if not isinstance(value, bool):
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' expected bool, got {type(value).__name__}: {value}")

        elif param_type == "list":
            if not isinstance(value, (list, tuple)):
                result.add(_WARNING if strict_mode else _ERROR, param_name,
                           f"'{param_name}' expected list, got {type(value).__name__}: {value}")
                continue
            allowed = param_schema.get("allowed_items") or param_schema.get("allowed")
            if allowed:
                bad = [item for item in value if item not in allowed]
                if bad:
                    result.add(_WARNING if strict_mode else _ERROR, param_name,
                               f"'{param_name}' contains unsupported item(s): {bad}")

        elif param_type == "TimeFrame":
            pass

    field_names = set(field_schemas.keys())
    for f in fields(config):
        if f.name not in field_names:
            continue


def _check_min_max(value, param_name: str, param_schema: dict, result: ValidationResult,
                   strict_mode: bool, as_int: bool = False):
    mn = param_schema.get("min")
    mx = param_schema.get("max")

    if mn is not None and value < mn:
        level = _ERROR
        result.add(level, param_name,
                   f"'{param_name}' value {value} is below minimum {mn}")

    if mx is not None and value > mx:
        level = _WARNING if strict_mode else _ERROR
        result.add(level, param_name,
                   f"'{param_name}' value {value} exceeds maximum {mx}")


def _resolve_attr(config, attr_path: str):
    parts = attr_path.split(".")
    obj = config
    for part in parts:
        if "[" in part and part.endswith("]"):
            key = part[:part.index("[")]
            idx_str = part[part.index("[") + 1 : part.index("]")]
            obj = getattr(obj, key, {})
            try:
                idx = int(idx_str)
                obj = obj[idx] if isinstance(obj, (list, tuple)) and 0 <= idx < len(obj) else {}
            except (ValueError, IndexError):
                obj = obj.get(idx_str, {}) if isinstance(obj, dict) else {}
        else:
            if isinstance(obj, dict):
                obj = obj.get(part, {})
            else:
                obj = getattr(obj, part, None)
            if obj is None:
                return None
    return obj


def _evaluate_check(config, check_expr: str) -> bool:
    try:
        local_vars = {"config": config}
        for f in fields(config):
            local_vars[f.name] = getattr(config, f.name)

        local_vars["str"] = str
        local_vars["float"] = float
        local_vars["int"] = int
        local_vars["bool"] = bool
        local_vars["abs"] = abs
        local_vars["len"] = len
        local_vars["max"] = max
        local_vars["min"] = min
        local_vars["True"] = True
        local_vars["False"] = False
        local_vars["None"] = None
        local_vars["hasattr"] = hasattr
        local_vars["isinstance"] = isinstance
        local_vars["getattr"] = getattr

        local_vars["trailing_stop"] = getattr(config, "trailing_stop", {})
        local_vars["breakeven_stop"] = getattr(config, "breakeven_stop", {})
        local_vars["partial_exits"] = getattr(config, "partial_exits", {})
        local_vars["volume_filter"] = getattr(config, "volume_filter", {})
        local_vars["dynamic_targets"] = getattr(config, "dynamic_targets", {})
        local_vars["trailing_target"] = getattr(config, "trailing_target", {})
        local_vars["conditional_targets"] = getattr(config, "conditional_targets", {})
        local_vars["multiple_take_profit"] = getattr(config, "multiple_take_profit", {})
        local_vars["validation_rules"] = getattr(config, "validation_rules", {})

        # nosec B307 - restricted eval of expression templates that ship in the
        # LOCAL config template files (same trust level as the Python config
        # itself). No builtins are exposed; the canonical Quick-Live template
        # contains only plain data, so this path is dormant for it.
        result = eval(check_expr, {"__builtins__": {}}, local_vars)  # nosec B307
        return bool(result)
    except Exception:
        return False


def _evaluate_condition(config, condition_expr: str) -> bool:
    if not condition_expr or condition_expr.strip() == "":
        return True
    try:
        local_vars = {}
        for f in fields(config):
            local_vars[f.name] = getattr(config, f.name)

        local_vars["True"] = True
        local_vars["False"] = False
        local_vars["None"] = None
        local_vars["isinstance"] = isinstance
        local_vars["hasattr"] = hasattr
        local_vars["getattr"] = getattr
        local_vars["str"] = str
        local_vars["float"] = float
        local_vars["int"] = int
        local_vars["bool"] = bool

        for name in ["trailing_stop", "breakeven_stop", "partial_exits", "volume_filter",
                      "dynamic_targets", "trailing_target", "conditional_targets",
                      "multiple_take_profit", "validation_rules"]:
            local_vars[name] = getattr(config, name, {})

        # nosec B307 - restricted eval of LOCAL config-template expressions
        # (see _evaluate_check); dormant for the canonical template.
        result = eval(condition_expr, {"__builtins__": {}}, local_vars)  # nosec B307
        return bool(result)
    except Exception:
        return False


def _format_message(template: str, config) -> str:
    local_vars = {}
    for f in fields(config):
        local_vars[f.name] = getattr(config, f.name)

    local_vars["trailing_stop"] = getattr(config, "trailing_stop", {})
    local_vars["breakeven_stop"] = getattr(config, "breakeven_stop", {})
    local_vars["partial_exits"] = getattr(config, "partial_exits", {})
    local_vars["volume_filter"] = getattr(config, "volume_filter", {})

    atr_sl = getattr(config, "atr_sl_mult", 0.0)
    atr_tp = getattr(config, "atr_tp_mult", 0.0)
    if atr_sl > 0:
        local_vars["atr_tp_div_atr_sl"] = atr_tp / atr_sl
    else:
        local_vars["atr_tp_div_atr_sl"] = 0.0

    try:
        return template.format(**local_vars)
    except (KeyError, ValueError, IndexError):
        return template


def _validate_cross_parameter_rules(config, schema: dict, result: ValidationResult, strict_mode: bool):
    rules = schema.get("cross_parameter_rules", {})
    if not rules:
        return

    for rule_name, rule in rules.items():
        condition = rule.get("condition", "")
        if not _evaluate_condition(config, condition):
            continue

        check_expr = rule.get("check", "")
        if not check_expr:
            continue

        if not _evaluate_check(config, check_expr):
            continue

        level = rule.get("level", _WARNING)
        message = rule.get("message", f"Cross-parameter rule '{rule_name}' violated")
        message = _format_message(message, config)

        result.add(level, rule_name, message)


def validate_presets(schema_path: Optional[str] = None) -> Tuple[List[dict], List[dict]]:
    from trading_engine.models import BacktestConfig
    from trading_engine.risk.presets import RR_PRESETS

    errors = []
    warnings = []

    default_config = BacktestConfig(
        symbol="NIFTY",
        start_date="2024-01-01",
        end_date="2024-12-31",
    )

    for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in RR_PRESETS.items():
        if key == "6":
            continue

        from dataclasses import replace
        cfg = replace(default_config,
                      use_atr_sl_tp=bool(p_use_atr),
                      atr_sl_mult=float(p_sl) if p_sl is not None else 1.5,
                      atr_tp_mult=float(p_tp) if p_tp is not None else 0.6,
                      risk_reward_ratio=float(p_rr) if p_rr is not None else 2.0,
                      high_winrate_mode=bool(p_high_wr))

        result = validate_config(cfg, strict_mode=False, schema_path=schema_path)

        for e in result.errors:
            errors.append({"preset": key, "label": label, "param": e.param, "message": e.message})
        for w in result.warnings:
            warnings.append({"preset": key, "label": label, "param": w.param, "message": w.message})

        # Validate the live envelope too: the env/JSON/trailing overrides are
        # applied at the config boundary and must pass the same typed checks
        # for every preset before workers are scheduled.
        try:
            from trading_engine.risk.presets import apply_preset_feature_overrides
            from trading_engine.utils.guards import validate_trailing_config

            live_cfg = apply_preset_feature_overrides(cfg, key, live=True)
            for trailing_err in validate_trailing_config(live_cfg):
                errors.append({
                    "preset": key, "label": label, "param": "trailing_config",
                    "message": f"[live] {trailing_err}",
                })
        except Exception as exc:
            errors.append({
                "preset": key, "label": label, "param": "trailing_config",
                "message": f"[live] invalid preset override: {exc}",
            })

    return errors, warnings


def print_validation_summary(result: ValidationResult, context: str = ""):
    header = "CONFIG VALIDATION"
    if context:
        header += f" -- {context}"

    if result.is_clean:
        print(f"  [CONFIG] {header}: ALL CLEAN")
        return

    print()
    print(f"  {'=' * 60}")
    print(f"  {header}")
    print(f"  {'=' * 60}")

    if result.has_errors:
        print(f"  [ERRORS] ({len(result.errors)}):")
        for e in result.errors:
            print(f"    X [{e.param}] {e.message}")

    if result.has_warnings:
        print(f"  [WARNINGS] ({len(result.warnings)}):")
        for w in result.warnings:
            print(f"    ! [{w.param}] {w.message}")

    print(f"  {'=' * 60}")

    if result.has_errors:
        print(f"  RESULT: {len(result.errors)} error(s), {len(result.warnings)} warning(s)")
    else:
        print(f"  RESULT: Clean (errors=0), {len(result.warnings)} warning(s) -- running anyway")
    print()
