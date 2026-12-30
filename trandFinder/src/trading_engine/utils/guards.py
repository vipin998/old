import logging
import math
import warnings

import numpy as np
import pandas as pd

_GLOBAL_STATE: dict = {}
_config_log = logging.getLogger(__name__)


def _is_missing(raw) -> bool:
    """None / empty-string are treated as missing and use the default."""
    if raw is None:
        return True
    if isinstance(raw, str) and raw.strip() == "":
        return True
    return False


def _raw_value(config, key, default):
    if config is None:
        return default
    return getattr(config, key, default)


def parse_trail_after(raw, default=0.0) -> float:
    """Parse a trailing-stop activation threshold at the configuration boundary.

    Accepted: ``None``/missing/blank string (returns ``default``), numeric
    strings (``"2.0"``), ints and floats (``0`` is valid). Rejected: booleans,
    non-numeric strings, NaN and +/-infinity, negative values. The repo's
    existing convention treats these fields as fractional returns (``0.5`` is
    logged as ``50%``), so values are preserved as-is and no arbitrary upper
    bound is imposed until the unit convention is verified.
    """
    if raw is None:
        value = float(default)
    elif isinstance(raw, str) and raw.strip() == "":
        value = float(default)
    elif isinstance(raw, bool):
        raise ValueError("trail_after must be numeric (got bool)")
    else:
        try:
            value = float(raw.strip()) if isinstance(raw, str) else float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid trail_after: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"trail_after must be finite (got {raw!r})")
    if value < 0:
        raise ValueError(f"trail_after must be nonnegative (got {raw!r})")
    return value


def parse_trailing_pct(raw, field="trail_distance_pct", default=0.0,
                       *, allow_zero=True, allow_none=True) -> float:
    """Parse a trailing-distance / trigger percentage at the config boundary."""
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        if allow_none:
            value = float(default)
        else:
            raise ValueError(f"{field} must be numeric (got {raw!r})")
    elif isinstance(raw, bool):
        raise ValueError(f"{field} must be numeric (got bool)")
    else:
        try:
            value = float(raw.strip()) if isinstance(raw, str) else float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {field}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite (got {raw!r})")
    if value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{field} must be positive (got {raw!r})")
    return value


def _parse_trailing_enabled(raw, field: str) -> bool:
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("true", "1", "yes", "y", "on"):
            return True
        if text in ("false", "0", "no", "n", "off", ""):
            return False
    raise ValueError(f"{field} must be a boolean (got {raw!r})")


def normalize_trailing_config(config):
    """Return a config whose trailing/breakeven dicts are typed and validated.

    Raises ``ValueError`` for malformed values so callers can classify the
    preset as ``CONFIG_INVALID`` before submitting work to a worker.
    """
    from dataclasses import replace

    changes = {}
    for field_name, defaults in (
        ("trailing_target", (0.5, 0.3)),
        ("trailing_stop", (0.5, 0.3)),
    ):
        raw = getattr(config, field_name, {}) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{field_name} must be a mapping (got {type(raw).__name__})")
        if not raw:
            continue
        normalized = dict(raw)
        normalized["enabled"] = _parse_trailing_enabled(
            raw.get("enabled", False), f"{field_name}.enabled"
        )
        normalized["trail_after_profit_pct"] = parse_trail_after(
            raw.get("trail_after_profit_pct", defaults[0]),
            default=defaults[0],
        )
        normalized["trail_distance_pct"] = parse_trailing_pct(
            raw.get("trail_distance_pct", defaults[1]),
            field=f"{field_name}.trail_distance_pct",
            default=defaults[1],
        )
        changes[field_name] = normalized

    be_raw = getattr(config, "breakeven_stop", {}) or {}
    if not isinstance(be_raw, dict):
        raise ValueError("breakeven_stop must be a mapping")
    if be_raw:
        be = dict(be_raw)
        be["enabled"] = _parse_trailing_enabled(
            be_raw.get("enabled", False), "breakeven_stop.enabled"
        )
        be["breakeven_trigger_pct"] = parse_trailing_pct(
            be_raw.get("breakeven_trigger_pct", 0.5),
            field="breakeven_stop.breakeven_trigger_pct",
            default=0.5,
        )
        be["breakeven_buffer_pct"] = parse_trailing_pct(
            be_raw.get("breakeven_buffer_pct", 0.1),
            field="breakeven_stop.breakeven_buffer_pct",
            default=0.1,
        )
        changes["breakeven_stop"] = be

    if not changes:
        return config
    return replace(config, **changes)


def validate_trailing_config(config) -> list:
    """Validate trailing/breakeven settings; return list of error strings."""
    errors = []
    try:
        normalized = normalize_trailing_config(config)
    except ValueError as exc:
        return [str(exc)]

    for field_name in ("trailing_target", "trailing_stop"):
        raw = getattr(normalized, field_name, {}) or {}
        if raw.get("enabled", False):
            dist = raw.get("trail_distance_pct", 0.0)
            if dist <= 0:
                errors.append(
                    f"{field_name}.trail_distance_pct must be positive when enabled"
                )
    be = getattr(normalized, "breakeven_stop", {}) or {}
    if be.get("enabled", False):
        trig = be.get("breakeven_trigger_pct", 0.5)
        if trig <= 0 or trig > 1:
            errors.append(
                "breakeven_stop.breakeven_trigger_pct must be in (0, 1]"
            )
    return errors


def get_nonnegative_float(config, key, default):
    """Typed config getter: finite float >= 0 (0 is a valid, explicit value)."""
    raw = _raw_value(config, key, default)
    if _is_missing(raw):
        raw = default
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a finite nonnegative float (got bool {raw!r})")
    try:
        value = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a finite nonnegative float (got {raw!r})") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a finite nonnegative float (got {raw!r})")
    return value


def get_positive_float(config, key, default):
    """Typed config getter: finite float > 0."""
    raw = _raw_value(config, key, default)
    if _is_missing(raw):
        raw = default
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a finite positive float (got bool {raw!r})")
    try:
        value = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a finite positive float (got {raw!r})") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive float (got {raw!r})")
    return value


def get_nonnegative_int(config, key, default):
    """Typed config getter: integer >= 0 (0 is a valid, explicit value)."""
    raw = _raw_value(config, key, default)
    if _is_missing(raw):
        raw = default
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a nonnegative integer (got bool {raw!r})")
    try:
        if isinstance(raw, str):
            text = raw.strip()
            value_f = float(text)
            value = int(value_f)
            if value_f != value:
                raise ValueError
        elif isinstance(raw, float):
            value = int(raw)
            if raw != value:
                raise ValueError
        else:
            value = int(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a nonnegative integer (got {raw!r})") from None
    if value < 0:
        raise ValueError(f"{key} must be a nonnegative integer (got {raw!r})")
    return value


def get_positive_int(config, key, default):
    """Typed config getter: integer > 0."""
    value = get_nonnegative_int(config, key, default)
    if value <= 0:
        raise ValueError(f"{key} must be a positive integer (got {value!r})")
    return value


def get_boolean(config, key, default):
    """Typed config getter: bool (coerces 'true'/'1'/'false'/'0'/0/1)."""
    raw = _raw_value(config, key, default)
    if _is_missing(raw):
        raw = default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if raw == 0:
            return False
        if raw == 1:
            return True
        raise ValueError(f"{key} must be a boolean (got {raw!r})")
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("true", "1", "yes", "y", "on"):
            return True
        if text in ("false", "0", "no", "n", "off"):
            return False
    raise ValueError(f"{key} must be a boolean (got {raw!r})")


def resolve_config_value(config, key, default, getter, legacy_value):
    """Apply a typed getter behind ``config_validation_strict``.

    Strict mode returns the typed/coerced value (raising on invalid input).
    Non-strict mode keeps the legacy ``or default`` result and logs a warning
    whenever the strict interpretation differs from it, so latent config bugs
    are visible without changing live behavior.
    """
    strict = get_boolean(config, "config_validation_strict", False)
    if strict:
        return getter(config, key, default)
    raw = _raw_value(config, key, default)
    try:
        strict_value = getter(config, key, default)
    except (TypeError, ValueError) as exc:
        _config_log.warning(
            "[config-shadow] field=%s raw=%r legacy=%r strict=ERROR(%s)",
            key, raw, legacy_value, exc,
        )
        return legacy_value
    if strict_value != legacy_value:
        _config_log.warning(
            "[config-shadow] field=%s raw=%r legacy=%r strict=%r",
            key, raw, legacy_value, strict_value,
        )
    return legacy_value


def setup_pandas_strict_mode(config):
    strict = bool(getattr(config, "strict_pandas_mode", False))
    allow = getattr(config, "allow_chained_assignment", None)

    if allow is False or strict:
        pd.set_option("mode.chained_assignment", "raise")
        warnings.simplefilter("error", category=pd.errors.ChainedAssignmentError)
    elif allow is True:
        pd.set_option("mode.chained_assignment", "warn")
    else:
        pass


def defensive_copy(df, config=None):
    if config is not None and not bool(getattr(config, "defensive_copy_enabled", True)):
        return df
    return df.copy()


def mark_readonly(df, config=None):
    if config is not None and bool(getattr(config, "read_only_dataframe", False)):
        try:
            df.flags.writeable = False
        except (AttributeError, ValueError):
            pass
    return df


def isolate_ohlcv(df, config=None):
    mode = str(getattr(config, "backtest_isolation_mode", "strict") or "strict")
    if mode == "shared":
        return df
    if mode == "minimal":
        ohlcv = [c for c in ["open", "high", "low", "close", "volume", "datetime"]
                  if c in df.columns]
        return df[ohlcv].copy()
    return df.copy()


def reset_state_for_run(config=None):
    mode = str(getattr(config, "state_isolation_mode", "strict") or "strict") if config else "strict"
    if mode == "none":
        return
    _GLOBAL_STATE.clear()
    if mode == "strict":
        import gc
        gc.collect()


def sanitize_series(df, columns, config=None):
    if not bool(getattr(config, "nan_guard_enabled", True) if config is not None else True):
        return df

    ffill_limit = int(getattr(config, "nan_guard_ffill_limit", 5) if config is not None else 5)

    cols = columns if isinstance(columns, (list, tuple)) else [columns]
    for col in cols:
        if col not in df.columns:
            continue

        series = pd.to_numeric(df[col], errors="coerce")

        inf_mask = np.isinf(series)
        inf_count = int(inf_mask.sum())
        if inf_count > 0:
            print(f"  [NAN-GUARD] '{col}': {inf_count} Inf values replaced with NaN")
            series = series.where(~inf_mask, other=np.nan)

        before = int(series.isna().sum())
        if before == 0:
            continue

        series = series.ffill(limit=ffill_limit)
        after_ffill = int(series.isna().sum())

        series = series.bfill()
        after_bfill = int(series.isna().sum())

        if after_bfill > 0:
            remaining_pct = after_bfill / len(series) * 100
            print(f"  [NAN-GUARD] '{col}': {after_bfill}/{len(series)} NaN "
                  f"remain after sanitize ({remaining_pct:.1f}%) -- "
                  f"may indicate broken data source")
        elif after_ffill < before:
            fixed = before - after_bfill
            print(f"  [NAN-GUARD] '{col}': sanitized {fixed} NaN(s) "
                  f"(patched via ffill/bfill)")

        df[col] = series

    return df


def validate_no_nan(df, context="backtest", config=None):
    if not bool(getattr(config, "nan_guard_enabled", True) if config is not None else True):
        return

    max_nan_pct = float(getattr(config, "nan_guard_max_nan_pct", 5.0) if config is not None else 5.0)

    indicator_cols = [c for c in df.columns if c.startswith("ema_") or c.startswith("atr")]
    indicator_cols = [c for c in indicator_cols if c in df.columns]

    fatal_issues = []
    for col in indicator_cols:
        nan_count = int(df[col].isna().sum())
        if nan_count > 0:
            pct = nan_count / len(df) * 100
            if pct > max_nan_pct:
                fatal_issues.append(
                    f"column '{col}' has {nan_count}/{len(df)} NaN values "
                    f"({pct:.1f}% > limit {max_nan_pct}%)")

    if fatal_issues:
        raise ValueError(
            f"[NAN-GUARD] Fatal NaN detected in {context} -- "
            f"{len(fatal_issues)} column(s) exceed {max_nan_pct}% NaN limit:\n  " +
            "\n  ".join(fatal_issues) +
            "\n  The data source is likely broken or insufficient warm-up bars exist."
        )


def validate_signals_dataframe(df, timeout=None):
    issues = []

    required = ["signal", "entry_price", "stop_loss", "target",
                "ema_fast", "ema_slow", "ema_fast_slope_deg",
                "ema_slow_slope_deg", "atr"]
    for col in required:
        if col not in df.columns:
            issues.append(f"missing required column '{col}'")

    indicator_cols = ["ema_fast", "ema_slow", "ema_fast_slope_deg",
                      "ema_slow_slope_deg", "atr"]

    signalled = df["signal"] != 0
    total_signals = int(signalled.sum())

    if total_signals == 0:
        return

    for col in indicator_cols:
        if col in df.columns:
            nan_count = int(df[col].isna().sum())
            if nan_count > 0:
                pct = nan_count / len(df) * 100
                issues.append(f"column '{col}' has {nan_count}/{len(df)} NaN values ({pct:.1f}%)")

    slope_cols = ["ema_fast_slope_deg", "ema_slow_slope_deg"]
    for col in slope_cols:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) == 0:
                continue
            extreme = (vals.abs() > 90).sum()
            if extreme > 0:
                pct = extreme / len(vals) * 100
                issues.append(
                    f"column '{col}' has {extreme}/{len(vals)} values "
                    f"exceeding +/-90 deg ({pct:.1f}%)")

    atr_col = "atr"
    if atr_col in df.columns:
        atr_vals = df[atr_col].dropna()
        if len(atr_vals) > 0:
            neg_atr = int((atr_vals < 0).sum())
            zero_atr = int((atr_vals == 0).sum())
            if neg_atr > 0:
                issues.append(f"column 'atr' has {neg_atr} negative values")
            if zero_atr > 0:
                pct = zero_atr / len(atr_vals) * 100
                if pct > 5:
                    issues.append(
                        f"column 'atr' has {zero_atr}/{len(atr_vals)} "
                        f"zero values ({pct:.1f}%)")

    signal_mask = df["signal"].isin([1, -1])
    if signal_mask.any():
        for col in ["entry_price", "entry_trigger"]:
            if col in df.columns:
                nan_signals = int((signal_mask & df[col].isna()).sum())
                if nan_signals > 0:
                    issues.append(
                        f"column '{col}' is NaN on {nan_signals}/{total_signals} "
                        f"signal bars")

        sl_mask = signal_mask & df["stop_loss"].notna()
        tgt_mask = signal_mask & df["target"].notna()
        if sl_mask.any() and tgt_mask.any():
            long_sig = signal_mask & (df["signal"] == 1)
            short_sig = signal_mask & (df["signal"] == -1)

            if long_sig.any():
                long_ok = long_sig & sl_mask & tgt_mask
                if long_ok.any():
                    entry = df.loc[long_ok, "entry_price"]
                    sl = df.loc[long_ok, "stop_loss"]
                    tgt = df.loc[long_ok, "target"]
                    bad_sl = int((sl >= entry).sum())
                    bad_tgt = int((tgt <= entry).sum())
                    if bad_sl > 0:
                        issues.append(
                            f"LONG: {bad_sl} signal bars have stop_loss >= "
                            f"entry_price (SL below entry required)")
                    if bad_tgt > 0:
                        issues.append(
                            f"LONG: {bad_tgt} signal bars have target <= "
                            f"entry_price (target above entry required)")

            if short_sig.any():
                short_ok = short_sig & sl_mask & tgt_mask
                if short_ok.any():
                    entry = df.loc[short_ok, "entry_price"]
                    sl = df.loc[short_ok, "stop_loss"]
                    tgt = df.loc[short_ok, "target"]
                    bad_sl = int((sl <= entry).sum())
                    bad_tgt = int((tgt >= entry).sum())
                    if bad_sl > 0:
                        issues.append(
                            f"SHORT: {bad_sl} signal bars have stop_loss <= "
                            f"entry_price (SL above entry required)")
                    if bad_tgt > 0:
                        issues.append(
                            f"SHORT: {bad_tgt} signal bars have target >= "
                            f"entry_price (target below entry required)")

    if issues:
        prefix = "[DATA VALIDATION] "
        print(prefix + f"WARNINGS ({len(issues)} issue(s)):")
        for issue in issues:
            print(prefix + f"  - {issue}")


def identify_forming_bars(df, interval_minutes, config=None, now=None):
    """Mark bars that are still forming (incomplete) with is_forming=True.

    In live mode, the last bar(s) of today may be incomplete. Signals should
    not fire on partial bars where OHLC will change before bar close.

    Args:
        df: DataFrame with a 'datetime' column.
        interval_minutes: Bar interval in minutes (1 for 1min, 5 for 5min, etc.)
        config: BacktestConfig (optional). Checks live_only_closed_bars.
        now: Optional tz-aware replay session time. When provided it replaces
            the wall clock for BOTH the forming comparison and the same-day
            check, so historical replays compare replayed bars against the
            replayed session (never the real wall clock, whose date never
            matches the replayed session).

    Returns:
        DataFrame with 'is_forming' column added (True if bar incomplete).
    """
    if config is not None and not bool(getattr(config, "live_only_closed_bars", True)):
        df["is_forming"] = False
        return df

    live_mode = bool(getattr(config, "live_mode", False) if config is not None else False)
    if not live_mode:
        df["is_forming"] = False
        return df

    df["is_forming"] = False
    if len(df) == 0:
        return df

    from .timezone import IST, ist_now, SESSION_END_HOUR, SESSION_END_MINUTE
    if now is not None:
        now_ts = pd.Timestamp(now)
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize(IST)
        else:
            now_ts = now_ts.tz_convert(IST)
        today = now_ts.date()
    else:
        now_ist = ist_now()
        now_ts = pd.Timestamp(now_ist)
        today = now_ist.date()
    eod_early = int(getattr(config, "live_eod_early_resolve_seconds", 5) if config is not None else 5)

    if eod_early > 0:
        market_close = now_ts.replace(hour=SESSION_END_HOUR, minute=SESSION_END_MINUTE,
                                      second=0, microsecond=0)
        seconds_to_close = (market_close - now_ts).total_seconds()
        if seconds_to_close <= eod_early:
            return df

    interval = int(interval_minutes)
    labels = pd.to_datetime(df["datetime"])
    tz_aware = hasattr(labels.dtype, 'tz') and labels.dtype.tz is not None

    if interval > 1:
        # Higher timeframes from the live feed are resampled with
        # closed="right", label="right": the label is the bucket's END time
        # (e.g. the 10-min bar labelled 09:40 covers 09:31-09:40). Treat the
        # label as the end; the bucket stays "forming" until its final
        # 1-minute component has closed (label + 1 minute).
        bar_starts = labels - pd.Timedelta(minutes=interval)
        bar_ends = labels + pd.Timedelta(minutes=1)
    else:
        # Raw 1-minute bars are labelled by their start time.
        bar_starts = labels
        bar_ends = labels + pd.Timedelta(minutes=1)

    if not tz_aware:
        # Bars are naive (labelled in IST wall time). Localize to IST so they
        # compare correctly against the IST-aware `now`, never the machine's
        # local clock, which may be in another timezone.
        bar_starts = bar_starts.dt.tz_localize(IST)
        bar_ends = bar_ends.dt.tz_localize(IST)

    forming = (bar_starts <= now_ts) & (now_ts < bar_ends)

    bar_dates = pd.to_datetime(df["datetime"])
    if tz_aware:
        is_today = bar_dates.dt.tz_convert(IST).dt.date == today
    else:
        is_today = bar_dates.dt.date == today
    df["is_forming"] = forming & is_today

    forming_count = int(df["is_forming"].sum())
    if forming_count > 0:
        forming_bars = df.loc[df["is_forming"], "datetime"].astype(str).tolist()
        print(f"  [LIVE] {forming_count} forming bar(s) excluded: {forming_bars}")

    return df
