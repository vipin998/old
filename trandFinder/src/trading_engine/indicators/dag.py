import logging
import time

import numpy as np
import pandas as pd

_dag_log = logging.getLogger(__name__)


INDICATORS = {
    "close_filled": {
        "deps": ["close"],
        "config_keys": ["ema_seed_first_valid"],
    },
    "ema_fast": {
        "deps": ["close_filled"],
        "config_keys": ["ema_fast_period", "ema_adjust_true"],
    },
    "ema_slow": {
        "deps": ["close_filled"],
        "config_keys": ["ema_slow_period", "ema_adjust_true"],
    },
    "ema_fast_slope_deg": {
        "deps": ["ema_fast"],
        "config_keys": [],
    },
    "ema_slow_slope_deg": {
        "deps": ["ema_slow"],
        "config_keys": [],
    },
    "atr": {
        "deps": ["high", "low", "close"],
        "config_keys": ["atr_period", "atr_period_override", "atr_use_time_window",
                        "atr_time_window_minutes", "timeframe"],
    },
}


_TF_TO_MINUTES = {
    "1min": 1, "2min": 2, "3min": 3, "5min": 5,
    "10min": 10, "15min": 15, "30min": 30,
    "1h": 60, "4h": 240, "1d": 1440,
}


# ---------------------------------------------------------------------------
# internal compute helpers
# ---------------------------------------------------------------------------

def _compute_close_filled(df, config):
    close = df["close"].copy()
    if not bool(getattr(config, "ema_seed_first_valid", True)):
        return close

    _nan_mask = close.isna()
    if not _nan_mask.any():
        return close

    _first_valid_idx = close.first_valid_index()
    if _first_valid_idx is None:
        raise ValueError(
            "[EMA-SEED] No valid close data - entire close column is NaN. "
            "Check data source or date range."
        )
    _lead_nan = int(_nan_mask[:_first_valid_idx].sum()) if _first_valid_idx > 0 else 0
    if _lead_nan > 0:
        close.loc[:_first_valid_idx - 1] = close.loc[_first_valid_idx]
        print(f"  [EMA-SEED] Filled {_lead_nan} leading NaN close values "
              f"with first valid close={close.loc[_first_valid_idx]:.2f}")

    return close


def _resolve_atr_period(config):
    override = getattr(config, "atr_period_override", None)
    if override is not None:
        return max(1, int(override))

    use_tw = bool(getattr(config, "atr_use_time_window", True))
    if not use_tw:
        return max(1, int(getattr(config, "atr_period", 14) or 14))

    tw_minutes = int(getattr(config, "atr_time_window_minutes", 60) or 60)
    tf_value = getattr(config, "timeframe", None)
    if tf_value is None:
        return max(1, int(getattr(config, "atr_period", 14) or 14))

    tf_str = tf_value.value if hasattr(tf_value, "value") else str(tf_value)
    tf_min = _TF_TO_MINUTES.get(tf_str)
    if tf_min is None:
        return max(1, int(getattr(config, "atr_period", 14) or 14))

    return max(1, int(round(tw_minutes / tf_min)))


# ---------------------------------------------------------------------------
# per-indicator compute functions  (pure: return Series, no df mutation)
# ---------------------------------------------------------------------------

def _compute_ema_fast(df, config):
    fast = int(config.ema_fast_period or 9)
    _adjust = bool(getattr(config, "ema_adjust_true", False))
    return df["close_filled"].ewm(span=fast, adjust=_adjust).mean()


def _compute_ema_slow(df, config):
    slow = int(config.ema_slow_period or 15)
    _adjust = bool(getattr(config, "ema_adjust_true", False))
    return df["close_filled"].ewm(span=slow, adjust=_adjust).mean()


def _compute_ema_slope_fast(df, config):
    return np.degrees(np.arctan(df["ema_fast"].diff()))


def _compute_ema_slope_slow(df, config):
    return np.degrees(np.arctan(df["ema_slow"].diff()))


def _compute_atr(df, config):
    atr_period = _resolve_atr_period(config)
    tr1 = (df["high"] - df["low"]).abs()
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    return tr.ewm(alpha=1 / atr_period, adjust=False).mean()


_COMPUTE_FUNCS = {
    "close_filled": _compute_close_filled,
    "ema_fast": _compute_ema_fast,
    "ema_slow": _compute_ema_slow,
    "ema_fast_slope_deg": _compute_ema_slope_fast,
    "ema_slow_slope_deg": _compute_ema_slope_slow,
    "atr": _compute_atr,
}


# ---------------------------------------------------------------------------
# topological sort (Kahn's algorithm)
# ---------------------------------------------------------------------------

def _topological_sort(indicators):
    indicator_names = set(indicators.keys())
    in_degree = {}
    dependents = {name: [] for name in indicators}

    for name, spec in indicators.items():
        deps_in_dag = [d for d in spec["deps"] if d in indicator_names]
        in_degree[name] = len(deps_in_dag)
        for dep in deps_in_dag:
            dependents[dep].append(name)

    queue = [name for name, deg in in_degree.items() if deg == 0]
    order = []

    while queue:
        name = queue.pop(0)
        order.append(name)
        for dependent in dependents[name]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    if len(order) != len(indicators):
        remaining = set(indicators.keys()) - set(order)
        raise ValueError(
            f"[INDICATOR-DAG] Cycle detected in indicator DAG. "
            f"Unresolved indicators: {sorted(remaining)}"
        )

    return order


# ---------------------------------------------------------------------------
# candle angle (ATR-normalized; batch parity with the incremental path)
#
# The ratio is preserved raw (including 0.0 doji and negative bear bodies);
# the derived angle applies the hard quality gates: finite positive ATR at or
# above the floor (inclusive), |body/ATR| strictly above the body floor,
# volatility-outlier exclusion, and NaN (never 0) for every rejected bar.
# ---------------------------------------------------------------------------

def _compute_candle_body_atr_ratio(df, config):
    """Raw (close - open) / ATR ratio, preserved exactly.

    NaN wherever ATR is non-positive or non-finite; a doji yields exactly 0.0
    (the ratio is preserved, not dropped - see test_candle_angle.py).
    """
    atr = pd.to_numeric(df["atr"], errors="coerce")
    atr_safe = atr.where((atr > 0) & np.isfinite(atr))
    return (df["close"] - df["open"]) / atr_safe


def _compute_candle_angle_outlier(df, config):
    """Volatility-outlier mask: ATR more than ``mult`` x its rolling mean.

    ``candle_angle_atr_outlier_mult <= 0`` disables the check entirely.
    The rolling window is the resolved ATR period (or ``atr_period_override``
    when set); incomplete windows are never outliers.
    """
    mult = float(getattr(config, "candle_angle_atr_outlier_mult", 0.0) or 0.0)
    if mult <= 0:
        return pd.Series(False, index=df.index, dtype=bool)
    override = getattr(config, "atr_period_override", None)
    period = max(1, int(override)) if override is not None else _resolve_atr_period(config)
    atr = pd.to_numeric(df["atr"], errors="coerce")
    base = atr.rolling(period, min_periods=period).mean()
    return (atr > mult * base).fillna(False).astype(bool)


def _compute_candle_angle_atr_deg(df, config):
    """ATR-normalized candle angle in degrees (arctan of body/ATR ratio).

    Reuses precomputed ``candle_body_atr_ratio`` / ``candle_angle_outlier``
    columns when present. Rejected bars (bad ATR, negligible body, outlier)
    are NaN - never a silent zero.
    """
    atr = pd.to_numeric(df["atr"], errors="coerce")
    if "candle_body_atr_ratio" in df.columns:
        ratio = pd.to_numeric(df["candle_body_atr_ratio"], errors="coerce")
    else:
        ratio = _compute_candle_body_atr_ratio(df, config)
    if "candle_angle_outlier" in df.columns:
        outlier = df["candle_angle_outlier"].fillna(False).astype(bool)
    else:
        outlier = _compute_candle_angle_outlier(df, config)

    min_atr = float(getattr(config, "candle_angle_min_atr", 0.0) or 0.0)
    min_body = float(getattr(config, "candle_angle_min_body_atr", 0.0) or 0.0)

    atr_ok = np.isfinite(atr) & (atr >= min_atr)
    body_ok = ratio.abs() > (min_body if min_body > 0 else 0.0)
    valid = atr_ok & body_ok & np.isfinite(ratio) & ~outlier.to_numpy()
    angle = np.where(valid.to_numpy(), np.degrees(np.arctan(ratio)), np.nan)
    return pd.Series(angle, index=df.index)


def validate_candle_angle_inputs(df, config, *, ignore_first_bar: bool = False):
    """Hard input-quality gate for the candle-angle computation.

    Raises ValueError on non-finite OHLC or an excessive share of invalid
    (non-finite / non-positive) ATR bars. ``candle_angle_enabled=False``
    opts out. A leading warm-up NaN in ATR is tolerated while its share is
    within ``candle_angle_max_bad_atr_pct``.

    ``ignore_first_bar=True`` additionally exempts the FIRST bar's ATR from
    the bad share: the pipeline's ewm ATR always seeds a leading NaN (its
    TR needs the previous close), so a tiny warm-up frame must not trip the
    share limit because of the unavoidable seed.  Direct callers (tests /
    audits) default to False and get the strict contract.
    """
    if not bool(getattr(config, "candle_angle_enabled", True)):
        return
    ohlc_cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
    if ohlc_cols:
        finite = np.isfinite(
            pd.to_numeric(df[ohlc_cols].stack(), errors="coerce")
        )
        if not bool(finite.all()):
            raise ValueError(
                "[candle-angle] Input validation failed: non-finite OHLC "
                "values present"
            )
    if "atr" in df.columns and len(df) > 0:
        atr = pd.to_numeric(df["atr"], errors="coerce")
        bad = ~np.isfinite(atr) | (atr <= 0)
        if ignore_first_bar:
            bad = bad.copy()
            bad.iloc[0] = False  # the single-bar frame IS the seed bar
        bad_count = int(bad.sum())
        bad_pct = bad_count / len(atr) * 100.0
        max_bad = float(
            getattr(config, "candle_angle_max_bad_atr_pct", 5.0) or 0.0
        )
        if bad_pct > max_bad:
            raise ValueError(
                f"[candle-angle] ATR invalid: {bad_count}/{len(atr)} bars "
                f"({bad_pct:.1f}% > {max_bad:.1f}% limit)"
            )


def log_candle_events(df, config):
    """Count (and log) EMA crossovers + candle-angle formations.

    Both boundaries are inclusive (angle == min_deg counts as a formation;
    an equal-EMA prior bar counts as a crossover); a formation requires the
    PREVIOUS bar to be on the other side so it cannot re-fire every bar.
    Returns counts keyed by ``ema_cross_up``/``ema_cross_dn`` and
    ``angle_form_bull``/``angle_form_bear``.
    """
    counts = {
        "angle_form_bull": 0, "angle_form_bear": 0,
        "ema_cross_up": 0, "ema_cross_dn": 0,
    }

    if bool(getattr(config, "log_ema_crossovers", True)) and {
        "ema_fast", "ema_slow"
    } <= set(df.columns):
        fast = pd.to_numeric(df["ema_fast"], errors="coerce")
        slow = pd.to_numeric(df["ema_slow"], errors="coerce")
        up = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        dn = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        counts["ema_cross_up"] = int(up.fillna(False).sum())
        counts["ema_cross_dn"] = int(dn.fillna(False).sum())
        for idx in df.index[up.fillna(False)]:
            _dag_log.info(
                "[ema-cross] UP @ %s fast=%.2f slow=%.2f",
                df["datetime"].at[idx] if "datetime" in df.columns else idx,
                float(fast.at[idx]), float(slow.at[idx]),
            )
        for idx in df.index[dn.fillna(False)]:
            _dag_log.info(
                "[ema-cross] DOWN @ %s fast=%.2f slow=%.2f",
                df["datetime"].at[idx] if "datetime" in df.columns else idx,
                float(fast.at[idx]), float(slow.at[idx]),
            )

    if bool(getattr(config, "log_candle_angle_events", True)) and (
        "candle_angle_atr_deg" in df.columns
    ):
        angle = pd.to_numeric(df["candle_angle_atr_deg"], errors="coerce")
        ratio = (
            pd.to_numeric(df["candle_body_atr_ratio"], errors="coerce")
            if "candle_body_atr_ratio" in df.columns else pd.Series(np.nan, index=df.index)
        )
        min_deg = float(getattr(config, "candle_angle_min_deg", 15.0) or 15.0)
        bull = (angle >= min_deg) & (angle.shift(1) < min_deg)
        bear = (angle <= -min_deg) & (angle.shift(1) > -min_deg)
        counts["angle_form_bull"] = int(bull.fillna(False).sum())
        counts["angle_form_bear"] = int(bear.fillna(False).sum())
        for idx in df.index[bull.fillna(False)]:
            _dag_log.info(
                "[candle-angle] BULL form @ %s angle=%.1f deg body_atr=%.3f",
                df["datetime"].at[idx] if "datetime" in df.columns else idx,
                float(angle.at[idx]), float(ratio.at[idx]),
            )
        for idx in df.index[bear.fillna(False)]:
            _dag_log.info(
                "[candle-angle] BEAR form @ %s angle=%.1f deg body_atr=%.3f",
                df["datetime"].at[idx] if "datetime" in df.columns else idx,
                float(angle.at[idx]), float(ratio.at[idx]),
            )
    return counts


# ---------------------------------------------------------------------------
# freshness tracking
# ---------------------------------------------------------------------------

_dag_pipeline_counter = 0


def _compute_pipeline_id(config):
    global _dag_pipeline_counter
    _dag_pipeline_counter += 1
    return f"{_dag_pipeline_counter}_{time.time():.4f}"


def check_column_freshness(df, column, pipeline_id):
    if column not in df.columns:
        return
    dag_meta = df.attrs.get("_dag_computed", {})
    computed_at = dag_meta.get(column)
    if computed_at is None:
        raise ValueError(
            f"[INDICATOR-DAG] Column '{column}' has no _computed_at metadata. "
            f"It may be stale from a previous run or was produced outside the DAG."
        )
    if computed_at != pipeline_id:
        raise ValueError(
            f"[INDICATOR-DAG] Column '{column}' was computed in pipeline "
            f"'{computed_at}' but current pipeline is '{pipeline_id}'. "
            f"Stale indicator column - DataFrame likely reused across runs."
        )


# ---------------------------------------------------------------------------
# dependency validation
# ---------------------------------------------------------------------------

def validate_dependencies(df, indicator_defs):
    indicator_names = set(indicator_defs.keys())
    all_deps = set()
    for spec in indicator_defs.values():
        all_deps.update(spec["deps"])

    source_deps = all_deps - indicator_names
    missing = [d for d in source_deps if d not in df.columns]
    if missing:
        raise ValueError(
            f"[INDICATOR-DAG] Source data columns required by indicators "
            f"are missing from the DataFrame: {missing}. "
            f"Expected: {sorted(source_deps)}. "
            f"Available: {sorted(df.columns.tolist())}"
        )


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

def compute_indicators_dag(df, config):
    order = _topological_sort(INDICATORS)
    dep_validation = bool(getattr(config, "indicator_dependency_validation", True))
    freshness = bool(getattr(config, "indicator_freshness_check", True))
    pipeline_id = _compute_pipeline_id(config) if freshness else None
    _dag_log.debug("[dag] computing %d indicator(s) on %d rows", len(order), len(df))

    if dep_validation:
        validate_dependencies(df, INDICATORS)

    for name in order:
        spec = INDICATORS[name]

        for dep in spec["deps"]:
            if dep not in df.columns:
                raise ValueError(
                    f"[INDICATOR-DAG] Indicator '{name}' requires '{dep}' "
                    f"which is not in the DataFrame. Did you forget to compute it?"
                )

        t0 = time.perf_counter()
        series = _COMPUTE_FUNCS[name](df, config)
        elapsed = time.perf_counter() - t0
        df[name] = series

        if pipeline_id is not None:
            dag_meta = df.attrs.setdefault("_dag_computed", {})
            dag_meta[name] = pipeline_id

        if elapsed > 0.010:
            print(f"  [DAG] {name}: {elapsed*1000:.1f}ms")

    # Candle-angle columns are computed AFTER the DAG loop on purpose: they
    # are derived quality columns, not sanitized indicators - a rejected bar
    # (doji / bad ATR / outlier) must stay NaN, never ffilled or zeroed.
    if bool(getattr(config, "candle_angle_enabled", True)):
        # The pipeline's ewm ATR seeds a leading NaN by construction; the
        # seed bar is exempt from the bad-ATR share limit.
        validate_candle_angle_inputs(df, config, ignore_first_bar=True)
        df["candle_body_atr_ratio"] = _compute_candle_body_atr_ratio(df, config)
        df["candle_angle_outlier"] = _compute_candle_angle_outlier(df, config)
        df["candle_angle_atr_deg"] = _compute_candle_angle_atr_deg(df, config)
        counts = log_candle_events(df, config)
        _dag_log.info(
            "[candle-angle] events | ema_up=%d ema_dn=%d bull=%d bear=%d",
            counts["ema_cross_up"], counts["ema_cross_dn"],
            counts["angle_form_bull"], counts["angle_form_bear"],
        )

    return df


# ---------------------------------------------------------------------------
# import-time validation
# ---------------------------------------------------------------------------

def _validate_dag():
    missing_funcs = set(INDICATORS) - set(_COMPUTE_FUNCS)
    if missing_funcs:
        raise RuntimeError(
            f"[INDICATOR-DAG] Indicator(s) without compute functions: "
            f"{sorted(missing_funcs)}"
        )

    extra_funcs = set(_COMPUTE_FUNCS) - set(INDICATORS)
    if extra_funcs:
        raise RuntimeError(
            f"[INDICATOR-DAG] Compute function(s) without indicator definitions: "
            f"{sorted(extra_funcs)}"
        )

    indicator_names = set(INDICATORS.keys())
    source_columns = {"open", "high", "low", "close", "volume", "datetime"}
    valid_deps = indicator_names | source_columns

    for name, spec in INDICATORS.items():
        if name in spec.get("deps", []):
            raise RuntimeError(
                f"[INDICATOR-DAG] Indicator '{name}' depends on itself."
            )
        unknown = [d for d in spec["deps"] if d not in valid_deps]
        if unknown:
            raise RuntimeError(
                f"[INDICATOR-DAG] Indicator '{name}' has unknown "
                f"dependencies: {unknown}. "
                f"Valid deps: {sorted(valid_deps)}"
            )

    _topological_sort(INDICATORS)


_validate_dag()
