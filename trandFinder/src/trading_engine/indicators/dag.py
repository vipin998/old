import logging
import time

import numpy as np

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
