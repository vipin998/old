"""Central column-name registry to prevent cross-component collisions.

Multiple components (strategy, backtest service, performance analyzer) add
columns to DataFrames. Generic names like ``signal``, ``trend`` or ``atr`` can
silently overwrite each other when two components use the same name with
different semantics. This module provides:

- ``add_column`` / ``register_column``: guarded column assignment.
- ``normalize_column_name`` / ``find_column_collisions``: case/underscore
  insensitive duplicate detection.
- ``namespaced_name`` / ``strip_component_prefix``: optional component prefixes
  with CSV-export stripping.
"""

import re
from collections import defaultdict

# normalized column name -> owning component name (or None if unknown).
COLUMN_REGISTRY = {}

# Known component prefixes (longest-first for unambiguous stripping).
_COMPONENT_PREFIXES = (
    "ema_strategy_",
    "backtest_service_",
    "performance_analyzer_",
    "bt_",
    "pa_",
)


def normalize_column_name(name) -> str:
    """Normalize a column name for collision comparison (case-insensitive,
    ignores underscores and other non-alphanumerics)."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def reset_column_registry() -> None:
    COLUMN_REGISTRY.clear()


def namespaced_name(component, name) -> str:
    """Prefix ``name`` with ``component`` (e.g. ema_strategy + signal)."""
    component = str(component or "").strip()
    return f"{component}_{name}" if component else str(name)


def strip_component_prefix(name) -> str:
    """Remove a known component prefix from a column name."""
    name = str(name)
    for prefix in _COMPONENT_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def register_column(name, component=None) -> str:
    """Record a column name as owned by ``component``.

    Raises if the normalized name is already owned by a *different* component
    and the column is about to be (re)assigned.
    """
    key = normalize_column_name(name)
    owner = COLUMN_REGISTRY.get(key)
    if owner is not None and (component is None or owner != component):
        raise ValueError(
            f"Column '{name}' already registered by component '{owner}' "
            f"(attempted by '{component or 'unknown'}')"
        )
    COLUMN_REGISTRY[key] = component
    return name


def add_column(df, name, values, component=None,
               namespace_enabled=False, collision_check_enabled=True):
    """Assign a column while guarding against cross-component name collisions.

    When ``namespace_enabled`` and a ``component`` is provided, the stored name
    is prefixed (``component_name``). Otherwise the original name is used.
    """
    final_name = namespaced_name(component, name) if (namespace_enabled and component) else str(name)

    if collision_check_enabled:
        key = normalize_column_name(final_name)
        owner = COLUMN_REGISTRY.get(key)
        if owner is not None and (component is None or owner != component) and final_name in df.columns:
            raise ValueError(
                f"Column '{final_name}' already exists (added by another component "
                f"'{owner or 'unknown'}'). Refusing to overwrite."
            )
        COLUMN_REGISTRY[key] = component

    df[final_name] = values
    return df


def find_column_collisions(columns):
    """Return [(normalized_name, [original names]), ...] for duplicate columns.

    Duplicates are detected after case/underscore normalization so ``ema_signal``
    and ``EMA_Signal`` are treated as the same column.
    """
    groups = defaultdict(list)
    for c in columns:
        groups[normalize_column_name(c)].append(c)
    return [(norm, names) for norm, names in groups.items() if len(names) > 1]


def validate_no_column_collisions(df, context="backtest"):
    """Raise if any column name collides after normalization."""
    collisions = find_column_collisions(list(df.columns))
    if collisions:
        details = "; ".join(f"{norm}: {names}" for norm, names in collisions)
        raise ValueError(
            f"[COLUMN-COLLISION] Duplicate column names detected in {context} "
            f"(case/underscore-insensitive): {details}"
        )
    return df


def strip_component_prefixes(df):
    """Return a copy with component prefixes removed from column names.

    Only strips when the stripped names remain unique (so stripping never
    introduces a new collision). Meant for user-facing CSV exports.
    """
    mapping = {}
    for c in df.columns:
        stripped = strip_component_prefix(c)
        if stripped != c:
            mapping[c] = stripped
    if not mapping:
        return df
    stripped_names = [strip_component_prefix(c) for c in df.columns]
    if len(set(normalize_column_name(n) for n in stripped_names)) != len(stripped_names):
        return df  # stripping would collide; leave as-is
    return df.rename(columns=mapping)
