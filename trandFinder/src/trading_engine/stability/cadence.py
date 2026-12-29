"""Intraday trade-cadence model for the dynamic metrics threshold.

Derives, from the historical (warmup) window's closed trades, how many
closed trades a preset/timeframe typically has accumulated by each minute
of the trading day. The stability engine uses this to relax
STABILITY_MIN_TRADES_FOR_METRICS early in the session (market opens
09:15): a 10min preset cannot close 3 trades by 09:30, so without the
relaxation it sits at OBSERVE/0x and misses the morning trend.

Today's own closes are excluded from the expectation (lookahead guard),
and when no usable history exists callers fall back to the static
STABILITY_MIN_TRADES_FOR_METRICS.
"""

from __future__ import annotations

import bisect
import os
from datetime import datetime

import pandas as pd

SESSION_START_MINUTE = 9 * 60 + 15   # 09:15
SESSION_END_MINUTE = 15 * 60 + 30    # 15:30

_DEFAULT_DYNAMIC = True
_DEFAULT_PERCENTILE = 50.0
_DEFAULT_COVERAGE = 1.0


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except (TypeError, ValueError):
        return float(default)


def dynamic_min_trades_enabled() -> bool:
    """True when the metrics floor is relaxed from the warmup cadence."""
    return _env_flag("STABILITY_DYNAMIC_MIN_TRADES", _DEFAULT_DYNAMIC)


def cadence_percentile() -> float:
    """Percentile across warmup days used for the expected trade count."""
    return _env_float("STABILITY_CADENCE_PERCENTILE", _DEFAULT_PERCENTILE)


def cadence_coverage() -> float:
    """Fraction of the historically expected closes required today."""
    return _env_float("STABILITY_CADENCE_COVERAGE", _DEFAULT_COVERAGE)


def build_intraday_cadence(
    history_closed: pd.DataFrame,
    percentile: float = 50.0,
    today_date: str | None = None,
) -> dict:
    """Build {timeframe: {minute_of_day: expected_cum_closed_trades}}.

    ``history_closed`` is the full simulated window's closed trades (warmup
    days + today) as produced by StabilityEngineMixin._closed_trades_df -
    columns exit_time, pnl and (optionally) timeframe.

    Rows exiting on ``today_date`` are dropped so today's closes cannot
    leak into the expectation. The value for each minute-of-day is the
    chosen percentile, across warmup days, of cumulative closed-trade
    counts up to that minute. The inner dict is a step function: only
    minutes where the expectation changes are stored. Returns {} when no
    usable history exists.
    """
    if history_closed is None or history_closed.empty:
        return {}
    if "exit_time" not in history_closed.columns:
        return {}

    df = history_closed.copy()
    df["_exit_dt"] = pd.to_datetime(df["exit_time"], errors="coerce")
    df = df[df["_exit_dt"].notna()]
    if df.empty:
        return {}

    if today_date:
        today_key = str(today_date).replace("-", "")
        df = df[df["_exit_dt"].dt.strftime("%Y%m%d") != today_key]
    if df.empty:
        return {}

    tf_col = "timeframe" if "timeframe" in df.columns else None
    frames: dict[str, pd.DataFrame] = {"all": df}
    if tf_col:
        for tf, g in df.groupby(tf_col, dropna=False):
            frames[str(tf)] = g

    n_minutes = SESSION_END_MINUTE - SESSION_START_MINUTE + 1
    quantile = max(0.0, min(100.0, float(percentile))) / 100.0

    cadence: dict[str, dict[int, float]] = {}
    for tf, g in frames.items():
        g = g.copy()
        g["_day"] = g["_exit_dt"].dt.strftime("%Y%m%d")
        g["_min"] = g["_exit_dt"].dt.hour * 60 + g["_exit_dt"].dt.minute
        days = sorted(g["_day"].unique())

        # Per warmup day: cumulative closed-trade count over the session grid.
        cum_by_day = {}
        for day in days:
            per_minute = {}
            for m in g.loc[g["_day"] == day, "_min"]:
                m = int(m)
                if m < SESSION_START_MINUTE:
                    m = SESSION_START_MINUTE
                if m > SESSION_END_MINUTE:
                    continue
                per_minute[m] = per_minute.get(m, 0) + 1
            run = 0
            cum = [0] * n_minutes
            for i in range(n_minutes):
                run += per_minute.get(SESSION_START_MINUTE + i, 0)
                cum[i] = run
            cum_by_day[day] = cum

        # Expected value per minute = percentile across warmup days.
        step: dict[int, float] = {}
        prev: float | None = None
        for i in range(n_minutes):
            val = float(pd.Series([cum_by_day[d][i] for d in days]).quantile(quantile))
            if prev is None or abs(val - prev) > 1e-9:
                step[SESSION_START_MINUTE + i] = val
            prev = val
        cadence[tf] = step
    return cadence


def expected_trades_by_time(cadence: dict, timeframe, now: datetime) -> float | None:
    """Historically expected cumulative closed trades by ``now``.

    Looks up the preset's own timeframe bucket first, then the all-
    timeframes bucket. Returns None when cadence has no usable entry, so
    callers fall back to the static threshold.
    """
    if not cadence:
        return None
    step = cadence.get(str(timeframe)) or cadence.get("all")
    if not step:
        return None
    minute = now.hour * 60 + now.minute
    keys = sorted(step)
    idx = bisect.bisect_right(keys, minute) - 1
    if idx < 0:
        return 0.0
    return float(step[keys[idx]])
