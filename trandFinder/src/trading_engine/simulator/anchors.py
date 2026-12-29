"""Synthetic HTF anchors and optimizer merge/lag harness."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from trading_engine.execution.optimizer_tf import OptimizerTfMixin
from trading_engine.models import BacktestConfig, TimeFrame


class RecordingStrategy:
    """Minimal strategy stub capturing the exact frame passed to gates."""

    def __init__(self) -> None:
        self.received: Optional[pd.DataFrame] = None
        self.received_config: Any = None

    @staticmethod
    def min_bars_required(cfg) -> int:
        return 0

    def generate_signals(self, data: pd.DataFrame, cfg) -> pd.DataFrame:
        self.received = data.copy()
        self.received_config = cfg
        out = data.copy()
        out["signal"] = 0
        return out


class RecordingStrategyFactory:
    def __init__(self, strategy: RecordingStrategy) -> None:
        self._strategy = strategy

    def create(self, strategy_type):
        return self._strategy


def make_anchor(
    datetimes: Any,
    *,
    values: Optional[Dict[str, Any]] = None,
    seed: int = 11,
    trend_column: str = "htf_trend",
    slope_column: str = "htf_slope",
    strength_column: str = "htf_strength",
) -> pd.DataFrame:
    """Build a synthetic HTF anchor frame aligned to ``datetimes``.

    Values can be supplied explicitly as scalars/sequences; otherwise a
    deterministic varying series is generated so shift/lag tests can detect
    a same-bar leak.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(datetimes))
    n = len(idx)
    rng = np.random.default_rng(int(seed))
    if values is None:
        values = {}
    trend = values.get(trend_column, values.get("trend"))
    slope = values.get(slope_column, values.get("slope"))
    strength = values.get(strength_column, values.get("strength"))
    if trend is None:
        trend = [int(x) for x in rng.integers(-1, 2, size=n)]
    elif np.isscalar(trend):
        trend = [int(trend)] * n
    if slope is None:
        slope = [round(float(x), 4) for x in rng.normal(0.0, 0.7, size=n)]
    elif np.isscalar(slope):
        slope = [float(slope)] * n
    if strength is None:
        strength = [round(float(x), 4) for x in rng.uniform(0.0, 1.0, size=n)]
    elif np.isscalar(strength):
        strength = [float(strength)] * n
    return pd.DataFrame(
        {
            "datetime": idx,
            trend_column: list(trend),
            slope_column: list(slope),
            strength_column: list(strength),
        }
    )


def run_optimizer_merge(
    data: pd.DataFrame,
    anchor: Optional[pd.DataFrame] = None,
    secondary: Optional[pd.DataFrame] = None,
    *,
    config: Optional[BacktestConfig] = None,
    timeframe: str = "1min",
    anchor_values: Optional[Dict[str, Any]] = None,
    secondary_values: Optional[Dict[str, Any]] = None,
    seed: int = 11,
) -> pd.DataFrame:
    """Run real ``OptimizerTfMixin._run_optimizer_tfs`` merge/lag on frames.

    Returns the exact frame received by the downstream strategy (after HTF
    merge and forward lag).
    """
    frame = data.copy()
    if "datetime" not in frame.columns:
        raise ValueError("optimizer_merge requires a datetime column")
    dts = pd.to_datetime(frame["datetime"])
    if anchor is None:
        anchor = make_anchor(dts, values=anchor_values, seed=seed)
    if secondary is None and secondary_values is not None:
        secondary = make_anchor(dts, values=secondary_values, seed=seed + 1)
    if secondary is None:
        secondary = make_anchor(
            dts,
            values=secondary_values or {
                "htf_trend": -1,
                "htf_slope": -0.25,
                "htf_strength": 0.4,
            },
            seed=seed + 1,
        )

    if config is None:
        cfg = BacktestConfig(
            symbol="NIFTY",
            start_date=str(dts.iloc[0].date()) if len(dts) else "2026-01-05",
            end_date=str(dts.iloc[-1].date()) if len(dts) else "2026-01-05",
            timeframe=TimeFrame(timeframe),
            tf_skip_on_insufficient_data=False,
            htf_backtest_live_parity=True,
            htf_lag_bars=1,
        )
    else:
        cfg = config
        try:
            cfg = replace(cfg, tf_skip_on_insufficient_data=False)
        except Exception:
            pass

    strategy = RecordingStrategy()
    optimizer = OptimizerTfMixin()
    optimizer.strategy_factory = RecordingStrategyFactory(strategy)
    tf_obj = timeframe if isinstance(timeframe, TimeFrame) else TimeFrame(str(timeframe))
    tf_name = tf_obj.value
    rows = optimizer._run_optimizer_tfs(
        [tf_obj],
        {tf_name: frame},
        cfg,
        "signals",
        None,
        False,
        False,
        {tf_name: anchor.copy()},
        {tf_name: secondary.copy()},
        1000,
        1000,
        1000,
    )
    if strategy.received is None:
        detail = rows[0].get("error") if rows else "no rows"
        raise RuntimeError(f"optimizer merge did not reach strategy: {detail}")
    return strategy.received


def expected_lagged_frame(
    anchor: pd.DataFrame,
    secondary: Optional[pd.DataFrame] = None,
    *,
    lag: int = 1,
    datetimes: Optional[Any] = None,
) -> pd.DataFrame:
    """Reference expected shifted HTF columns for simple aligned anchors."""
    out = anchor.copy()
    if datetimes is not None:
        out["datetime"] = pd.to_datetime(datetimes)
    cols = [c for c in out.columns if c.startswith("htf") or c.startswith("htf2")]
    for col in cols:
        out[col] = out[col].shift(lag)
    if secondary is not None:
        sec = secondary.rename(columns={
            "htf_trend": "htf2_trend",
            "htf_slope": "htf2_slope",
            "htf_strength": "htf2_strength",
        }).copy()
        for col in ("htf2_trend", "htf2_slope", "htf2_strength"):
            if col in sec.columns:
                if datetimes is not None:
                    sec["datetime"] = pd.to_datetime(datetimes)
                out[col] = sec[col].to_numpy()
                out[col] = out[col].shift(lag)
    # Neutral defaults for leading NaNs.
    if "htf_trend" in out.columns:
        out["htf_trend"] = out["htf_trend"].fillna(0).astype(int)
    for col in ("htf_slope", "htf_strength", "htf2_slope", "htf2_strength"):
        if col in out.columns:
            out[col] = out[col].fillna(0.0)
    if "htf2_trend" in out.columns:
        out["htf2_trend"] = out["htf2_trend"].fillna(0).astype(int)
    return out
