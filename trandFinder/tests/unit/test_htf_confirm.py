"""Unit tests for HTF-confirm flow mode (HTF_CONFIRM / HTF_CONFIRM2 env).

Higher timeframes confirm fast-TF entries (require_htf_alignment /
require_htf2_alignment) instead of competing as standalone candidates.
Off by default.
"""

from __future__ import annotations

import pandas as pd

from trading_engine.execution.optimizer_tf import OptimizerTfMixin
from trading_engine.market_data.live_repository import (
    apply_live_feed_env_overrides,
)
from trading_engine.models import BacktestConfig, TimeFrame


def _cfg() -> BacktestConfig:
    return BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                          end_date="2026-01-31")


def test_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("HTF_CONFIRM", raising=False)
    monkeypatch.delenv("HTF_CONFIRM2", raising=False)
    out = apply_live_feed_env_overrides(_cfg())
    assert out.require_htf_alignment is False
    assert out.require_htf2_alignment is False


def test_primary_only(monkeypatch) -> None:
    monkeypatch.setenv("HTF_CONFIRM", "1")
    monkeypatch.delenv("HTF_CONFIRM2", raising=False)
    out = apply_live_feed_env_overrides(_cfg())
    assert out.require_htf_alignment is True
    assert out.require_htf2_alignment is False


def test_both_anchors(monkeypatch) -> None:
    monkeypatch.setenv("HTF_CONFIRM", "1")
    monkeypatch.setenv("HTF_CONFIRM2", "1")
    out = apply_live_feed_env_overrides(_cfg())
    assert out.require_htf_alignment is True
    assert out.require_htf2_alignment is True


def test_secondary_alone_ok(monkeypatch) -> None:
    monkeypatch.delenv("HTF_CONFIRM", raising=False)
    monkeypatch.setenv("HTF_CONFIRM2", "1")
    out = apply_live_feed_env_overrides(_cfg())
    assert out.require_htf_alignment is False
    assert out.require_htf2_alignment is True


class _RecordingStrategy:
    """Minimal strategy stub capturing the exact frame passed to gates."""

    def __init__(self) -> None:
        self.received: pd.DataFrame | None = None

    @staticmethod
    def min_bars_required(cfg) -> int:
        return 0

    def generate_signals(self, data: pd.DataFrame, cfg) -> pd.DataFrame:
        self.received = data.copy()
        out = data.copy()
        out["signal"] = 0
        return out


class _StrategyFactory:
    def __init__(self, strategy) -> None:
        self._strategy = strategy

    def create(self, strategy_type):
        return self._strategy


def test_all_htf_columns_are_lagged_before_strategy_reads_them() -> None:
    """Regression lock for plan task 1.6: htf*/htf2* shift before gates.

    The strategy sees the merged and lagged frame (what every gate reads).
    With the default htf_backtest_live_parity=True / htf_lag_bars=1, the
    first bar must carry default zeros (no same-bar HTF close leak) and bar
    i+1 must carry exactly anchor row i's values for every htf*/htf2* column.
    """
    strategy = _RecordingStrategy()
    optimizer = OptimizerTfMixin()
    optimizer.strategy_factory = _StrategyFactory(strategy)

    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-05",
        timeframe=TimeFrame.M1,
        tf_skip_on_insufficient_data=False,
    )
    assert cfg.htf_backtest_live_parity is True
    assert cfg.htf_lag_bars == 1

    idx = pd.date_range("2026-01-05 09:30", periods=4, freq="1min", tz="Asia/Kolkata")
    data = pd.DataFrame(
        {
            "datetime": idx,
            "open": [100.0] * 4,
            "high": [101.0] * 4,
            "low": [99.0] * 4,
            "close": [100.5] * 4,
            "volume": [100.0] * 4,
        }
    )
    anchor = pd.DataFrame(
        {
            "datetime": idx,
            "htf_trend": [1, 0, 1, -1],
            "htf_slope": [0.5, -0.25, 0.75, 1.25],
            "htf_strength": [0.8, 0.4, 0.6, 0.9],
        }
    )
    secondary = pd.DataFrame(
        {
            "datetime": idx,
            "htf_trend": [-1, 1, -1, 1],
            "htf_slope": [-0.25, 0.5, -0.5, 0.25],
            "htf_strength": [0.3, 0.7, 0.2, 0.8],
        }
    )

    optimizer._run_optimizer_tfs(
        [TimeFrame.M1],
        {"1min": data},
        cfg,
        "signals",
        None,
        False,
        False,
        {"1min": anchor},
        {"1min": secondary},
        1000,
        1000,
        1000,
    )

    received = strategy.received
    assert received is not None
    htf_cols = [c for c in received.columns if c.startswith("htf") or c.startswith("htf2")]
    expected_cols = {
        "htf_trend", "htf_slope", "htf_strength",
        "htf2_trend", "htf2_slope", "htf2_strength",
    }
    assert expected_cols <= set(htf_cols)

    # First bar: lagged values are absent -> filled with neutral defaults.
    first = received.iloc[0]
    assert int(first["htf_trend"]) == 0
    assert float(first["htf_slope"]) == 0.0
    assert float(first["htf_strength"]) == 0.0
    assert int(first["htf2_trend"]) == 0
    assert float(first["htf2_slope"]) == 0.0
    assert float(first["htf2_strength"]) == 0.0

    # Bar i+1 carries anchor/secondary row i's values for all six columns.
    expected = anchor.shift(1).join(
        secondary.shift(1).rename(columns={
            "htf_trend": "htf2_trend",
            "htf_slope": "htf2_slope",
            "htf_strength": "htf2_strength",
        }).drop(columns=["datetime"])
    )
    for col in expected_cols:
        if col == "htf_trend" or col == "htf2_trend":
            expected[col] = expected[col].fillna(0).astype(int)
        else:
            expected[col] = expected[col].fillna(0.0)
    for i in range(1, 4):
        for col in expected_cols:
            assert received.iloc[i][col] == expected.iloc[i][col], (i, col)

