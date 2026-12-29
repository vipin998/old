"""Unit tests for the hard warm-up floor in the TF sweep.

With ``tf_skip_on_insufficient_data=False`` (early-entry mode / --no-tf-skip)
every timeframe runs each scan. A TF that cannot even seed its indicators
(e.g. 4h with a 10-day warm-up: ~17 bars < 30 required) must be recorded as
a one-line SKIP, not crash the sweep or spam a traceback per scan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.factory import StrategyFactory


def _frame_1m(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 25000 + np.cumsum(rng.normal(0, 8, n))
    open_ = close + rng.normal(0, 2, n)
    high = np.maximum(open_, close) + rng.uniform(0, 5, n)
    low = np.minimum(open_, close) - rng.uniform(0, 5, n)
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    return pd.DataFrame(
        {"datetime": idx, "open": open_, "high": high, "low": low,
         "close": close, "volume": rng.uniform(1e5, 1e6, n)}
    )


def _frame_4h(n: int = 17) -> pd.DataFrame:
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="4h",
                        tz="Asia/Kolkata")
    return pd.DataFrame(
        {"datetime": idx, "open": [100.0] * n, "high": [101.0] * n,
         "low": [99.0] * n, "close": [100.5] * n, "volume": [1000.0] * n}
    )


def _cfg() -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31",
        live_mode=True,                            # no partial-session trim
        tf_skip_on_insufficient_data=False,        # early-entry / --no-tf-skip
        timeframe=TimeFrame.M5, indicator_dag_mode=False,
    )


def test_insufficient_warmup_tf_is_skipped_not_failed():
    opt = TimeframeOptimizer(None, StrategyFactory())
    rows, _, _ = opt._run_optimizer_tfs(
        [TimeFrame.M1, TimeFrame.H4],
        {"1min": _frame_1m(), "4h": _frame_4h()},
        _cfg(), mode="signals", export_dir=None,
        export_signals=False, export_trades=False,
        htf_by_target={}, htf_secondary={},
        minutes_1m=400, minutes_1h=400, minutes_1d=0,
    )
    by_tf = {r["timeframe"]: r for r in rows}
    assert set(by_tf) == {"1min", "4h"}

    # 4h (17 bars < 30 warm-up minimum) -> one-line skip, no failure.
    assert by_tf["4h"]["error"].startswith("skipped: insufficient data for warmup")
    assert by_tf["4h"]["candles"] == 0
    assert "FAILED" not in by_tf["4h"]["error"]

    # 1min runs normally.
    assert by_tf["1min"]["error"] == ""
    assert by_tf["1min"]["candles"] == 400


def test_warmup_floor_applies_even_when_skip_flag_off():
    """The hard floor is independent of tf_skip_on_insufficient_data: the
    flag relaxes the ranking gate, never the indicator warm-up minimum."""
    cfg = _cfg()
    assert cfg.tf_skip_on_insufficient_data is False
    opt = TimeframeOptimizer(None, StrategyFactory())
    rows, _, _ = opt._run_optimizer_tfs(
        [TimeFrame.H4],
        {"4h": _frame_4h()},
        cfg, mode="signals", export_dir=None,
        export_signals=False, export_trades=False,
        htf_by_target={}, htf_secondary={},
        minutes_1m=0, minutes_1h=400, minutes_1d=0,
    )
    assert len(rows) == 1
    assert rows[0]["error"].startswith("skipped: insufficient data for warmup")
