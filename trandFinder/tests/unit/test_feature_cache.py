"""Unit tests for the scan-scoped shared feature cache (75Seconds §4.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_engine.execution.feature_cache import (
    FeatureCache,
    current_feature_cache,
    feature_cache_scope,
    indicator_cache_key,
)
from trading_engine.models import BacktestConfig


def _frame(n: int = 50, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    idx = pd.date_range("2026-12-01 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    return pd.DataFrame({
        "datetime": idx,
        "open": close + rng.normal(0, 0.1, n),
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": rng.uniform(1e3, 1e4, n),
    })


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-01",
        timeframe="1min", **overrides,
    )


def test_hit_miss_and_copy_semantics():
    cache = FeatureCache(max_entries=8)
    key = ("k",)
    value = {"ema_fast": np.arange(10, dtype="float64")}
    assert cache.get(key) is None
    cache.set(key, value)
    hit = cache.get(key)
    assert hit is not None
    hit["ema_fast"][0] = -999.0
    again = cache.get(key)
    assert again["ema_fast"][0] == 0.0  # cache storage untouched
    assert cache.hits == 2
    assert cache.misses == 1


def test_lru_bound():
    cache = FeatureCache(max_entries=3)
    for i in range(5):
        cache.set((i,), {"x": np.array([i], dtype="float64")})
    assert len(cache._store) == 3
    assert cache.get((0,)) is None  # evicted
    assert cache.get((4,)) is not None


def test_contextvar_scope():
    cache = FeatureCache()
    assert current_feature_cache() is None
    with feature_cache_scope(cache):
        assert current_feature_cache() is cache
    assert current_feature_cache() is None


def test_indicator_key_sensitivity():
    frame = _frame()
    cfg = _cfg()
    base = indicator_cache_key(frame, "1min", 9, 15, 14, cfg)
    assert indicator_cache_key(frame, "1min", 9, 15, 14, cfg) == base
    assert indicator_cache_key(_frame(seed=8), "1min", 9, 15, 14, cfg) != base
    assert indicator_cache_key(frame, "2min", 9, 15, 14, cfg) != base
    assert indicator_cache_key(frame, "1min", 10, 15, 14, cfg) != base
    assert indicator_cache_key(frame, "1min", 9, 15, 20, cfg) != base
    assert indicator_cache_key(
        frame, "1min", 9, 15, 14, cfg, snapshot_token="rev-A"
    ) != indicator_cache_key(frame, "1min", 9, 15, 14, cfg, snapshot_token="rev-B")
    assert indicator_cache_key(
        frame, "1min", 9, 15, 14, _cfg(ema_adjust_true=True)
    ) != base
    assert indicator_cache_key(
        frame, "1min", 9, 15, 14, _cfg(nan_guard_ffill_limit=9)
    ) != base
    assert indicator_cache_key(
        frame, "1min", 9, 15, 14, _cfg(indicator_dag_mode=False)
    ) != indicator_cache_key(
        frame, "1min", 9, 15, 14, _cfg(indicator_dag_mode=True)
    )


def test_indicator_engine_integration_classic():
    from trading_engine.strategies.indicator_engine import IndicatorEngine

    cache = FeatureCache(max_entries=8)
    frame = _frame()
    cfg = _cfg(indicator_dag_mode=False)
    with feature_cache_scope(cache):
        IndicatorEngine.compute(frame, cfg, "1min", 9, 15, 14)
        assert cache.misses == 1
        frame2 = _frame()  # identical input
        IndicatorEngine.compute(frame2, cfg, "1min", 9, 15, 14)
        assert cache.hits == 1
    for col in ("ema_fast", "ema_slow", "ema_fast_slope_deg", "ema_slow_slope_deg", "atr"):
        pd.testing.assert_series_equal(frame[col], frame2[col], check_exact=True)


def test_indicator_engine_integration_dag():
    from trading_engine.strategies.indicator_engine import IndicatorEngine

    cache = FeatureCache(max_entries=8)
    cfg = _cfg(indicator_dag_mode=True)
    f1 = _frame()
    f2 = _frame()
    with feature_cache_scope(cache):
        IndicatorEngine.compute(f1, cfg, "1min", 9, 15, 14)
        assert cache.misses == 1
        IndicatorEngine.compute(f2, cfg, "1min", 9, 15, 14)
        assert cache.hits == 1
    for col in ("close_filled", "ema_fast", "ema_slow", "atr"):
        pd.testing.assert_series_equal(f1[col], f2[col], check_exact=True)


def test_stats_and_report():
    cache = FeatureCache(max_entries=8)
    cache.set(("a",), {"x": np.arange(5, dtype="float64")})
    cache.get(("a",))
    cache.get(("missing",))
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["entries"] == 1
