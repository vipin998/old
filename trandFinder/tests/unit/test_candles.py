"""Unit tests for tick-to-bar candle aggregation and the bar store."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from trading_engine.candles.builder import LiveBarBuilder
from trading_engine.candles.store import LIVE_BAR_COLUMNS, LiveBarStore
from trading_engine.models import BacktestConfig


def _config(**overrides) -> BacktestConfig:
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _tick(ts: str, ltp: float, volume_cum=None, ltq=None):
    return SimpleNamespace(
        recv_ts_ist=pd.Timestamp(ts).tz_localize("Asia/Kolkata"),
        exchange_ts=pd.Timestamp(ts).tz_localize("Asia/Kolkata"),
        ltp=ltp,
        volume_cum=volume_cum,
        ltq=ltq,
        open_day=None,
        high_day=None,
        low_day=None,
        close_prev=None,
        packet_type="Quote Data",
    )


@pytest.fixture
def store(tmp_path):
    return LiveBarStore(str(tmp_path), config=_config(), logger=None)


def test_builds_ohlcv_from_ticks(store) -> None:
    builder = LiveBarBuilder(_config(), store)
    builder.on_tick(_tick("2026-01-05 09:15:10", 100.0, 1000))
    builder.on_tick(_tick("2026-01-05 09:15:30", 101.0, 1500))
    builder.on_tick(_tick("2026-01-05 09:15:50", 99.5, 2000))
    builder.on_tick(_tick("2026-01-05 09:16:05", 100.5, 2500))  # finalizes 09:15
    builder.flush_expired()

    bars = store.live_bars_df()
    assert len(bars) == 2
    first = bars.iloc[0]
    assert str(first["datetime"]).startswith("2026-01-05 09:15")
    assert first["open"] == pytest.approx(100.0)
    assert first["high"] == pytest.approx(101.0)
    assert first["low"] == pytest.approx(99.5)
    assert first["close"] == pytest.approx(99.5)
    assert first["volume"] == pytest.approx(1000.0)  # 2000 - 1000 cumulative delta


def test_duplicate_ticks_ignored(store) -> None:
    builder = LiveBarBuilder(_config(), store)
    tick = _tick("2026-01-05 09:15:10", 100.0, 1000)
    builder.on_tick(tick)
    builder.on_tick(tick)  # same (ts, ltp, volume) key
    builder.flush_expired(now=pd.Timestamp("2026-01-05 09:16:00").tz_localize("Asia/Kolkata"))
    assert builder.duplicate_ticks == 1
    assert store.live_bar_count() == 1


def test_out_of_order_ticks_ignored(store) -> None:
    builder = LiveBarBuilder(_config(), store)
    builder.on_tick(_tick("2026-01-05 09:16:10", 100.0, 1000))
    builder.on_tick(_tick("2026-01-05 09:15:20", 99.0, 900))  # older bucket
    assert builder.out_of_order_ticks == 1
    builder.flush_expired(now=pd.Timestamp("2026-01-05 09:17:00").tz_localize("Asia/Kolkata"))
    bars = store.live_bars_df()
    assert len(bars) == 1


def test_volume_reset_counts_once(store) -> None:
    builder = LiveBarBuilder(_config(), store)
    builder.on_tick(_tick("2026-01-05 09:15:10", 100.0, 1000))
    builder.on_tick(_tick("2026-01-05 09:15:30", 100.5, 500))  # reset: cum dropped
    builder.flush_expired(now=pd.Timestamp("2026-01-05 09:16:00").tz_localize("Asia/Kolkata"))
    assert builder.volume_resets == 1
    bar = store.live_bars_df().iloc[0]
    assert bar["volume"] == pytest.approx(500.0)


def test_reconcile_replaces_bar(store) -> None:
    def reconcile(bar, config):
        return {**bar, "close": 123.45}

    builder = LiveBarBuilder(_config(), store, reconcile_fn=reconcile)
    builder.on_tick(_tick("2026-01-05 09:15:10", 100.0, 1000))
    builder.flush_expired(now=pd.Timestamp("2026-01-05 09:16:00").tz_localize("Asia/Kolkata"))
    assert store.live_bars_df().iloc[0]["close"] == pytest.approx(123.45)


def test_store_persists_bars(tmp_path) -> None:
    store = LiveBarStore(str(tmp_path), config=_config(), logger=None)
    store.append_bar({
        "datetime": pd.Timestamp("2026-01-05 09:15:00").tz_localize("Asia/Kolkata"),
        "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
        "volume": 100.0, "volume_quality": 1.0,
    })
    store.close()
    assert (tmp_path / "bars_1m.csv").exists()
    persisted = pd.read_csv(tmp_path / "bars_1m.csv")
    assert list(persisted.columns) == LIVE_BAR_COLUMNS
    assert len(persisted) == 1


def test_store_warmup_and_bars_merge_keep_warmup(tmp_path) -> None:
    store = LiveBarStore(str(tmp_path), config=_config(), logger=None)
    ts = pd.Timestamp("2026-01-05 09:15:00").tz_localize("Asia/Kolkata")
    store.set_warmup_bars(pd.DataFrame([{
        "datetime": ts, "open": 10.0, "high": 11.0, "low": 9.0,
        "close": 10.5, "volume": 100.0, "volume_quality": 1.0,
    }]), persist=False)
    store.append_bar({
        "datetime": ts, "open": 10.1, "high": 11.2, "low": 8.9,
        "close": 10.6, "volume": 50.0, "volume_quality": 1.0,
    })
    merged = store.bars_1m_df(include_warmup=True)
    # The store returns both rows (warmup first, stable order); the repository
    # performs the keep="first" dedup so the REST warm-up bar wins.
    assert len(merged) == 2
    assert merged.iloc[0]["open"] == pytest.approx(10.0)
    assert merged.iloc[1]["open"] == pytest.approx(10.1)


def test_malformed_stored_bar_is_rejected_by_pattern_detector(tmp_path) -> None:
    from trading_engine.strategies.pattern_detector import PatternDetector

    store = LiveBarStore(str(tmp_path), config=_config(), logger=None)
    ts0 = pd.Timestamp("2026-01-05 09:15:00").tz_localize("Asia/Kolkata")
    ts1 = pd.Timestamp("2026-01-05 09:16:00").tz_localize("Asia/Kolkata")
    # First bar is a valid bullish pin; second bar has high < max(open, close).
    store.append_bar({
        "datetime": ts0, "open": 100.0, "high": 101.2, "low": 95.0,
        "close": 101.0, "volume": 100.0, "volume_quality": 1.0,
    })
    store.append_bar({
        "datetime": ts1, "open": 100.0, "high": 100.5, "low": 95.0,
        "close": 101.0, "volume": 100.0, "volume_quality": 1.0,
    })
    bars = store.live_bars_df()
    bars["atr"] = [1.0, 1.0]
    bars["ema_fast"] = [100.0, 100.0]
    out = PatternDetector.detect(bars, _config())

    assert bool(out.loc[0, "ohlc_valid"]) is True
    assert out.loc[0, "bullish_pattern"] == "Bullish Pin Bar"
    assert bool(out.loc[0, "bull_pin_detected"]) is True

    assert bool(out.loc[1, "ohlc_valid"]) is False
    assert out.loc[1, "bullish_pattern"] == ""
    assert out.loc[1, "bullish_pattern_raw"] == ""
    assert bool(out.loc[1, "bull_pin_detected"]) is False
    assert out.loc[1, "bullish_pattern_rejection_reason"] == "INVALID_OHLC"
