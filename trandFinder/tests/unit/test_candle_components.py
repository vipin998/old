"""Unit tests for the small candle-aggregation components.

Covers the classes extracted from builder.py / store.py: the volume-delta
strategy, the bucket state machine, the dedup ring, the in-memory
repository (trim policy) and the CSV persistence adapters. The facade
behaviour itself is covered by test_candles.py.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from trading_engine.candles.bucket import BucketAccumulator, VolumeDeltaTracker
from trading_engine.candles.dedup import TickDedupRing
from trading_engine.candles.persistence import BarCsvWriter, TickCsvWriter
from trading_engine.candles.repository import BarMemoryStore
from trading_engine.candles.schema import LIVE_BAR_COLUMNS, LIVE_TICK_COLUMNS

IST = "Asia/Kolkata"


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).tz_localize(IST)


# ---------------------------------------------------------------- volume


def test_volume_delta_accumulates_and_counts_resets() -> None:
    tracker = VolumeDeltaTracker()
    tracker.begin(1000, first_ltq=50)
    assert tracker.value == pytest.approx(50.0)  # seeded by ltq before any baseline
    tracker.apply(1500)
    assert tracker.value == pytest.approx(550.0)  # +500 delta
    tracker.apply(2100)
    assert tracker.value == pytest.approx(1150.0)  # +600 delta
    assert tracker.resets == 0
    tracker.apply(300)  # glitch: cumulative dropped
    assert tracker.resets == 1
    assert tracker.value == pytest.approx(1450.0)  # 1150 + count 300 once


def test_volume_delta_ignores_missing_values() -> None:
    tracker = VolumeDeltaTracker()
    tracker.begin(None, first_ltq=25)
    assert tracker.value == pytest.approx(25.0)  # ltq fallback
    tracker.apply(None)
    tracker.apply("not-a-number")
    tracker.apply(float("nan"))
    assert tracker.value == pytest.approx(25.0)
    assert tracker.resets == 0


def test_volume_delta_day_rollover_rebaselines() -> None:
    tracker = VolumeDeltaTracker()
    tracker.begin(1000)
    tracker.apply(1200)
    assert tracker.value == pytest.approx(200.0)
    tracker.reset_day()
    tracker.begin(50, first_ltq=5)
    assert tracker.value == pytest.approx(5.0)  # new day: ltq seeds the bar


def test_volume_delta_begin_resets_per_bar() -> None:
    tracker = VolumeDeltaTracker()
    tracker.begin(1000)
    tracker.apply(1500)  # bar 1 volume = 500
    tracker.begin(1500)  # bar 2 starts at same cumulative
    assert tracker.value == pytest.approx(0.0)


# ----------------------------------------------------------------- bucket


def test_bucket_lifecycle_and_out_of_order_widening() -> None:
    bucket = BucketAccumulator()
    assert not bucket.forming
    bucket.begin(_ts("2026-01-05 09:15:00"), _ts("2026-01-05 09:15:10"), 100.0, 1000)
    assert bucket.forming
    bucket.update(_ts("2026-01-05 09:15:30"), 101.0, 1500)
    # out-of-order tick inside the same bucket: may widen high/low/open
    bucket.update(_ts("2026-01-05 09:15:05"), 99.0, None)
    bucket.update(_ts("2026-01-05 09:15:50"), 99.5, 2000)

    bar = bucket.finalize()
    assert not bucket.forming
    assert str(bar["datetime"]).startswith("2026-01-05 09:15")
    assert bar["open"] == pytest.approx(99.0)    # widened by the ooo tick
    assert bar["high"] == pytest.approx(101.0)
    assert bar["low"] == pytest.approx(99.0)
    assert bar["close"] == pytest.approx(99.5)   # last chronological tick
    assert bar["volume"] == pytest.approx(1000.0)
    assert bucket.last_finalized_start == _ts("2026-01-05 09:15:00")


def test_bucket_injected_volume_strategy_shared_resets() -> None:
    tracker = VolumeDeltaTracker()
    bucket = BucketAccumulator(volume=tracker)
    bucket.begin(_ts("2026-01-05 09:15:00"), _ts("2026-01-05 09:15:10"), 100.0, 1000)
    bucket.update(_ts("2026-01-05 09:15:30"), 100.0, 400)
    assert tracker.resets == 1
    bar = bucket.finalize()
    assert bar["volume"] == pytest.approx(400.0)


# ------------------------------------------------------------------ dedup


def test_dedup_ring_remembers_and_evicts() -> None:
    ring = TickDedupRing(maxlen=2)
    assert ring.add("a") is True
    assert ring.add("a") is False          # duplicate
    assert ring.add("b") is True
    assert ring.add("c") is True           # evicts "a"
    assert ring.add("a") is True           # "a" forgotten by now
    assert len(ring) == 2


# ------------------------------------------------------------- repository


def _bar(ts: str, open_price: float = 10.0) -> dict:
    return {
        "datetime": _ts(ts), "open": open_price, "high": 11.0, "low": 9.0,
        "close": 10.5, "volume": 100.0, "volume_quality": 1.0,
    }


def test_repository_trim_drops_warmup_first() -> None:
    messages = []
    repo = BarMemoryStore(max_bars=3, logger=messages.append)
    warm = pd.DataFrame(
        [_bar("2026-01-05 09:15:00"), _bar("2026-01-05 09:16:00")],
        columns=LIVE_BAR_COLUMNS,
    )
    repo.set_warmup(warm)
    repo.append(_bar("2026-01-05 09:17:00"))
    repo.append(_bar("2026-01-05 09:18:00"))  # total 4 > cap 3
    assert repo.warmup_count() == 1
    assert repo.live_count() == 2
    assert any("dropped 1 oldest warm-up bar" in m for m in messages)


def test_repository_never_drops_live_bars_and_warns_once() -> None:
    messages = []
    repo = BarMemoryStore(max_bars=2, logger=messages.append)
    repo.set_warmup(pd.DataFrame(columns=LIVE_BAR_COLUMNS))
    for minute in (15, 16, 17):
        repo.append(_bar(f"2026-01-05 09:{minute:02d}:00"))
    assert repo.warmup_count() == 0
    assert repo.live_count() == 3          # live bars kept despite the cap
    repo.append(_bar("2026-01-05 09:18:00"))
    repo.append(_bar("2026-01-05 09:19:00"))
    warnings = [m for m in messages if "exceeded by live bars" in m]
    assert len(warnings) == 1


def test_repository_merged_df_is_stable_sorted() -> None:
    repo = BarMemoryStore()
    ts = _ts("2026-01-05 09:15:00")
    repo.set_warmup(pd.DataFrame(
        [{**_bar("2026-01-05 09:15:00", 10.0)}], columns=LIVE_BAR_COLUMNS))
    repo.append(_bar("2026-01-05 09:15:00", 10.1))  # same-minute live bar
    merged = repo.merged_df()
    assert len(merged) == 2
    assert merged.iloc[0]["open"] == pytest.approx(10.0)  # warmup stays first
    assert merged.iloc[1]["open"] == pytest.approx(10.1)


# ------------------------------------------------------------- persistence


def test_bar_csv_writer_header_written_once(tmp_path) -> None:
    path = tmp_path / "bars_1m.csv"
    writer = BarCsvWriter(str(path))
    writer.append(_bar("2026-01-05 09:15:00"))
    # A second writer against the same file must not repeat the header.
    writer2 = BarCsvWriter(str(path))
    writer2.append(_bar("2026-01-05 09:16:00"))
    persisted = pd.read_csv(path)
    assert list(persisted.columns) == LIVE_BAR_COLUMNS
    assert len(persisted) == 2


def test_tick_csv_writer_header_flush_and_close(tmp_path) -> None:
    path = tmp_path / "ticks_20260105.csv"
    writer = TickCsvWriter(str(path))
    tick = SimpleNamespace(
        recv_ts_ist="2026-01-05 09:15:00", exchange_ts="2026-01-05 09:15:00",
        ltp=100.0, volume_cum=1000.0, packet_type="Quote Data",
    )
    for _ in range(101):
        writer.write(tick)
    writer.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(LIVE_TICK_COLUMNS)
    assert len(lines) == 102  # header + 101 ticks


# ------------------------------------------------------ pattern OHLC/ATR guards


def _pattern_frame(rows):
    from trading_engine.models.backtest_config import BacktestConfig

    df = pd.DataFrame(
        rows, columns=["open", "high", "low", "close", "atr", "ema_fast"]
    )
    df.insert(
        0,
        "datetime",
        pd.date_range(
            "2026-01-05 09:15", periods=len(df), freq="1min", tz=IST
        ),
    )
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-05"
    )
    return df, cfg


def test_pattern_detector_invalid_ohlc_blocks_patterns_and_flags_reason() -> None:
    from trading_engine.strategies.pattern_detector import PatternDetector

    # Valid bullish pin row followed by geometry matches with broken OHLC.
    rows = [
        (100.0, 101.2, 95.0, 101.0, 1.0, 100.0),   # valid pin
        (100.0, 100.5, 95.0, 101.0, 1.0, 100.0),   # high < max(open, close)
        # low > min(open, close) while still a geometric big body
        (100.0, 104.5, 100.5, 104.0, 1.0, 104.0),
        (100.0, 101.2, 95.0, float("nan"), 1.0, 100.0),  # non-finite close
    ]
    df, cfg = _pattern_frame(rows)
    out = PatternDetector.detect(df, cfg)

    assert bool(out.loc[0, "ohlc_valid"]) is True
    assert out.loc[0, "bullish_pattern"] == "Bullish Pin Bar"
    assert out.loc[0, "bullish_pattern_rejection_reason"] == ""

    invalid = out.loc[1:, :]
    assert not invalid["ohlc_valid"].astype(bool).any()
    assert (invalid["bullish_pattern"] == "").all()
    assert (invalid["bearish_pattern"] == "").all()
    assert (invalid["bullish_pattern_raw"] == "").all()
    assert (invalid["bearish_pattern_raw"] == "").all()
    assert not invalid["bull_pin_detected"].any()
    # Rows 1 and 2 still match pattern geometry, so INVALID_OHLC is reported.
    assert out.loc[1, "bullish_pattern_rejection_reason"] == "INVALID_OHLC"
    assert out.loc[2, "bullish_pattern_rejection_reason"] == "INVALID_OHLC"


def test_pattern_detector_nan_and_zero_atr_block_decisions() -> None:
    import numpy as np

    from trading_engine.strategies.pattern_detector import PatternDetector

    rows = [
        (100.0, 101.2, 95.0, 101.0, float("nan"), 100.0),  # NaN ATR
        (100.0, 101.2, 95.0, 101.0, 0.0, 100.0),           # zero ATR
        (100.0, 101.2, 95.0, 101.0, np.inf, 100.0),        # inf ATR
        (100.0, 101.2, 95.0, 101.0, -1.0, 100.0),          # negative ATR
        (100.0, 101.2, 95.0, 101.0, 1.0, 100.0),           # healthy control
    ]
    df, cfg = _pattern_frame(rows)
    out = PatternDetector.detect(df, cfg)

    assert out["ohlc_valid"].astype(bool).all()
    # Raw evidence survives but no ATR-invalid bar may keep a legacy label.
    assert (out.loc[:3, "bullish_pattern_raw"] == "Bullish Pin Bar").all()
    assert (out.loc[:3, "bullish_pattern"] == "").all()
    assert (out.loc[:3, "bull_atr_cleared"].astype(bool)).all()
    assert out.loc[0, "bullish_pattern_rejection_reason"] == "ATR_NOT_READY"
    assert out.loc[1, "bullish_pattern_rejection_reason"] == "ATR_ZERO"
    assert out.loc[2, "bullish_pattern_rejection_reason"] == "ATR_NOT_READY"
    assert out.loc[3, "bullish_pattern_rejection_reason"] == "ATR_NOT_READY"
    assert out.loc[4, "bullish_pattern"] == "Bullish Pin Bar"
    assert out.loc[4, "bullish_pattern_rejection_reason"] == ""
