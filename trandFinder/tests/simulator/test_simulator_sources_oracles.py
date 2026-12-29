"""Simulator tests: historical/hybrid sources, ORB/pattern oracles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_engine.indicators.regime import _add_session_features
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.simulator.calendar import IST, session_labels
from trading_engine.simulator.features import ensure_pattern_columns
from trading_engine.simulator.oracles import orb_oracle, pattern_oracle
from trading_engine.simulator.sources import (
    HistoricalSource,
    HybridSource,
    ReplayHistoricalSource,
    load_source_frame,
    normalize_historical_frame,
    resolve_fixture_path,
)
from trading_engine.simulator.spec import (
    DataSourceSpec,
    SessionSpec,
)
from trading_engine.strategies.pattern_detector import PatternDetector


def _cfg(**overrides) -> BacktestConfig:
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-06",
        timeframe=TimeFrame.M1,
    )
    for k, v in overrides.items():
        object.__setattr__(cfg, k, v)
    return cfg


def test_normalize_historical_frame_mapping_shift_and_validation() -> None:
    raw = pd.DataFrame(
        {
            "Date": ["2026-01-05 09:15:00", "2026-01-05 09:15:00", "2026-01-05 09:16:00"],
            "O": [100.0, 100.0, 99.0],
            "H": [101.0, 101.0, 98.0],  # last row high < low/close -> invalid
            "L": [99.0, 99.0, 100.0],
            "C": [100.5, 100.5, 101.0],
            "V": [10.0, 20.0, 30.0],
        }
    )
    original = raw.copy()
    out = normalize_historical_frame(
        raw,
        columns={"datetime": "Date", "open": "O", "high": "H", "low": "L",
                 "close": "C", "volume": "V"},
        label_mode="right_relabel",
        timeframe_minutes=1,
        validate_ohlc=True,
        dedupe=True,
    )
    pd.testing.assert_frame_equal(raw, original)
    assert len(out) == 2  # duplicate timestamp deduped (keep last)
    assert str(out["datetime"].iloc[0]) == "2026-01-05 09:16:00+05:30"
    assert str(out["datetime"].iloc[1]) == "2026-01-05 09:17:00+05:30"
    assert out.attrs["source_validation"]["invalid_ohlc"] == 1
    assert out.attrs["source_validation"]["rows"] == 2

    with pytest.raises(ValueError):
        normalize_historical_frame(raw.drop(columns=["C"]), columns=None)
    with pytest.raises(ValueError):
        normalize_historical_frame(raw, label_mode="nonsense")


def test_historical_source_slice_fixture_resample_and_immutability(tmp_path) -> None:
    # Fixture load + slicing.
    src = DataSourceSpec(
        mode="historical",
        fixture="warmup_1m.csv",
        start="2026-12-15",
        end="2026-12-15",
        max_rows=40,
    )
    df = HistoricalSource(src, timeframe="1min").load()
    assert len(df) == 40
    assert df["datetime"].dt.tz is not None
    assert (df["datetime"].dt.date.astype(str) == "2026-12-15").all()
    assert df["datetime"].is_monotonic_increasing

    # Direct DataFrame source + sessions filter + resample.
    times = pd.date_range("2026-01-05 09:16", periods=12, freq="1min", tz=IST)
    raw = pd.DataFrame(
        {
            "datetime": times,
            "open": np.arange(12, dtype=float) + 100.0,
            "high": np.arange(12, dtype=float) + 101.0,
            "low": np.arange(12, dtype=float) + 99.0,
            "close": np.arange(12, dtype=float) + 100.5,
            "volume": 1.0,
        }
    )
    raw_copy = raw.copy()
    src2 = DataSourceSpec(
        mode="historical", frame=raw, resample="3min",
        sessions=["2026-01-05"],
    )
    res = HistoricalSource(src2, timeframe="1min").load()
    pd.testing.assert_frame_equal(raw, raw_copy)  # source frame immutable
    assert len(res) == 4
    assert res["volume"].iloc[0] == pytest.approx(3.0)

    # Replay adapter works and missing fixture fails loudly.
    replay = ReplayHistoricalSource(DataSourceSpec(mode="replay", frame=raw)).load()
    assert len(replay) == 12
    with pytest.raises(FileNotFoundError):
        resolve_fixture_path("definitely_missing_file.csv")
    with pytest.raises(ValueError):
        HistoricalSource(DataSourceSpec(mode="historical")).load()


def test_hybrid_source_appends_synthetic_tail_after_real_history() -> None:
    times = pd.date_range("2026-01-05 09:16", periods=10, freq="1min", tz=IST)
    base = pd.DataFrame(
        {
            "datetime": times,
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [100.0] * 10,
        }
    )
    src = DataSourceSpec(
        mode="hybrid",
        frame=base,
        synthetic_tail={
            "sessions": 1,
            "bars": 5,
            "segments": [{"type": "linear", "slope": 1.0, "volatility": 0.0}],
        },
    )
    out = HybridSource(src, timeframe="1min").load()
    assert len(out) == 15
    assert out["datetime"].is_monotonic_increasing
    assert str(out["datetime"].iloc[10].date()) == "2026-01-06"
    assert out["close"].iloc[10] == pytest.approx(100.5 + 1.0)
    # Only the base frame is included unchanged in the first 10 rows.
    pd.testing.assert_frame_equal(
        out.iloc[:10][list(base.columns)].reset_index(drop=True), base
    )
    # load_source_frame dispatches hybrid.
    out2 = load_source_frame(src, timeframe="1min")
    assert len(out2) == 15


@pytest.mark.parametrize("tf", ["1min", "3min", "5min"])
def test_orb_oracle_matches_production(tf: str) -> None:
    if tf == "1min":
        sess = SessionSpec(date="2026-01-05", open_label="09:15", bars=26)
    elif tf == "3min":
        sess = SessionSpec(
            date="2026-01-05",
            labels=["09:18", "09:21", "09:24", "09:27", "09:30", "09:33"],
        )
    else:
        sess = SessionSpec(
            date="2026-01-05",
            labels=["09:20", "09:25", "09:30", "09:35"],
        )
    labels = session_labels(sess, tf)
    n = len(labels)
    df = pd.DataFrame(
        {
            "datetime": labels,
            "open": [100.0] * n,
            "high": [101.0 + 0.5 * i for i in range(n)],
            "low": [99.0 - 0.1 * i for i in range(n)],
            "close": [100.0 + 0.2 * i for i in range(n)],
            "volume": [100.0] * n,
        }
    )
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-05",
        timeframe=TimeFrame(tf), orb_asof_enabled=True,
        orb_start_time="09:15", orb_end_time="09:30",
    )
    out = _add_session_features(df.copy(), cfg)
    oracle = orb_oracle(df, timeframe=tf)
    for col in ("orb_high_raw", "orb_low_raw", "orb_window_complete",
                "orb_available", "orb_high", "orb_low", "orb_position"):
        a = out[col].reset_index(drop=True)
        e = oracle[col].reset_index(drop=True)
        for i in range(n):
            if pd.isna(e.iloc[i]):
                assert pd.isna(a.iloc[i]), (tf, col, i, a.iloc[i])
            elif isinstance(e.iloc[i], (bool, np.bool_)):
                assert bool(a.iloc[i]) == bool(e.iloc[i]), (tf, col, i)
            else:
                assert float(a.iloc[i]) == pytest.approx(float(e.iloc[i])), (tf, col, i)
    assert not out.loc[out["datetime"].dt.strftime("%H:%M") < "09:30", "orb_available"].any()
    assert out.loc[out["datetime"].dt.strftime("%H:%M") == "09:30", "orb_available"].all()


def test_orb_oracle_missing_bucket_and_legacy_branch() -> None:
    labels = session_labels(
        SessionSpec(date="2026-01-05", labels=["09:21", "09:24", "09:27", "09:30", "09:33"]),
        "3min",
    )
    df = pd.DataFrame(
        {
            "datetime": labels,
            "open": [100.0] * 5,
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 98.0, 97.0, 96.0, 95.0],
            "close": [100.5] * 5,
            "volume": [100.0] * 5,
        }
    )
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-05",
        timeframe=TimeFrame.M3, orb_asof_enabled=True,
    )
    out = _add_session_features(df.copy(), cfg)
    oracle = orb_oracle(df, timeframe="3min")
    assert not out["orb_window_complete"].any()
    assert not oracle["orb_window_complete"].any()
    assert out["orb_high"].isna().all()
    assert out["orb_available"].isna().sum() == 0 and not out["orb_available"].any()

    legacy_cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-05",
        timeframe=TimeFrame.M3, orb_asof_enabled=False,
    )
    legacy = _add_session_features(df.copy(), legacy_cfg)
    assert "orb_available" not in legacy.columns
    assert legacy["orb_high"].notna().all()


def test_pattern_oracle_matches_production_generated_and_injected() -> None:
    # Build a random-ish multi-day frame with indicators via production engine.
    labels = session_labels(
        SessionSpec(start_date="2026-01-05", end_date="2026-01-06", open_label="09:16", bars=60),
        "1min",
    )
    rng = np.random.default_rng(123)
    n = len(labels)
    closes = 100.0 + np.cumsum(rng.normal(0.0, 0.25, size=n))
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) + rng.uniform(0.0, 0.6, size=n)
    lows = np.minimum(opens, closes) - rng.uniform(0.0, 0.6, size=n)
    df = pd.DataFrame(
        {
            "datetime": labels,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 100.0),
        }
    )
    # Inject special faults at a few known rows.
    df.loc[5, "high"] = max(df.loc[5, "open"], df.loc[5, "close"]) - 0.5
    df.loc[10, "atr"] = np.nan
    cfg = _cfg(min_atr_filter=0.0, pattern_position_atr_mult=1.5)
    prepared = ensure_pattern_columns(df.copy(), cfg, "1min")
    # force injected ATR after indicator computation (ensure preserves existing)
    prepared.loc[10, "atr"] = np.nan
    prepared.loc[20, "atr"] = 0.0
    out = PatternDetector.detect(prepared.copy(), cfg)
    oracle = pattern_oracle(
        prepared,
        min_atr_filter=0.0,
        big_body_multiplier=1.5,
        pattern_position_atr_mult=1.5,
    )
    cols = [
        "bullish_pattern", "bearish_pattern", "bullish_pattern_raw",
        "bearish_pattern_raw", "bull_pin_detected", "bull_engulfing_detected",
        "bull_big_body_detected", "bear_pin_detected",
        "bear_engulfing_detected", "bear_big_body_detected",
        "bullish_pattern_rejection_reason", "bearish_pattern_rejection_reason",
        "bull_position_cleared", "bear_position_cleared",
        "bull_atr_cleared", "bear_atr_cleared", "ohlc_valid",
        "bullish_pattern_valid", "bearish_pattern_valid",
    ]
    for col in cols:
        for i in range(n):
            a, e = out[col].iloc[i], oracle[col].iloc[i]
            if pd.isna(e):
                assert pd.isna(a), (col, i)
            elif isinstance(e, (bool, np.bool_)) or isinstance(e, (bool, np.bool_)):
                assert bool(a) == bool(e), (col, i, a, e)
            else:
                assert a == e, (col, i, a, e)
    # The injected invalid-OHLC row produces INVALID_OHLC reason where geometry matched.
    assert out.loc[5, "ohlc_valid"] is False or bool(out.loc[5, "ohlc_valid"]) is False
