"""Core simulator tests: spec loading, calendar, generator, injections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_engine.simulator.calendar import (
    IST,
    resolve_row_index,
    session_labels,
)
from trading_engine.simulator.features import FeaturePack, rows_to_frame
from trading_engine.simulator.generator import (
    CandleGenerator,
    apply_injections,
    build_scenario_frame,
)
from trading_engine.simulator.spec import (
    DataSourceSpec,
    InjectionSpec,
    ScenarioSpec,
    SegmentSpec,
    SessionSpec,
)


def test_spec_yaml_roundtrip_and_validation() -> None:
    text = """
scenarios:
  - id: spec_roundtrip
    description: "demo"
    mode: feature
    seed: 9
    timeframe: 1min
    sessions:
      - {date: "2026-01-05", labels: ["09:15", "09:16"]}
    source: {mode: synthetic}
    segments:
      - {type: linear, bars: 2, slope: 1.0}
    rows:
      - {datetime: "2026-01-05 10:00:00+05:30", close: 100.0}
    injections:
      - {type: invalid_ohlc, at: 0, kind: high_below_close}
    config: {orb_asof_enabled: true}
    execution: {target: orb}
    expect:
      - {predicate: column_present, column: signal}
    covers: [spec.roundtrip]
"""
    specs = ScenarioSpec.from_yaml(text)
    assert len(specs) == 1
    spec = specs[0]
    assert spec.id == "spec_roundtrip"
    assert spec.seed == 9
    assert spec.timeframe == "1min"
    assert spec.sessions[0].labels == ["09:15", "09:16"]
    assert spec.source.mode == "synthetic"
    assert spec.segments[0].kind == "linear"
    assert spec.segments[0].bars == 2
    assert spec.segments[0].params == {"slope": 1.0}
    assert spec.injections[0].kind == "invalid_ohlc"
    assert spec.expect[0].predicate == "column_present"
    assert spec.expect[0].params == {"column": "signal"}
    assert spec.covers == ["spec.roundtrip"]

    roundtrip = ScenarioSpec.from_dict(spec.to_dict())
    assert roundtrip.id == spec.id
    assert roundtrip.expect[0].predicate == "column_present"
    assert roundtrip.injections[0].kind == "invalid_ohlc"

    with pytest.raises(ValueError):
        ScenarioSpec.from_dict({"id": "bad", "unknown_field": 1})
    with pytest.raises(ValueError):
        ScenarioSpec.from_dict({"description": "missing id"})


def test_calendar_right_labelled_sessions_and_lookup() -> None:
    labels = session_labels(
        SessionSpec(date="2026-01-05", open_label="09:15", bars=26), "1min"
    )
    assert len(labels) == 26
    assert str(labels[0]) == "2026-01-05 09:15:00+05:30"
    assert str(labels[-1]) == "2026-01-05 09:40:00+05:30"
    assert labels[0].tzinfo is not None
    assert all((b - a) == pd.Timedelta(minutes=1) for a, b in zip(labels, labels[1:]))

    full = session_labels(SessionSpec(date="2026-01-05"), "1min")
    assert len(full) == 375  # 09:16 .. 15:30 inclusive (right-labelled)
    assert str(full[0]) == "2026-01-05 09:16:00+05:30"
    assert str(full[-1]) == "2026-01-05 15:30:00+05:30"

    gapped = session_labels(
        SessionSpec(
            date="2026-01-05", open_label="09:15", bars=10,
            gap_labels=["09:20"],
        ),
        "1min",
    )
    assert len(gapped) == 9
    assert "09:20" not in {ts.strftime("%H:%M") for ts in gapped}

    df = pd.DataFrame({"datetime": labels[:5], "close": range(5)})
    assert resolve_row_index(df, at_label="09:17") == 2
    assert resolve_row_index(df, at_label="2026-01-05 09:16:00+05:30") == 1
    assert resolve_row_index(df, at=3) == 3
    with pytest.raises(KeyError):
        resolve_row_index(df, at_label="11:00")


def test_generator_deterministic_and_valid_ohlc() -> None:
    spec = ScenarioSpec(
        id="gen",
        seed=42,
        timeframe="1min",
        sessions=[SessionSpec(date="2026-01-05", open_label="09:16", bars=60)],
        segments=[
            SegmentSpec(kind="linear", params={"slope": 0.2, "volatility": 0.5})
        ],
    )
    df1 = build_scenario_frame(spec)
    df2 = build_scenario_frame(spec)
    pd.testing.assert_frame_equal(df1, df2)
    assert len(df1) == 60
    assert list(df1.columns[:6]) == [
        "datetime", "open", "high", "low", "close", "volume"
    ]
    assert (df1["high"] >= df1[["open", "close"]].max(axis=1)).all()
    assert (df1["low"] <= df1[["open", "close"]].min(axis=1)).all()
    assert (df1["high"] >= df1["low"]).all()
    assert (df1["volume"] > 0).all()
    assert df1["datetime"].is_monotonic_increasing

    spec_other = ScenarioSpec(**{**spec.__dict__, "seed": 43})
    df3 = build_scenario_frame(spec_other)
    assert not df1["close"].equals(df3["close"])


@pytest.mark.parametrize(
    "kind",
    ["mean_revert", "pullback", "vol_spike", "gap", "flat"],
)
def test_generator_segment_types_valid_ohlc(kind: str) -> None:
    params = {}
    if kind == "gap":
        params = {"percent": 0.02, "slope": 0.1}
    elif kind == "vol_spike":
        params = {"atr_mult": 2.0}
    spec = ScenarioSpec(
        id=f"seg_{kind}",
        seed=5,
        sessions=[SessionSpec(date="2026-01-05", open_label="09:16", bars=20)],
        segments=[SegmentSpec(kind=kind, params=params)],
    )
    df = build_scenario_frame(spec)
    assert len(df) == 20
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["high"] >= df["low"]).all()


def test_generator_explicit_bars_and_pattern_snippets() -> None:
    explicit = ScenarioSpec(
        id="explicit",
        sessions=[SessionSpec(date="2026-01-05", labels=["10:00", "10:01"])],
        segments=[SegmentSpec(kind="explicit_bars", params={"values": [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
             "atr": 2.0, "ema_fast": 100.0},
            (101.0, 102.0, 100.0, 101.5, 500.0),
        ]})],
    )
    df = build_scenario_frame(explicit)
    assert len(df) == 2
    assert df.loc[0, "atr"] == pytest.approx(2.0)
    assert df.loc[1, "close"] == pytest.approx(101.5)
    assert df.loc[1, "volume"] == pytest.approx(500.0)

    pin_spec = ScenarioSpec(
        id="pin",
        sessions=[SessionSpec(date="2026-01-05", labels=["10:00"])],
        segments=[SegmentSpec(kind="pattern_snippet", bars=1, params={"kind": "pin_bull"})],
    )
    pin = build_scenario_frame(pin_spec)
    row = pin.iloc[0]
    body = abs(row["close"] - row["open"])
    lower = min(row["open"], row["close"]) - row["low"]
    upper = row["high"] - max(row["open"], row["close"])
    assert row["close"] > row["open"]
    assert lower >= body * 2
    assert upper <= body * 0.75

    engulf_spec = ScenarioSpec(
        id="engulf",
        sessions=[SessionSpec(date="2026-01-05", labels=["10:00", "10:01"])],
        segments=[SegmentSpec(kind="pattern_snippet", bars=2,
                              params={"kind": "engulf_bull"})],
    )
    engulf = build_scenario_frame(engulf_spec)
    prev, curr = engulf.iloc[0], engulf.iloc[1]
    assert prev["close"] < prev["open"]
    assert curr["close"] > curr["open"]
    assert curr["open"] <= prev["close"]
    assert curr["close"] >= prev["open"]


def test_injections_apply_expected_faults() -> None:
    df = pd.DataFrame(
        {
            "datetime": pd.date_range(
                "2026-01-05 10:00", periods=6, freq="1min", tz=IST
            ),
            "open": [100.0] * 6,
            "high": [101.0] * 6,
            "low": [99.0] * 6,
            "close": [100.5] * 6,
            "atr": [1.0] * 6,
            "ema_fast": [100.0] * 6,
        }
    )
    original = df.copy()
    out = apply_injections(
        df,
        [
            InjectionSpec(kind="invalid_ohlc", params={"at": 0, "kind": "high_below_close"}),
            InjectionSpec(kind="invalid_ohlc", params={"at": 1, "kind": "low_above_min"}),
            InjectionSpec(kind="invalid_ohlc", params={"at": 2, "kind": "high_below_low"}),
            InjectionSpec(kind="nonfinite", params={"at": 3, "column": "atr", "value": "nan"}),
            InjectionSpec(kind="zero_atr", params={"at": 4}),
            InjectionSpec(kind="feature_column", params={"at": 5, "column": "chop_veto", "value": True}),
        ],
    )
    # Original untouched.
    pd.testing.assert_frame_equal(df, original)
    assert out.loc[0, "high"] < max(out.loc[0, "open"], out.loc[0, "close"])
    assert out.loc[1, "low"] > min(out.loc[1, "open"], out.loc[1, "close"])
    assert out.loc[2, "high"] < out.loc[2, "low"]
    assert np.isnan(out.loc[3, "atr"])
    assert out.loc[4, "atr"] == 0.0
    assert bool(out.loc[5, "chop_veto"]) is True

    dropped = apply_injections(
        df,
        [
            InjectionSpec(kind="drop_bar", params={"at_label": "10:02"}),
            InjectionSpec(kind="set_column", params={"column": "market_state", "value": "SIDEWAYS"}),
            InjectionSpec(kind="set_row", params={"at": 0, "values": {"close": 101.5, "exec_adx": 25.0}}),
            InjectionSpec(kind="drop_column", params={"column": "ema_fast"}),
        ],
    )
    assert len(dropped) == 5
    assert "ema_fast" not in dropped.columns
    assert (dropped["market_state"] == "SIDEWAYS").all()
    assert dropped.loc[0, "close"] == pytest.approx(101.5)
    assert dropped.loc[0, "exec_adx"] == pytest.approx(25.0)


def test_featurepack_and_rows_to_frame() -> None:
    df = rows_to_frame(
        [
            {"datetime": "2026-01-05 10:00:00+05:30", "close": 100.0},
            {"datetime": "2026-01-05 10:01:00+05:30", "close": 101.0},
        ]
    )
    assert df["datetime"].iloc[0].tzinfo is not None
    FeaturePack.apply(df, {"ema_fast": 99.0, "exec_adx": [17.0, 23.0]})
    assert (df["ema_fast"] == 99.0).all()
    assert df["exec_adx"].tolist() == [17.0, 23.0]
    FeaturePack.apply(df, {"chop_veto": True}, at_label="10:01")
    assert pd.isna(df.loc[0, "chop_veto"])  # unset on other row
    assert bool(df.loc[1, "chop_veto"]) is True
    with pytest.raises(ValueError):
        FeaturePack.apply(df, {"atr": [1.0]})
