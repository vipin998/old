"""PatternDetector config boundaries, raw preservation and guard tests.

Covers implementation plan tasks 1.2 (typed defaults/zero fix), 1.4
(raw labels, flags, reasons, sequential counts), 1.5 (OHLC/ATR guards)
and 4.2 (v2 same-session engulfing) — see docs/improvment_implimentation.md
§3, §4 and §6.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_engine.models import BacktestConfig
from trading_engine.strategies.pattern_detector import PatternDetector


def _config(**overrides) -> BacktestConfig:
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-06"
    )
    for key, value in overrides.items():
        object.__setattr__(cfg, key, value)
    return cfg


def _frame(rows, start="2026-01-05 09:15", freq="1min") -> pd.DataFrame:
    """Build an OHLC/ATR/EMA frame from (o, h, l, c, atr, ema_fast) rows."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="Asia/Kolkata")
    cols = ["open", "high", "low", "close", "atr", "ema_fast"]
    data = {name: [row[i] for row in rows] for i, name in enumerate(cols)}
    data["datetime"] = idx
    return pd.DataFrame(data)


# A valid bullish pin bar: body=1, lower wick=5 (>= 2*body), upper=0.2 (<= .75).
PIN = (100.0, 101.2, 95.0, 101.0, 1.0, 100.0)


def _pin_with(**changes):
    row = list(PIN)
    positions = {"open": 0, "high": 1, "low": 2, "close": 3, "atr": 4, "ema_fast": 5}
    for key, value in changes.items():
        row[positions[key]] = value
    return tuple(row)


# ---------------------------------------------------------------- defaults / zero


def test_zero_pattern_position_disables_extension_filter() -> None:
    # close - ema_fast = 101 - 99 = 2.0 ATR -> cleared at the canonical 1.5.
    row = _pin_with(ema_fast=99.0)
    cleared = PatternDetector.detect(_frame([row]), _config())
    assert cleared.loc[0, "bullish_pattern"] == ""
    assert cleared.loc[0, "bullish_pattern_raw"] == "Bullish Pin Bar"
    assert cleared.loc[0, "bullish_pattern_rejection_reason"] == "EMA_EXTENSION"
    assert bool(cleared.loc[0, "bull_position_cleared"]) is True

    disabled = PatternDetector.detect(
        _frame([row]), _config(pattern_position_atr_mult=0)
    )
    assert disabled.loc[0, "bullish_pattern"] == "Bullish Pin Bar"
    assert disabled.loc[0, "bullish_pattern_raw"] == "Bullish Pin Bar"
    assert disabled.loc[0, "bullish_pattern_rejection_reason"] == ""
    assert bool(disabled.loc[0, "bull_position_cleared"]) is False


def test_two_point_zero_extension_threshold_also_works() -> None:
    # close - ema_fast = 101 - 98.5 = 2.5 ATR -> cleared at both 1.5 and 2.0.
    row = _pin_with(ema_fast=98.5)
    out = PatternDetector.detect(
        _frame([row]), _config(pattern_position_atr_mult=2.0)
    )
    assert out.loc[0, "bullish_pattern"] == ""
    assert out.loc[0, "bullish_pattern_rejection_reason"] == "EMA_EXTENSION"

    # close - ema_fast = 2.0 ATR -> NOT cleared at 2.0 (strict >), cleared at 1.5.
    row2 = _pin_with(ema_fast=99.0)
    kept = PatternDetector.detect(
        _frame([row2]), _config(pattern_position_atr_mult=2.0)
    )
    assert kept.loc[0, "bullish_pattern"] == "Bullish Pin Bar"


def test_missing_attribute_uses_canonical_1_5_fallback() -> None:
    # Bare namespace: every field falls back to the typed default (1.5 for
    # pattern_position_atr_mult, not the old 2.0).
    row = _pin_with(ema_fast=99.0)
    out = PatternDetector.detect(_frame([row]), SimpleNamespace())
    assert out.loc[0, "bullish_pattern"] == ""
    assert out.loc[0, "bullish_pattern_rejection_reason"] == "EMA_EXTENSION"


def test_string_numeric_values_are_coerced() -> None:
    cfg = SimpleNamespace(
        pattern_position_atr_mult="0",
        big_body_multiplier="1.5",
        min_atr_filter="0",
    )
    out = PatternDetector.detect(_frame([_pin_with(ema_fast=99.0)]), cfg)
    assert out.loc[0, "bullish_pattern"] == "Bullish Pin Bar"


@pytest.mark.parametrize(
    "key,bad",
    [
        ("pattern_position_atr_mult", -0.1),
        ("pattern_position_atr_mult", float("nan")),
        ("pattern_position_atr_mult", float("inf")),
        ("pattern_position_atr_mult", True),
        ("big_body_multiplier", 0),
        ("big_body_multiplier", -1.0),
        ("big_body_multiplier", float("nan")),
        ("big_body_multiplier", float("inf")),
        ("min_atr_filter", -0.1),
        ("min_atr_filter", float("nan")),
        ("min_atr_filter", float("inf")),
        ("preserve_raw_patterns", "maybe"),
        ("pattern_diagnostics_enabled", 2),
        ("pattern_detector_v2_enabled", "maybe"),
        ("engulfing_same_session_only", 2),
    ],
)
def test_invalid_config_raises_value_error(key, bad) -> None:
    with pytest.raises(ValueError) as exc:
        PatternDetector.detect(_frame([PIN]), _config(**{key: bad}))
    assert key in str(exc.value)


# ---------------------------------------------------------- raw + reason trail


def test_raw_labels_flags_reasons_and_clearing() -> None:
    rows = [
        PIN,  # 0: untouched pattern
        _pin_with(ema_fast=99.0),  # 1: EMA_EXTENSION
        _pin_with(atr=np.nan),  # 2: ATR_NOT_READY
        _pin_with(atr=0.0),  # 3: ATR_ZERO
        _pin_with(high=100.5),  # 4: invalid OHLC (high < close)
    ]
    out = PatternDetector.detect(_frame(rows), _config())

    # Legacy labels cleared, raw labels preserved (except invalid OHLC).
    assert out.loc[0, "bullish_pattern"] == "Bullish Pin Bar"
    assert out.loc[0, "bullish_pattern_raw"] == "Bullish Pin Bar"
    assert out.loc[0, "bullish_pattern_rejection_reason"] == ""
    for idx in (1, 2, 3):
        assert out.loc[idx, "bullish_pattern"] == ""
        assert out.loc[idx, "bullish_pattern_raw"] == "Bullish Pin Bar"
    assert out.loc[1, "bullish_pattern_rejection_reason"] == "EMA_EXTENSION"
    assert out.loc[2, "bullish_pattern_rejection_reason"] == "ATR_NOT_READY"
    assert out.loc[3, "bullish_pattern_rejection_reason"] == "ATR_ZERO"

    # Invalid OHLC: no raw label, no detected flag, explicit reason.
    assert out.loc[4, "bullish_pattern"] == ""
    assert out.loc[4, "bullish_pattern_raw"] == ""
    assert out.loc[4, "bullish_pattern_rejection_reason"] == "INVALID_OHLC"
    assert bool(out.loc[4, "ohlc_valid"]) is False
    assert bool(out.loc[4, "bull_pin_detected"]) is False

    # detect flags = raw geometric detection gated by OHLC validity.
    assert out["bull_pin_detected"].tolist() == [True, True, True, True, False]
    assert not out["bear_pin_detected"].any()

    # Counts/flags: one position-cleared, two atr-cleared, sequential.
    assert bool(out.loc[1, "bull_position_cleared"]) is True
    assert bool(out.loc[1, "bull_atr_cleared"]) is False
    assert bool(out.loc[2, "bull_atr_cleared"]) is True
    assert bool(out.loc[3, "bull_atr_cleared"]) is True
    assert bool(out.loc[0, "bull_position_cleared"]) is False
    assert bool(out.loc[0, "bull_atr_cleared"]) is False
    assert out["bull_position_cleared"].sum() == 1
    assert out["bull_atr_cleared"].sum() == 2

    # Number of raw labels removed by clearing == count of cleared flags.
    removed = (out["bullish_pattern_raw"] != "") & (out["bullish_pattern"] == "")
    assert int(removed.sum()) == int(
        (out["bull_position_cleared"] | out["bull_atr_cleared"]).sum()
    )

    assert out["bullish_pattern_valid"].tolist() == [
        out.loc[i, "bullish_pattern"] != "" for i in range(len(out))
    ]


def test_multi_reason_and_sequential_atr_counting() -> None:
    # atr=1.0 is positive but below min_atr_filter=2.0; row 0 is also extended
    # so EMA_EXTENSION is listed first and the bar is NOT double-counted in
    # bull_atr_cleared. Row 1 is below the floor only.
    rows = [
        _pin_with(ema_fast=99.0, atr=1.0),
        _pin_with(ema_fast=101.0, atr=1.0),
    ]
    out = PatternDetector.detect(_frame(rows), _config(min_atr_filter=2.0))
    assert out.loc[0, "bullish_pattern_rejection_reason"] == (
        "EMA_EXTENSION|ATR_BELOW_FLOOR"
    )
    assert out.loc[1, "bullish_pattern_rejection_reason"] == "ATR_BELOW_FLOOR"
    assert bool(out.loc[0, "bull_position_cleared"]) is True
    assert bool(out.loc[0, "bull_atr_cleared"]) is False
    assert bool(out.loc[1, "bull_position_cleared"]) is False
    assert bool(out.loc[1, "bull_atr_cleared"]) is True
    assert out["bull_atr_cleared"].sum() == 1


def test_insufficient_history_is_diagnostic_only() -> None:
    row = _pin_with(ema_fast=np.nan)
    out = PatternDetector.detect(_frame([row]), _config())
    assert out.loc[0, "bullish_pattern_rejection_reason"] == "INSUFFICIENT_HISTORY"
    # Diagnostic only: the pattern label survives when ATR is valid.
    assert out.loc[0, "bullish_pattern"] == "Bullish Pin Bar"
    assert bool(out.loc[0, "bull_position_cleared"]) is False

    # Disabling the extension filter also drops the diagnostic reason.
    off = PatternDetector.detect(
        _frame([row]), _config(pattern_position_atr_mult=0)
    )
    assert off.loc[0, "bullish_pattern_rejection_reason"] == ""


def test_invalid_ohlc_never_emits_pattern_even_with_geometry_match() -> None:
    rows = [
        _pin_with(high=100.5),  # high < max(open, close)
        # low > min(open, close) while still a geometric big body
        (100.0, 104.5, 100.5, 104.0, 1.0, 104.0),
        _pin_with(open=np.nan),  # non-finite
        _pin_with(high=90.0, low=95.0),  # high < low
    ]
    out = PatternDetector.detect(_frame(rows), _config())
    assert (out["bullish_pattern"] == "").all()
    assert (out["bullish_pattern_raw"] == "").all()
    assert out["bull_pin_detected"].sum() == 0
    assert out["ohlc_valid"].sum() == 0
    # Rows 0 and 1 have a matching geometric pin, so INVALID_OHLC is reported.
    assert out.loc[0, "bullish_pattern_rejection_reason"] == "INVALID_OHLC"
    assert out.loc[1, "bullish_pattern_rejection_reason"] == "INVALID_OHLC"


def test_negative_atr_is_invalid_and_blocks_legacy_label() -> None:
    row = _pin_with(atr=-1.0)
    out = PatternDetector.detect(_frame([row]), _config())
    assert out.loc[0, "bullish_pattern"] == ""
    assert out.loc[0, "bullish_pattern_raw"] == "Bullish Pin Bar"
    assert out.loc[0, "bullish_pattern_rejection_reason"] == "ATR_NOT_READY"
    assert bool(out.loc[0, "bull_atr_cleared"]) is True


# ---------------------------------------------------------- v2 cross-session


def _engulfing_frame() -> pd.DataFrame:
    # Row 0 bearish (2026-01-05), row 1 bullish engulfing on the next day.
    return _frame(
        [
            (102.0, 103.0, 99.0, 100.0, 1.0, 100.0),
            (99.0, 103.5, 98.5, 103.0, 1.0, 103.0),
        ],
        start="2026-01-05 15:29",
        freq="1min",
    ).assign(
        datetime=pd.to_datetime(
            ["2026-01-05 15:29:00+05:30", "2026-01-06 09:16:00+05:30"]
        )
    )


def test_v2_rejects_cross_session_engulfing_but_keeps_raw_evidence() -> None:
    out = PatternDetector.detect(
        _engulfing_frame(), _config(pattern_detector_v2_enabled=True)
    )
    row = out.iloc[1]
    assert row["bullish_pattern"] == ""
    assert row["bullish_pattern_raw"] == "Bullish Engulfing"
    assert "CROSS_SESSION" in row["bullish_pattern_rejection_reason"]
    assert bool(row["bull_engulfing_detected"]) is True
    # The previous-day bar is not erroneously engulfing anything.
    assert out.iloc[0]["bullish_pattern_raw"] == ""


def test_legacy_mode_keeps_cross_session_engulfing_label() -> None:
    out = PatternDetector.detect(
        _engulfing_frame(),
        _config(
            pattern_detector_v2_enabled=False,
            engulfing_same_session_only=True,
        ),
    )
    assert out.iloc[1]["bullish_pattern"] == "Bullish Engulfing"
    assert out.iloc[1]["bullish_pattern_rejection_reason"] == ""


def test_v2_engulfing_same_session_flag_off_restores_cross_session_label() -> None:
    out = PatternDetector.detect(
        _engulfing_frame(),
        _config(
            pattern_detector_v2_enabled=True,
            engulfing_same_session_only=False,
        ),
    )
    assert out.iloc[1]["bullish_pattern"] == "Bullish Engulfing"


def test_v2_allows_same_session_engulfing() -> None:
    same_day = _frame(
        [
            (102.0, 103.0, 99.0, 100.0, 1.0, 100.0),
            (99.0, 103.5, 98.5, 103.0, 1.0, 103.0),
        ]
    )
    out = PatternDetector.detect(
        same_day, _config(pattern_detector_v2_enabled=True)
    )
    assert out.iloc[1]["bullish_pattern"] == "Bullish Engulfing"
    assert "CROSS_SESSION" not in out.iloc[1]["bullish_pattern_rejection_reason"]


# ------------------------------------------------------------ diagnostics gates


RAW_ONLY_COLUMNS = {
    "bullish_pattern_raw",
    "bearish_pattern_raw",
    "bull_pin_detected",
    "bull_engulfing_detected",
    "bull_big_body_detected",
    "bear_pin_detected",
    "bear_engulfing_detected",
    "bear_big_body_detected",
}
DIAGNOSTIC_COLUMNS = {
    "bullish_pattern_rejection_reason",
    "bearish_pattern_rejection_reason",
    "bull_position_cleared",
    "bear_position_cleared",
    "bull_atr_cleared",
    "bear_atr_cleared",
    "ohlc_valid",
    "bullish_pattern_valid",
    "bearish_pattern_valid",
}


def _mixed_frame() -> pd.DataFrame:
    return _frame(
        [
            PIN,
            _pin_with(ema_fast=99.0),
            _pin_with(atr=np.nan),
        ]
    )


def test_both_flags_off_restores_exact_legacy_columns() -> None:
    base = _mixed_frame()
    out = PatternDetector.detect(
        base,
        _config(preserve_raw_patterns=False, pattern_diagnostics_enabled=False),
    )
    assert set(out.columns) == set(base.columns) | {
        "bullish_pattern",
        "bearish_pattern",
    }
    assert not (RAW_ONLY_COLUMNS & set(out.columns))
    assert not (DIAGNOSTIC_COLUMNS & set(out.columns))


def test_raw_and_diagnostics_gates_are_independent() -> None:
    base = _mixed_frame()

    raw_only = PatternDetector.detect(
        base.copy(),
        _config(preserve_raw_patterns=True, pattern_diagnostics_enabled=False),
    )
    assert RAW_ONLY_COLUMNS <= set(raw_only.columns)
    assert not (DIAGNOSTIC_COLUMNS & set(raw_only.columns))

    diag_only = PatternDetector.detect(
        base.copy(),
        _config(preserve_raw_patterns=False, pattern_diagnostics_enabled=True),
    )
    assert not (RAW_ONLY_COLUMNS & set(diag_only.columns))
    assert DIAGNOSTIC_COLUMNS <= set(diag_only.columns)

    both = PatternDetector.detect(base.copy(), _config())
    assert RAW_ONLY_COLUMNS <= set(both.columns)
    assert DIAGNOSTIC_COLUMNS <= set(both.columns)


def test_legacy_labels_are_identical_across_diagnostic_toggles() -> None:
    base = _mixed_frame()
    legacy = PatternDetector.detect(
        base.copy(),
        _config(preserve_raw_patterns=False, pattern_diagnostics_enabled=False),
    )
    full = PatternDetector.detect(base.copy(), _config())
    pd.testing.assert_series_equal(legacy["bullish_pattern"], full["bullish_pattern"])
    pd.testing.assert_series_equal(legacy["bearish_pattern"], full["bearish_pattern"])
