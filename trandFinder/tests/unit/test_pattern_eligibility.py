"""PatternEligibilityEvaluator tests (Phase 4 quality filters).

Each filter is behind its own default-off flag under the master
``pattern_quality_filters_enabled`` switch (plan task 4.1 / §6).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.pattern_eligibility import PatternEligibilityEvaluator
from trading_engine.strategies.sweep_context import SweepContext

TZ = "Asia/Kolkata"


def _config(**overrides) -> BacktestConfig:
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-06",
        timeframe=TimeFrame.M1,
        pattern_quality_filters_enabled=True,
    )
    for key, value in overrides.items():
        object.__setattr__(cfg, key, value)
    return cfg


def _frame(rows, starts=None) -> pd.DataFrame:
    if starts is None:
        idx = pd.date_range("2026-01-05 10:00", periods=len(rows), freq="1min", tz=TZ)
    else:
        idx = pd.to_datetime(starts)
    df = pd.DataFrame(
        rows, columns=["open", "high", "low", "close", "atr", "ema_fast"]
    )
    df.insert(0, "datetime", idx)
    df["ema_slow"] = df["ema_fast"]
    return df


def _ctx(df: pd.DataFrame, **cfg_overrides) -> SweepContext:
    return SweepContext(
        df=df,
        config=_config(**cfg_overrides),
        tf_name="1min",
        fast=9,
        slow=15,
        atr_period=14,
        warmup_bars=0,
        handling="warn_only",
        partial_summary={},
    )


def _cand(index, *, direction=1, method="CANDLE_PATTERN", raw_pattern=""):
    return SimpleNamespace(
        candidate_id="CAND-TEST0000000001",
        index=index,
        bar_end=None,
        direction=direction,
        method=method,
        raw_pattern=raw_pattern,
        rejection_reasons=[],
        pattern_eligible=True,
    )


def _evaluate(df, cfg_overrides, cand_kwargs):
    ctx = _ctx(df, **cfg_overrides)
    cand = _cand(**cand_kwargs)
    out = PatternEligibilityEvaluator.evaluate(ctx, [cand])
    return ctx, out[0]


# ------------------------------------------------------------ compute_evidence


def test_compute_evidence_is_ctx_based_and_returns_ratios() -> None:
    df = _frame([
        (100.0, 103.0, 99.0, 102.0, 2.0, 101.0),
        (100.0, 101.0, 98.0, 100.5, 1.0, 99.0),
    ])
    cfg = _config()
    # No historical baseline needed unless the filter reads it; lookback values
    # must still be valid typed positive ints.
    ctx = SweepContext(
        df=df, config=cfg, tf_name="1min", fast=9, slow=15,
        atr_period=14, warmup_bars=0, handling="warn_only",
        partial_summary={},
    )
    evidence = PatternEligibilityEvaluator.compute_evidence(ctx)
    assert "body_atr_ratio" in evidence.columns
    assert "close_location" in evidence.columns
    assert "range_atr_ratio" in evidence.columns
    assert "above_pct_ema_fast" in evidence.columns
    assert "body_low_distance_ema_atr" in evidence.columns
    assert "body_atr_ratio" not in ctx.df.columns  # compute does not mutate ctx.df
    # Row 0: body=2, atr=2 -> 1.0; range=4 -> 2.0; close_loc=(102-99)/4=.75.
    assert evidence.loc[0, "body_atr_ratio"] == pytest.approx(1.0)
    assert evidence.loc[0, "range_atr_ratio"] == pytest.approx(2.0)
    assert evidence.loc[0, "close_location"] == pytest.approx(0.75)
    # Row 1: body=0.5, range=3 -> close_loc=(100.5-98)/3.
    assert evidence.loc[1, "close_location"] == pytest.approx(2.5 / 3.0)


def test_master_flag_off_is_noop_and_adds_no_evidence_columns() -> None:
    df = _frame([(100.0, 101.0, 99.0, 100.5, 1.0, 200.0)])
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-05", end_date="2026-01-05"
    )
    object.__setattr__(cfg, "pattern_quality_filters_enabled", False)
    object.__setattr__(cfg, "ema_extension_evidence_enabled", True)
    ctx = SweepContext(
        df=df, config=cfg, tf_name="1min", fast=9, slow=15,
        atr_period=14, warmup_bars=0, handling="warn_only",
        partial_summary={},
    )
    cand = _cand(0, raw_pattern="Bullish Pin Bar")
    cand.pattern_eligible = False  # contract field reset to True when off
    cand.rejection_reasons = ["OLD"]
    out = PatternEligibilityEvaluator.evaluate(ctx, [cand])[0]
    assert out.pattern_eligible is True
    assert out.rejection_reasons == ["OLD"]
    assert "body_atr_ratio" not in ctx.df.columns


# ---------------------------------------------------- big body quality filters


def _big_body_hist_frame(last_body: float) -> pd.DataFrame:
    rows = []
    for i in range(6):
        body = last_body if i == 5 else 1.0
        rows.append((100.0, 100.0 + body + 0.5, 99.5, 100.0 + body, 1.0, 99.0))
    return _frame(rows)


def test_big_body_historical_baseline_filter() -> None:
    cfg = dict(
        big_body_historical_baseline_enabled=True,
        big_body_lookback=5,
        big_body_min_history=5,
        big_body_multiplier=1.5,
    )
    # Historical mean (excluding current) is 1.0; 1.2 < 1.5*1.0 -> rejected.
    _, weak = _evaluate(
        _big_body_hist_frame(1.2), cfg,
        dict(index=5, raw_pattern="Bullish Big Body"),
    )
    assert weak.pattern_eligible is False
    assert weak.rejection_reasons == ["BIG_BODY_HISTORICAL_BASELINE"]

    # 2.0 >= 1.5 -> accepted.
    _, strong = _evaluate(
        _big_body_hist_frame(2.0), cfg,
        dict(index=5, raw_pattern="Bullish Big Body"),
    )
    assert strong.pattern_eligible is True
    assert strong.rejection_reasons == []

    # Off -> weak body accepted.
    _, off = _evaluate(
        _big_body_hist_frame(1.2),
        dict(
            big_body_historical_baseline_enabled=False,
            big_body_lookback=5, big_body_min_history=5,
        ),
        dict(index=5, raw_pattern="Bullish Big Body"),
    )
    assert off.pattern_eligible is True

    # Method-specific: PULLBACK is not subjected to candle-pattern quality.
    _, other = _evaluate(
        _big_body_hist_frame(1.2), cfg,
        dict(index=5, method="PULLBACK", raw_pattern="Bullish Big Body"),
    )
    assert other.pattern_eligible is True


def test_big_body_close_location_and_body_atr_filters() -> None:
    cfg = dict(
        big_body_close_location_enabled=True,
        body_atr_min=0.5,
        bull_close_location_min=0.75,
        bear_close_location_max=0.25,
    )
    good = _frame([(100.0, 103.0, 99.0, 102.0, 1.0, 99.0)])
    _, ok = _evaluate(
        good, cfg, dict(index=0, raw_pattern="Bullish Big Body")
    )
    assert ok.pattern_eligible is True

    bad_loc = _frame([(100.0, 104.0, 98.0, 101.0, 1.0, 99.0)])
    _, loc = _evaluate(
        bad_loc, cfg, dict(index=0, raw_pattern="Bullish Big Body")
    )
    assert loc.rejection_reasons == ["BIG_BODY_CLOSE_LOCATION"]

    bad_atr = _frame([(100.0, 100.3, 99.8, 100.2, 1.0, 99.0)])
    _, atr = _evaluate(
        bad_atr, cfg, dict(index=0, raw_pattern="Bullish Big Body")
    )
    assert atr.rejection_reasons == ["BIG_BODY_BODY_ATR"]

    # Bear mirror: close near the low passes; close in the middle fails.
    bear_ok = _frame([(102.0, 103.0, 99.0, 100.0, 1.0, 103.0)])
    _, b_ok = _evaluate(
        bear_ok, cfg, dict(index=0, direction=-1, raw_pattern="Bearish Big Body")
    )
    assert b_ok.pattern_eligible is True
    bear_bad = _frame([(102.0, 102.0, 98.0, 100.0, 1.0, 103.0)])
    _, b_bad = _evaluate(
        bear_bad, cfg,
        dict(index=0, direction=-1, raw_pattern="Bearish Big Body"),
    )
    assert b_bad.rejection_reasons == ["BIG_BODY_CLOSE_LOCATION"]


# ------------------------------------------------------------ pin bar filters


def test_pin_bar_range_and_wick_quality_filters() -> None:
    good_pin = _frame([(100.0, 101.0, 98.0, 100.5, 1.0, 99.0)])
    cfg_both = dict(
        pin_bar_quality_enabled=True,
        pin_bar_wick_quality_enabled=True,
        min_range_atr_mult=0.2,
    )
    _, ok = _evaluate(
        good_pin, cfg_both, dict(index=0, raw_pattern="Bullish Pin Bar")
    )
    assert ok.pattern_eligible is True

    bad_wick = _frame([(100.0, 102.0, 99.0, 100.5, 1.0, 99.0)])
    _, wick = _evaluate(
        bad_wick, cfg_both, dict(index=0, raw_pattern="Bullish Pin Bar")
    )
    assert wick.rejection_reasons == ["PIN_BAR_WICK_QUALITY"]

    # Large ATR -> range/ATR below floor -> range reason only.
    big_atr = _frame([(100.0, 101.0, 98.0, 100.5, 100.0, 99.0)])
    _, rng = _evaluate(
        big_atr, cfg_both, dict(index=0, raw_pattern="Bullish Pin Bar")
    )
    assert rng.rejection_reasons == ["PIN_BAR_RANGE_ATR"]

    # Zero min_range_atr_mult disables the range check.
    _, zero = _evaluate(
        big_atr,
        dict(
            pin_bar_quality_enabled=True,
            pin_bar_wick_quality_enabled=False,
            min_range_atr_mult=0.0,
        ),
        dict(index=0, raw_pattern="Bullish Pin Bar"),
    )
    assert zero.pattern_eligible is True

    # Method-specific: PULLBACK is exempt from pin-bar candle quality.
    _, other = _evaluate(
        bad_wick, cfg_both,
        dict(index=0, method="PULLBACK", raw_pattern="Bullish Pin Bar"),
    )
    assert len(other.rejection_reasons) == 0


# ---------------------------------------------------------- engulfing filters


def _engulf_frame(*, curr_open=99.5, curr_close=103.0, cross_day=False):
    starts = (
        ["2026-01-05 15:29:00+05:30", "2026-01-06 09:16:00+05:30"]
        if cross_day else None
    )
    rows = [
        (101.0, 102.0, 99.0, 100.0, 1.0, 100.0),
        (curr_open, max(curr_close, curr_open) + 0.5, min(curr_close, curr_open) - 0.5,
         curr_close, 1.0, 100.0),
    ]
    return _frame(rows, starts=starts)


def test_engulfing_quality_ratio_strict_and_cross_session() -> None:
    cfg = dict(
        engulfing_quality_enabled=True,
        engulf_min_body_ratio=1.2,
        engulf_strict=False,
        engulfing_same_session_only=True,
    )
    # Current body 1.1 / prev body 1.0 = 1.1 < 1.2 -> rejected.
    _, low = _evaluate(
        _engulf_frame(curr_open=99.5, curr_close=100.6), cfg,
        dict(index=1, raw_pattern="Bullish Engulfing"),
    )
    assert low.rejection_reasons == ["ENGULF_BODY_RATIO"]

    # Body 3.5 / 1.0 = 3.5 >= 1.2 -> passes.
    _, ok = _evaluate(
        _engulf_frame(), cfg,
        dict(index=1, raw_pattern="Bullish Engulfing"),
    )
    assert ok.pattern_eligible is True

    strict_cfg = dict(cfg, engulf_strict=True)
    # Strict overshoot requires open < prev close (100); 100.2 fails.
    _, strict_bad = _evaluate(
        _engulf_frame(curr_open=100.2, curr_close=103.0), strict_cfg,
        dict(index=1, raw_pattern="Bullish Engulfing"),
    )
    assert strict_bad.rejection_reasons == ["ENGULF_STRICT"]
    _, strict_ok = _evaluate(
        _engulf_frame(curr_open=99.5, curr_close=103.0), strict_cfg,
        dict(index=1, raw_pattern="Bullish Engulfing"),
    )
    assert strict_ok.pattern_eligible is True

    cross = _engulf_frame(curr_open=99.5, curr_close=101.0, cross_day=True)
    _, cross_bad = _evaluate(
        cross, cfg, dict(index=1, raw_pattern="Bullish Engulfing")
    )
    assert cross_bad.rejection_reasons == ["CROSS_SESSION"]
    _, cross_ok = _evaluate(
        cross, dict(cfg, engulfing_same_session_only=False),
        dict(index=1, raw_pattern="Bullish Engulfing"),
    )
    assert cross_ok.pattern_eligible is True


# ------------------------------------------- body position vs EMA + extension


def test_body_position_modes_and_method_exemptions() -> None:
    # Bull body low=100 high=102; fast EMA 101 => 50% above, slow EMA 99 => 100%.
    df = _frame([(100.0, 102.5, 99.5, 102.0, 1.0, 101.0)])
    df["ema_slow"] = 99.0
    base = dict(
        body_position_enabled=True,
        buy_body_above_ema_pct=75.0,
        sell_body_below_ema_pct=75.0,
    )
    for mode, expected_reason in (
        ("BOTH_EMAS", True),
        ("FAST_ONLY", True),
        ("SLOW_ONLY", False),
        ("EITHER_EMA", False),
    ):
        cfg = dict(base, body_position_ema_mode=mode)
        _, cand = _evaluate(
            df.copy(), cfg, dict(index=0, raw_pattern="Bullish Pin Bar")
        )
        assert ("BODY_POSITION_EMA" in cand.rejection_reasons) is expected_reason, mode

    for method in ("PULLBACK", "TREND_ENGINE"):
        _, exempt = _evaluate(
            df.copy(), dict(base, body_position_ema_mode="BOTH_EMAS"),
            dict(index=0, method=method, raw_pattern="Bullish Pin Bar"),
        )
        assert exempt.pattern_eligible is True, method
    _, pattern_free = _evaluate(
        df.copy(), dict(base, body_position_ema_mode="BOTH_EMAS"),
        dict(index=0, method="PATTERN_FREE", raw_pattern=""),
    )
    assert "BODY_POSITION_EMA" in pattern_free.rejection_reasons

    # Sell side mirrored: fast EMA 101 => 50% below, slow EMA 103 => 100%.
    bear = _frame([(102.0, 102.5, 99.5, 100.0, 1.0, 101.0)])
    bear["ema_slow"] = 103.0
    _, bear_ok = _evaluate(
        bear.copy(), dict(base, body_position_ema_mode="SLOW_ONLY"),
        dict(index=0, direction=-1, raw_pattern="Bearish Pin Bar"),
    )
    assert bear_ok.pattern_eligible is True
    _, bear_bad = _evaluate(
        bear.copy(), dict(base, body_position_ema_mode="BOTH_EMAS"),
        dict(index=0, direction=-1, raw_pattern="Bearish Pin Bar"),
    )
    assert "BODY_POSITION_EMA" in bear_bad.rejection_reasons


def test_ema_extension_evidence_new_path() -> None:
    cfg = dict(
        ema_extension_evidence_enabled=True,
        pattern_position_atr_mult=1.5,
    )
    # Bull: body low=100, EMA=98, ATR=1 -> +2.0 ATR > 1.5 -> rejected.
    far_bull = _frame([(100.0, 101.5, 99.5, 101.0, 1.0, 98.0)])
    _, bad = _evaluate(
        far_bull, cfg, dict(index=0, raw_pattern="Bullish Pin Bar")
    )
    assert bad.rejection_reasons == ["EMA_EXTENSION_BODY"]

    near_bull = _frame([(100.0, 101.5, 99.5, 101.0, 1.0, 99.5)])
    _, ok = _evaluate(
        near_bull, cfg, dict(index=0, raw_pattern="Bullish Pin Bar")
    )
    assert ok.pattern_eligible is True

    # Bear: body high=102, EMA=104 -> -2.0 ATR < -1.5 -> rejected.
    far_bear = _frame([(102.0, 102.5, 100.5, 101.0, 1.0, 104.0)])
    _, b_bad = _evaluate(
        far_bear, cfg,
        dict(index=0, direction=-1, raw_pattern="Bearish Pin Bar"),
    )
    assert b_bad.rejection_reasons == ["EMA_EXTENSION_BODY"]
    near_bear = _frame([(102.0, 102.5, 100.5, 101.0, 1.0, 103.0)])
    _, b_ok = _evaluate(
        near_bear, cfg,
        dict(index=0, direction=-1, raw_pattern="Bearish Pin Bar"),
    )
    assert b_ok.pattern_eligible is True

    # Method exemptions and zero-distance disable.
    _, exempt = _evaluate(
        far_bull, cfg,
        dict(index=0, method="PULLBACK", raw_pattern="Bullish Pin Bar"),
    )
    assert exempt.pattern_eligible is True
    _, zero = _evaluate(
        far_bull, dict(cfg, pattern_position_atr_mult=0.0),
        dict(index=0, raw_pattern="Bullish Pin Bar"),
    )
    assert zero.pattern_eligible is True
    _, off = _evaluate(
        far_bull, dict(cfg, ema_extension_evidence_enabled=False),
        dict(index=0, raw_pattern="Bullish Pin Bar"),
    )
    assert off.pattern_eligible is True


# ------------------------------------------------------------ config validation


@pytest.mark.parametrize(
    "key,bad",
    [
        ("big_body_lookback", 0),
        ("big_body_lookback", True),
        ("big_body_min_history", 0),
        ("bull_close_location_min", 1.5),
        ("bull_close_location_min", -0.1),
        ("bear_close_location_max", 1.5),
        ("buy_body_above_ema_pct", 101.0),
        ("sell_body_below_ema_pct", -1.0),
        ("body_position_ema_mode", "NOPE"),
        ("body_position_ema_mode", 123),
        ("big_body_body_atr_min", -1.0),
        ("engulf_min_body_ratio", 0.0),
        ("pattern_position_atr_mult", -1.0),
        ("engulf_strict", "not-a-bool"),
    ],
)
def test_invalid_quality_config_raises_value_error(key, bad) -> None:
    df = _frame([(100.0, 101.0, 99.0, 100.5, 1.0, 99.0)])
    ctx = _ctx(df, **{key: bad})
    with pytest.raises(ValueError) as exc:
        PatternEligibilityEvaluator.evaluate(
            ctx, [_cand(0, raw_pattern="Bullish Big Body")]
        )
    assert key in str(exc.value)
