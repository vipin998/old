"""Unit tests for the candle-angle entry confluence gates.

Mechanism A: pattern-free entries must also print a decisive body in the
trade direction (|candle_angle_atr_deg| >= threshold).
Mechanism B: crossover entries only count when the crossing candle (or a
candle within the configured lookback) prints such a body.

Both gates are OFF by default (threshold 0.0) - enabling them must not
change any other entry method, and invalid candles (NaN angle) are
excluded by the comparison being False, never zero-filled.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.entry_assembler import EntryAssembler
from trading_engine.strategies.funnel import Funnel


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31",
        timeframe=TimeFrame.M5, **overrides,
    )


def _run(df, cfg):
    up = pd.Series(True, index=df.index)
    down = pd.Series(False, index=df.index)
    ctx = SimpleNamespace(
        df=df, config=cfg, up=up, down=down, min_slope=30.0,
        funnel=Funnel(False, False),
    )
    return EntryAssembler.apply(ctx)


def _base_df(n: int = 6) -> pd.DataFrame:
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    return pd.DataFrame({
        "datetime": idx,
        "open": [100.0] * n, "high": [102.0] * n, "low": [98.0] * n,
        "close": [101.0] * n, "atr": [2.0] * n,
        "ema_fast": [101.0] * n, "ema_slow": [100.5] * n,
        "ema_fast_slope_deg": [60.0] * n, "ema_slow_slope_deg": [50.0] * n,
        "candle_angle_atr_deg": [40.0] * n,
        "bullish_pattern": [""] * n, "bearish_pattern": [""] * n,
    })


def _cross_df(n: int = 10) -> pd.DataFrame:
    """fast crosses UP over slow at idx3, DOWN under slow at idx8."""
    fast = [9.0, 10.0, 11.0, 12.0, 13.0, 13.0, 12.0, 11.0, 10.0, 9.0]
    slow = [11.0] * n
    idx = pd.date_range("2026-01-05 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    return pd.DataFrame({
        "datetime": idx,
        "open": [f - 0.5 for f in fast], "high": [f + 1.0 for f in fast],
        "low": [f - 1.0 for f in fast], "close": fast, "atr": [2.0] * n,
        "ema_fast": fast, "ema_slow": slow,
        "ema_fast_slope_deg": [40.0] * n, "ema_slow_slope_deg": [30.0] * n,
        "candle_angle_atr_deg": [40.0] * n,
        "bullish_pattern": [""] * n, "bearish_pattern": [""] * n,
    })


# ------------------------------------------------------------ Mechanism A

def test_pattern_free_gate_off_by_default():
    df = _base_df()
    df["candle_angle_atr_deg"] = [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    ctx = _run(df, _cfg(allow_pattern_free_entry=True,
                        pattern_free_max_extension_atr=0.0,
                        pattern_free_allowed_timeframes=[]))
    # threshold 0 -> the gate is a no-op: every trend bar qualifies,
    # even with an entirely-NaN angle column.
    assert bool(ctx.entry_methods["slong"].all())


def test_pattern_free_requires_decisive_body_in_trade_direction():
    df = _base_df()
    df["candle_angle_atr_deg"] = [40.0, np.nan, 20.0, 30.0, -40.0, 40.0]
    ctx = _run(df, _cfg(allow_pattern_free_entry=True,
                        pattern_free_max_extension_atr=0.0,
                        pattern_free_allowed_timeframes=[],
                        pattern_free_candle_angle_min=30.0))
    # NaN (doji) and 20 excluded; 30 == threshold inclusive; -40 wrong dir.
    assert ctx.entry_methods["slong"].tolist() == [
        True, False, False, True, False, True]
    assert not bool(ctx.entry_methods["sshort"].any())


def test_pattern_free_other_gates_still_apply():
    """The angle gate ANDs with the existing chain - it cannot resurrect a
    bar the trend/lead gates rejected."""
    df = _base_df()
    df["ema_fast_slope_deg"] = [20.0] * 6   # below _strong (45) for all bars
    ctx = _run(df, _cfg(allow_pattern_free_entry=True,
                        pattern_free_max_extension_atr=0.0,
                        pattern_free_allowed_timeframes=[],
                        pattern_free_candle_angle_min=30.0))
    assert not bool(ctx.entry_methods["slong"].any())


# ------------------------------------------------------------ Mechanism B

def test_crossover_gate_off_keeps_plain_crosses():
    ctx = _run(_cross_df(), _cfg(allow_crossover_entry=True))
    assert ctx.entry_methods["xlong"].tolist() == [
        False, False, False, True, False, False, False, False, False, False]
    # NOTE: the first bar counts as a down-cross when fast < slow (no
    # previous bar exists) - pre-existing crossover behaviour, unchanged.
    assert ctx.entry_methods["xshort"].tolist() == [
        True, False, False, False, False, False, False, False, True, False]


def test_crossover_doji_cross_blocked_and_lookback_rescues():
    df = _cross_df()
    df.loc[3, "candle_angle_atr_deg"] = np.nan   # doji on the cross bar
    # lookback 0: the cross bar itself must carry the body -> nothing fires
    ctx0 = _run(df, _cfg(allow_crossover_entry=True,
                         crossover_candle_angle_min=30.0,
                         crossover_candle_lookback_bars=0))
    assert not bool(ctx0.entry_methods["xlong"].any())
    # lookback 1: the bar after the cross (angle 40) carries the entry
    ctx1 = _run(df, _cfg(allow_crossover_entry=True,
                         crossover_candle_angle_min=30.0,
                         crossover_candle_lookback_bars=1))
    assert ctx1.entry_methods["xlong"].tolist() == [
        False, False, False, False, True, False, False, False, False, False]


def test_crossover_angle_boundary_inclusive():
    df = _cross_df()
    df.loc[3, "candle_angle_atr_deg"] = 30.0    # exactly the threshold counts
    ctx = _run(df, _cfg(allow_crossover_entry=True,
                        crossover_candle_angle_min=30.0))
    assert bool(ctx.entry_methods["xlong"].iloc[3])


def test_crossover_short_side_requires_bearish_body():
    df = _cross_df()
    df.loc[8, "candle_angle_atr_deg"] = -30.0   # bearish body at the down cross
    ctx = _run(df, _cfg(allow_crossover_entry=True,
                        crossover_candle_angle_min=30.0))
    assert bool(ctx.entry_methods["xshort"].iloc[8])
    # a bullish body at a down cross does NOT qualify
    df2 = _cross_df()
    df2.loc[8, "candle_angle_atr_deg"] = 40.0
    ctx2 = _run(df2, _cfg(allow_crossover_entry=True,
                          crossover_candle_angle_min=30.0))
    assert not bool(ctx2.entry_methods["xshort"].any())
