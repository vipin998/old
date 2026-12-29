"""Unit tests for ReversalEarlyGate (late-entry fix)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from trading_engine.models import BacktestConfig
from trading_engine.strategies.funnel import Funnel
from trading_engine.strategies.reversal_early import ReversalEarlyGate
from trading_engine.strategies.sweep_context import SweepContext


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02",
        reversal_early_enabled=True, **overrides,
    )


def _ctx(df: pd.DataFrame, config: BacktestConfig) -> SweepContext:
    ctx = SweepContext(
        df=df, config=config, tf_name="2min", fast=9, slow=15,
        atr_period=14, warmup_bars=0, handling="trim", partial_summary={},
    )
    ctx.funnel = Funnel(False, False)
    ctx.long_entry = pd.Series(False, index=df.index, dtype=bool)
    ctx.short_entry = pd.Series(False, index=df.index, dtype=bool)
    return ctx


def _frame(n: int = 24, atr: float = 10.0, chop: np.ndarray | None = None) -> pd.DataFrame:
    """Fast EMA crosses below slow at bar 6; bars drift lower afterwards."""
    idx = np.arange(n)
    fast = 100.0 - 0.6 * idx
    slow = 98.0 - 0.1 * idx
    close = fast - atr  # extension = 1.0 ATR (<= 2.5)
    df = pd.DataFrame(
        {
            "datetime": pd.date_range(
                "2026-01-02 09:15:00", periods=n, freq="2min",
                tz="Asia/Kolkata",
            ),
            "open": close + 2.0,
            "high": close + 3.0,
            "low": close - 1.0,
            "close": close,
            "ema_fast": fast,
            "ema_slow": slow,
            "atr": float(atr),
            "is_warmup": False,
            "chop_veto": (
                chop.astype(bool) if chop is not None
                else np.zeros(n, dtype=bool)
            ),
            "bearish_pattern": "",
            "bullish_pattern": "",
        },
        index=idx,
    )
    return df


def _run(df: pd.DataFrame, config: BacktestConfig, label: str = "Bearish Engulfing",
         bars=(7,)) -> SweepContext:
    ctx = _ctx(df, config)
    ctx.df = df.copy()
    if label:
        col = "bullish_pattern" if label.lower().startswith("bull") else "bearish_pattern"
        ctx.df.loc[list(bars), col] = label
    return ReversalEarlyGate.apply(ctx)


def test_short_reinstated_on_fresh_cross_with_evidence() -> None:
    df = _frame()
    ctx = _run(df, _cfg())
    added = ctx.df["reversal_early_entry"]
    assert added.iloc[7]
    assert ctx.short_entry.iloc[7]
    assert not ctx.long_entry.any()


def test_one_entry_per_event() -> None:
    df = _frame()
    ctx = _run(df, _cfg(), bars=(7, 8))
    added = ctx.df["reversal_early_entry"]
    assert added.iloc[7]
    assert not added.iloc[8]  # same crossover event


def test_expired_event_never_revives() -> None:
    df = _frame()
    ctx = _run(df, _cfg(), bars=(20,))  # cross at 6 -> age 14 > max 5
    assert not ctx.df["reversal_early_entry"].any()
    assert not ctx.short_entry.any()


def test_chop_veto_blocks_but_next_bar_can_fire() -> None:
    chop = np.zeros(24, dtype=bool)
    chop[7] = True
    df = _frame(chop=chop)
    ctx = _run(df, _cfg(), bars=(7, 8))
    assert not ctx.short_entry.iloc[7]
    assert ctx.short_entry.iloc[8]


def test_warmup_bar_blocked() -> None:
    df = _frame()
    df.loc[7, "is_warmup"] = True
    ctx = _run(df, _cfg(), bars=(7,))
    assert not ctx.short_entry.any()


def test_no_entry_without_cross() -> None:
    df = _frame()
    # Make fast EMA stay above slow forever (no cross).
    df["ema_fast"] = df["ema_slow"] + 5.0
    ctx = _run(df, _cfg(), bars=(7,))
    assert not ctx.short_entry.any()


def test_bullish_mirror() -> None:
    idx = np.arange(24)
    slow = 98.0 + 0.1 * idx
    fast = slow + 0.7 * idx  # crosses above slow at bar 1 (fast diff 0.8 > 0.05 ATR)
    atr = 10.0
    close = fast + atr
    df = pd.DataFrame(
        {
            "datetime": pd.date_range(
                "2026-01-02 09:15:00", periods=24, freq="2min", tz="Asia/Kolkata"),
            "open": close - 2.0,
            "high": close + 3.0,
            "low": close - 1.0,
            "close": close,
            "ema_fast": fast,
            "ema_slow": slow,
            "atr": atr,
            "is_warmup": False,
            "chop_veto": np.zeros(24, dtype=bool),
            "bearish_pattern": "",
            "bullish_pattern": "",
        },
        index=idx,
    )
    ctx = _run(df, _cfg(), label=None, bars=(3,))
    # Cross at bar 1; bar 3 is alive (age 2) but has no candle -> no entry.
    assert not ctx.long_entry.any()
    ctx2 = _run(df, _cfg(), label="Bullish Engulfing", bars=(5,))
    assert ctx2.long_entry.iloc[5]
    assert not ctx2.short_entry.any()


def test_gate_is_noop_when_flag_off() -> None:
    df = _frame()
    cfg = replace(_cfg(), reversal_early_enabled=False)
    ctx = _run(df, cfg)
    assert "reversal_early_entry" not in ctx.df.columns
    assert not ctx.short_entry.any()


def test_direction_disable_blocks_short() -> None:
    df = _frame()
    cfg = _cfg(allow_short=False)
    ctx = _run(df, cfg)
    assert not ctx.short_entry.any()


def test_blocked_pattern_list_respected() -> None:
    df = _frame()
    cfg = _cfg(blocked_patterns=["bearish engulfing"])
    ctx = _run(df, cfg)
    assert not ctx.short_entry.any()


def test_extension_limit_blocks_far_entries() -> None:
    df = _frame()
    df["close"] = df["ema_fast"] - 30.0  # 3.0 ATR extension
    cfg = _cfg(reversal_max_extension_atr=2.5)
    ctx = _run(df, cfg)
    assert not ctx.short_entry.any()


def test_session_window_respected() -> None:
    df = _frame()
    cfg = _cfg(session_entry_start="10:00", session_entry_end="15:15")
    ctx = _run(df, cfg, bars=(7,))  # bar 7 = 09:29 IST
    assert not ctx.short_entry.any()
