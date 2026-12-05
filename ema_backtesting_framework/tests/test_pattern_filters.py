import numpy as np
import pandas as pd

from src.models.backtest_config import BacktestConfig
from src.strategies.ema_strategy import EMAStrategy


def _make_accelerating_trend():
    """A trend that accelerates after a flat phase.

    The acceleration creates a run of ``Strong Trend`` (pattern-free) signals
    with a mix of small and large distances from the fast EMA.
    """
    closes = np.concatenate([
        np.linspace(100.0, 90.0, 30),
        np.linspace(90.0, 100.0, 30),
        np.linspace(100.0, 140.0, 20),
    ])
    times = pd.date_range(
        "2024-01-15 09:45", periods=len(closes), freq="1min", tz="Asia/Kolkata"
    )
    open_ = closes - 0.2
    return pd.DataFrame({
        "datetime": times,
        "open": open_,
        "high": closes + 0.5,
        "low": open_ - 0.5,
        "close": closes,
        "volume": 1000.0,
    })


def _make_fading_trend():
    """A climb that fades: the fast EMA slope periodically drops below the
    slow EMA slope while both stay positive (momentum losing its lead).

    Mirrors the 2026-11-30 replay losers: 13:32 fast 40.9 vs slow 54.1 and
    13:46 fast 31.6 vs slow 38.4, while every winner had fast > slow.
    """
    closes = np.concatenate([
        np.linspace(100.0, 130.0, 30),
        130.0 + 1.2 * np.sin(2 * np.pi * np.arange(15) / 4) + 0.05 * np.arange(15),
    ])
    times = pd.date_range(
        "2024-01-15 09:45", periods=len(closes), freq="1min", tz="Asia/Kolkata"
    )
    open_ = closes - 0.2
    return pd.DataFrame({
        "datetime": times,
        "open": open_,
        "high": closes + 0.5,
        "low": open_ - 0.5,
        "close": closes,
        "volume": 1000.0,
    })


def _make_config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2024-01-15",
        end_date="2024-01-15",
        timeframe="1min",
        ema_fast_period=5,
        ema_slow_period=13,
        atr_period=5,
        atr_use_time_window=False,
        min_slope_degrees=20,
        allow_pattern_free_entry=True,
        pattern_free_strength_mult=1.5,
        pattern_free_allowed_timeframes=["1min", "2min"],
        pattern_free_max_extension_atr=0.0,
        partial_session_handling="warn_only",
        warmup_enforcement_enabled=False,
        allow_long=True,
        allow_short=True,
    )
    values.update(overrides)
    return BacktestConfig(**values)


def _strong_trend_rows(out):
    return out[
        (out["pattern"] == "Strong Trend") & (out["signal"] != 0)
    ]


def test_pattern_free_timeframe_gate_blocks_disallowed_timeframe():
    data = _make_accelerating_trend()

    allowed = EMAStrategy().generate_signals(
        data, _make_config(pattern_free_allowed_timeframes=["1min"])
    )
    blocked = EMAStrategy().generate_signals(
        data, _make_config(pattern_free_allowed_timeframes=["2min"])
    )

    assert len(_strong_trend_rows(allowed)) > 0
    assert len(_strong_trend_rows(blocked)) == 0


def test_blocked_patterns_suppresses_strong_trend_case_insensitively():
    data = _make_accelerating_trend()

    baseline = EMAStrategy().generate_signals(data, _make_config())
    blocked = EMAStrategy().generate_signals(
        data, _make_config(blocked_patterns=["  strong trend  "])
    )

    baseline_rows = _strong_trend_rows(baseline)
    assert len(baseline_rows) > 0
    assert len(_strong_trend_rows(blocked)) == 0
    assert not blocked.loc[blocked["signal"] != 0, "pattern"].eq("Strong Trend").any()

    # The suppressed rows must not retain entry/SL/TP values that a downstream
    # consumer could mistake for a live signal.
    blocked_rows = blocked.loc[baseline_rows.index]
    assert blocked_rows["signal"].eq(0).all()
    assert blocked_rows[["entry_price", "stop_loss", "target"]].isna().all().all()


def test_pattern_free_extension_gate_skips_overextended_entries():
    data = _make_accelerating_trend()

    baseline = EMAStrategy().generate_signals(
        data, _make_config(pattern_free_max_extension_atr=0.0)
    )
    filtered = EMAStrategy().generate_signals(
        data, _make_config(pattern_free_max_extension_atr=1.5)
    )

    baseline_rows = _strong_trend_rows(baseline)
    filtered_rows = _strong_trend_rows(filtered)

    assert len(baseline_rows) > len(filtered_rows) > 0
    extension = (
        (filtered_rows["close"] - filtered_rows["ema_fast"]) / filtered_rows["atr"]
    )
    assert (extension <= 1.5 + 1e-9).all()


def test_pattern_free_momentum_lead_gate_blocks_fading_trend():
    data = _make_fading_trend()

    gated = EMAStrategy().generate_signals(data, _make_config())
    ungated = EMAStrategy().generate_signals(
        data, _make_config(pattern_free_momentum_lead=False)
    )

    gated_rows = _strong_trend_rows(gated)
    ungated_rows = _strong_trend_rows(ungated)

    # The fixture must actually produce a fading (fast slope < slow slope)
    # Strong Trend entry with the gate off, otherwise the test is vacuous.
    fading = ungated_rows[
        ungated_rows["ema_fast_slope_deg"] < ungated_rows["ema_slow_slope_deg"]
    ]
    assert len(fading) > 0

    # The gate removes exactly the fading entries and never lets one through.
    assert set(gated_rows.index) <= set(ungated_rows.index)
    assert (
        gated_rows["ema_fast_slope_deg"] >= gated_rows["ema_slow_slope_deg"]
    ).all()
    assert len(gated_rows) < len(ungated_rows)


def test_pattern_free_momentum_lead_ignored_in_legacy_mode():
    data = _make_fading_trend()

    legacy = EMAStrategy().generate_signals(
        data, _make_config(legacy_entry_mode=True)
    )
    rows = _strong_trend_rows(legacy)

    # Legacy entry emulation reproduces the original generator, which had no
    # momentum-lead gate: fading entries must still be admitted.
    assert (rows["ema_fast_slope_deg"] < rows["ema_slow_slope_deg"]).any()
