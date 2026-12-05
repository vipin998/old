import numpy as np
import pandas as pd

from src.models.backtest_config import BacktestConfig
from src.strategies.ema_strategy import EMAStrategy


def _make_trending_ohlcv():
    closes = np.concatenate([
        np.linspace(100.0, 90.0, 40),
        np.linspace(90.0, 130.0, 80),
    ])
    times = pd.date_range("2024-01-15 09:45", periods=len(closes), freq="1min",
                          tz="Asia/Kolkata")
    return pd.DataFrame({
        "datetime": times,
        "open": closes,
        "high": closes + 0.5,
        "low": closes - 0.5,
        "close": closes,
        "volume": 1000.0,
    })


def _make_config():
    return BacktestConfig(
        symbol="NIFTY",
        start_date="2024-01-15",
        end_date="2024-01-15",
        timeframe="1min",
        ema_fast_period=5,
        ema_slow_period=13,
        atr_period=5,
        atr_use_time_window=False,
        allow_crossover_entry=True,
        allow_long=True,
        allow_short=True,
        partial_session_handling="warn_only",
        warmup_enforcement_enabled=False,
    )


def _cross_masks(out):
    above = (out["ema_fast"] > out["ema_slow"]).astype(bool)
    below = (out["ema_fast"] < out["ema_slow"]).astype(bool)
    cross_up = above & ~above.shift(1, fill_value=False).astype(bool)
    cross_dn = below & ~below.shift(1, fill_value=False).astype(bool)
    return cross_up, cross_dn


def test_crossover_signal_fires_on_transition_bar():
    out = EMAStrategy().generate_signals(_make_trending_ohlcv(), _make_config())

    cross_up, _ = _cross_masks(out)
    labeled_up = out["pattern"].eq("EMA Crossover") & out["signal"].eq(1)

    assert cross_up.sum() == 1
    assert labeled_up.sum() == 1
    assert labeled_up[cross_up].all()


def test_crossover_label_does_not_persist_while_trend_continues():
    out = EMAStrategy().generate_signals(_make_trending_ohlcv(), _make_config())

    cross_up, cross_dn = _cross_masks(out)
    labeled_up = out["pattern"].eq("EMA Crossover") & out["signal"].eq(1)
    labeled_dn = out["pattern"].eq("EMA Crossover") & out["signal"].eq(-1)

    assert not (labeled_up & ~cross_up).any()
    assert not (labeled_dn & ~cross_dn).any()
