"""Unit tests for the bar-close backtest engine (exit logic and P&L)."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from trading_engine.execution.backtester import (
    BacktestService,
    _build_eod_exit_mask,
    _crossed_above,
    _crossed_below,
    _resolve_same_bar_sl_tp,
    apply_slippage,
)
from trading_engine.models import BacktestConfig, Trade, TradeType
from trading_engine.strategies.ema import EMAStrategy


def _config(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02", **overrides
    )


def test_crossed_levels_tolerance() -> None:
    assert _crossed_below(99.95, 100.0, tol=0.05)  # within tolerance
    assert not _crossed_below(100.10, 100.0, tol=0.05)
    assert _crossed_above(100.05, 100.0, tol=0.05)
    assert not _crossed_above(99.90, 100.0, tol=0.05)
    assert not _crossed_below(None, 100.0, 0.05)


def test_same_bar_resolution_modes() -> None:
    assert _resolve_same_bar_sl_tp(True, True, "most_conservative", None, 90, 110) == (True, False)
    assert _resolve_same_bar_sl_tp(True, True, "optimistic", None, 90, 110) == (False, True)
    assert _resolve_same_bar_sl_tp(True, True, "split", None, 90, 110) == (True, True)
    assert _resolve_same_bar_sl_tp(True, False, "optimistic", None, 90, 110) == (True, False)


def test_slippage_direction() -> None:
    assert apply_slippage(100.0, "buy", 1, 0.001) == pytest.approx(100.1)
    assert apply_slippage(100.0, "sell", 1, 0.001) == pytest.approx(99.9)
    assert apply_slippage(100.0, "buy", 1, 0.0) == 100.0


def test_eod_exit_mask_bar_close() -> None:
    dts = [
        pd.Timestamp("2026-01-05 09:15:00", tz="Asia/Kolkata"),
        pd.Timestamp("2026-01-05 09:16:00", tz="Asia/Kolkata"),
        pd.Timestamp("2026-01-06 09:15:00", tz="Asia/Kolkata"),
    ]
    mask = _build_eod_exit_mask(
        dts, len(dts), "bar_close", 0, 1, "09:15", "15:30", None
    )
    assert list(mask) == [False, True, True]  # last bar of each session + end


def test_denan_sl_tp_widens_tight_stop() -> None:
    service = BacktestService(EMAStrategy())
    sl, tgt = service._denan_sl_tp(100.1, 110.0, 100.0, 1, _config())
    assert sl == pytest.approx(95.0)  # widened to >= 5 pt distance


def test_denan_sl_tp_nan_fallback() -> None:
    service = BacktestService(EMAStrategy())
    sl, tgt = service._denan_sl_tp(float("nan"), float("nan"), 100.0, 1, _config())
    # Fallback SL is 1% below entry, then widened to the 5-point minimum.
    assert sl == pytest.approx(95.0)
    assert tgt == pytest.approx(102.0)  # 2% above entry


def test_partial_levels_build() -> None:
    service = BacktestService(EMAStrategy())
    cfg = _config(partial_exits={
        "enabled": True,
        "levels": [
            {"fraction": 0.5, "multiplier": 1.0},
            {"fraction": 0.5, "multiplier": 2.0},
        ],
    })
    trade = Trade(
        entry_time=datetime(2026, 1, 5, 9, 15),
        entry_price=100.0,
        quantity=10,
        trade_type=TradeType.BUY,
        stop_loss=90.0,
        target=110.0,
    )
    service._build_partial_levels(trade, cfg)
    assert len(trade.targets) == 2
    assert trade.targets[0]["price"] == pytest.approx(110.0)
    assert trade.targets[1]["price"] == pytest.approx(120.0)
    assert trade.target == pytest.approx(110.0)  # first level becomes target


def test_close_open_trade_books_costs() -> None:
    service = BacktestService(EMAStrategy())
    cfg = _config(transaction_cost_pct=0.0, transaction_cost_fixed=0.0)
    trade = Trade(
        entry_time=datetime(2026, 1, 5, 9, 15),
        entry_price=100.0,
        quantity=1,
        trade_type=TradeType.BUY,
        stop_loss=95.0,
        target=110.0,
    )
    service._close_open_trade(trade, datetime(2026, 1, 5, 10, 0), 110.0, "Target", cfg)
    assert trade.exit_price == 110.0
    assert trade.pnl == pytest.approx(10.0)
    assert trade.validate_quantity_reconciliation()


def test_loss_lock_logic() -> None:
    service = BacktestService(EMAStrategy())
    cfg = _config(max_same_direction_losses=2, direction_lock_minutes=60)
    t1 = Trade(
        entry_time=datetime(2026, 1, 5, 9, 15), entry_price=100.0, quantity=1,
        trade_type=TradeType.BUY, stop_loss=95.0, target=110.0,
    )
    service._close_open_trade(t1, datetime(2026, 1, 5, 9, 30), 95.0, "Stop loss", cfg)
    t2 = Trade(
        entry_time=datetime(2026, 1, 5, 9, 40), entry_price=100.0, quantity=1,
        trade_type=TradeType.BUY, stop_loss=95.0, target=110.0,
    )
    service._close_open_trade(t2, datetime(2026, 1, 5, 9, 45), 95.0, "Stop loss", cfg)
    assert service._direction_loss_lock_active(
        [t1, t2], TradeType.BUY, datetime(2026, 1, 5, 9, 50), cfg
    )
    assert not service._direction_loss_lock_active(
        [t1, t2], TradeType.BUY, datetime(2026, 1, 5, 11, 0), cfg
    )
    assert not service._direction_loss_lock_active(
        [t1, t2], TradeType.SELL, datetime(2026, 1, 5, 9, 50), cfg
    )


def test_empty_data_refused() -> None:
    service = BacktestService(EMAStrategy())
    with pytest.raises(ValueError, match="No data to backtest"):
        service.run(pd.DataFrame(), _config())


def test_signals_validated_before_run() -> None:
    service = BacktestService(EMAStrategy())
    # Fixed 14-bar ATR keeps the minimum bar requirement small for the test;
    # warn_only keeps the single partial day from being trimmed away.
    cfg = _config(
        atr_use_time_window=False,
        atr_period=14,
        partial_session_handling="warn_only",
        today_only=True,  # live mode: insufficient-trade warning, not error
    )
    n = 60
    closes = [100.0 + i * 0.1 for i in range(n)]
    data = pd.DataFrame({
        "datetime": pd.date_range(
            "2026-01-05 09:15:00", periods=n, freq="1min", tz="Asia/Kolkata"
        ),
        "open": closes,
        "high": [c + 0.5 for c in closes],
        "low": [c - 0.5 for c in closes],
        "close": closes,
        "volume": [1000] * n,
    })
    signals = EMAStrategy().generate_signals(data, cfg)
    trades, out_signals = service.run(data, cfg, signals=signals, signals_validated=True)
    assert isinstance(trades, list)
    assert out_signals is signals
