"""Unit tests for the domain models."""

from __future__ import annotations

from datetime import datetime

import pytest

from trading_engine.models import BacktestConfig, TimeFrame, Trade, TradeType


def test_timeframe_aliases() -> None:
    assert TimeFrame.from_user_input("1") is TimeFrame.M1
    assert TimeFrame.from_user_input("1min") is TimeFrame.M1
    assert TimeFrame.from_user_input("15") is TimeFrame.M15
    assert TimeFrame.from_user_input("60") is TimeFrame.H1
    assert TimeFrame.from_user_input("d") is TimeFrame.D1
    with pytest.raises(ValueError):
        TimeFrame.from_user_input("7min")


def test_optimizer_set_order() -> None:
    values = [tf.value for tf in TimeFrame.optimizer_set()]
    assert values == [
        "1min", "2min", "3min", "5min", "10min", "15min", "30min", "1h", "4h", "1d",
    ]


def test_backtest_config_defaults() -> None:
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02")
    assert cfg.ema_fast_period == 9
    assert cfg.ema_slow_period == 15
    assert cfg.min_slope_degrees == 30.0
    assert cfg.initial_capital == 100000.0
    assert cfg.live_feed_run_until == "market_close"


def test_trade_pnl_long() -> None:
    trade = Trade(
        entry_time=datetime(2026, 1, 1, 9, 15),
        entry_price=100.0,
        quantity=2,
        trade_type=TradeType.BUY,
        exit_time=datetime(2026, 1, 1, 9, 30),
        exit_price=105.0,
    )
    assert trade.is_open is False
    assert trade.pnl == pytest.approx(10.0)


def test_trade_pnl_short() -> None:
    trade = Trade(
        entry_time=datetime(2026, 1, 1, 9, 15),
        entry_price=105.0,
        quantity=2,
        trade_type=TradeType.SELL,
        exit_time=datetime(2026, 1, 1, 9, 30),
        exit_price=100.0,
    )
    assert trade.pnl == pytest.approx(10.0)


def test_trade_nan_stop_loss_rejected() -> None:
    with pytest.raises(ValueError):
        Trade(
            entry_time=datetime(2026, 1, 1, 9, 15),
            entry_price=100.0,
            quantity=1,
            stop_loss=float("nan"),
        )


def test_trade_quantity_reconciliation() -> None:
    trade = Trade(
        entry_time=datetime(2026, 1, 1, 9, 15),
        entry_price=100.0,
        quantity=3,
        trade_type=TradeType.BUY,
    )
    trade.close_partial(102.0, 1, datetime(2026, 1, 1, 9, 30), 1)
    assert trade.remaining_quantity == 2
    assert trade.validate_quantity_reconciliation() is False  # not fully exited
    trade.exit_price = 103.0
    assert trade.validate_quantity_reconciliation() is True


def test_trade_id_session_sequence() -> None:
    assert Trade.generate_trade_id("abcd", 7) == "abcd_0007"
    assert len(Trade.generate_trade_id()) == 12
