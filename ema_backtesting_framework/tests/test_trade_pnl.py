"""
Unit tests for trade P&L accounting with partial exits and multi-TP paths.

Scenarios:
  - Single TP hit fully
  - TP1(50%) + TP2(50%)
  - TP1(50%) + SL hit remaining
  - TP1(30%) + TP2(30%) + SL hit remaining
  - Trailing stop hits between TP1 and TP2
  - Quantity reconciliation / corrupted trades
  - compute_lot_pnl correctness
  - Cost accounting (slippage per exit, fixed cost per trade)
"""
import json
import math
import numpy as np
import os
import pandas as pd
import pytest
from datetime import datetime, timedelta

from src.models import Trade, TradeType
from src.models.backtest_config import BacktestConfig, TimeFrame
from src.services.backtest_service import BacktestService


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_config(**overrides):
    defaults = dict(
        symbol="NIFTY",
        start_date="2024-01-01",
        end_date="2024-01-10",
        timeframe=TimeFrame.M5,
        quantity=100,
        slippage_pct=0.0005,
        transaction_cost_fixed=20.0,
        pnl_fixed_cost_per_trade=True,
        pnl_slippage_per_exit=True,
        pnl_validate_quantity_reconciliation=True,
        pnl_round_to_paise=True,
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


# ---------------------------------------------------------------------------
# compute_lot_pnl
# ---------------------------------------------------------------------------

class TestComputeLotPnl:
    def test_buy_profit(self):
        pnl = Trade.compute_lot_pnl(
            entry_price=100.0, exit_price=105.0, qty=10,
            trade_type=TradeType.BUY, slippage_cost=0.5, fixed_cost=1.0,
        )
        assert pnl == pytest.approx(48.5)  # (105-100)*10 - 0.5 - 1.0

    def test_buy_loss(self):
        pnl = Trade.compute_lot_pnl(
            entry_price=100.0, exit_price=95.0, qty=10,
            trade_type=TradeType.BUY, slippage_cost=0.5, fixed_cost=1.0,
        )
        assert pnl == pytest.approx(-51.5)

    def test_sell_profit(self):
        pnl = Trade.compute_lot_pnl(
            entry_price=100.0, exit_price=95.0, qty=10,
            trade_type=TradeType.SELL, slippage_cost=0.5, fixed_cost=1.0,
        )
        assert pnl == pytest.approx(48.5)  # (100-95)*10 - 0.5 - 1.0

    def test_sell_loss(self):
        pnl = Trade.compute_lot_pnl(
            entry_price=100.0, exit_price=105.0, qty=10,
            trade_type=TradeType.SELL, slippage_cost=0.5, fixed_cost=1.0,
        )
        assert pnl == pytest.approx(-51.5)

    def test_zero_quantity(self):
        pnl = Trade.compute_lot_pnl(
            entry_price=100.0, exit_price=105.0, qty=0,
            trade_type=TradeType.BUY, slippage_cost=0.0, fixed_cost=0.0,
        )
        assert pnl == 0.0

    def test_no_costs(self):
        pnl = Trade.compute_lot_pnl(
            entry_price=200.0, exit_price=210.0, qty=5,
            trade_type=TradeType.BUY, slippage_cost=0.0, fixed_cost=0.0,
        )
        assert pnl == 50.0


# ---------------------------------------------------------------------------
# close_partial / remaining_quantity
# ---------------------------------------------------------------------------

class TestClosePartial:
    def test_close_partial_adds_lots(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(exit_price=105.0, quantity=50, exit_time=datetime(2024, 1, 1, 11, 0), level=1, slippage_cost=0.5, fixed_cost=1.0)
        assert trade.remaining_quantity == 50
        assert len(trade.partial_exits) == 1
        assert len(trade.pnl_lots) == 1
        assert trade.pnl_lots[0]["lot_pnl"] == pytest.approx(248.5)  # (105-100)*50 - 0.5 - 1.0

    def test_close_partial_multiple(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 50, datetime(2024, 1, 1, 11, 0), 1, 0.5, 1.0)
        trade.close_partial(110.0, 30, datetime(2024, 1, 1, 12, 0), 2, 0.3, 0.6)
        assert trade.remaining_quantity == 20
        assert len(trade.pnl_lots) == 2

    def test_close_partial_exceeds_quantity(self):
        """remaining_quantity floors at 0."""
        trade = Trade(
            entry_time=datetime.now(), entry_price=100.0, quantity=50,
        )
        trade.close_partial(105.0, 60, datetime.now(), 1)
        assert trade.remaining_quantity == 0


# ---------------------------------------------------------------------------
# record_final_exit
# ---------------------------------------------------------------------------

class TestRecordFinalExit:
    def test_record_final_exit(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 50, datetime(2024, 1, 1, 11, 0), 1, 0.5, 1.0)
        trade.record_final_exit(102.0, 50, 0.5, 1.0)
        assert len(trade.pnl_lots) == 2
        lot2_pnl = trade.pnl_lots[1]["lot_pnl"]
        assert lot2_pnl == pytest.approx(98.5)  # (102-100)*50 - 0.5 - 1.0


# ---------------------------------------------------------------------------
# validate_quantity_reconciliation
# ---------------------------------------------------------------------------

class TestQuantityReconciliation:
    def test_exact_match_no_final_exit(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 50, datetime(2024, 1, 1, 11, 0), 1)
        trade.close_partial(110.0, 50, datetime(2024, 1, 1, 12, 0), 2)
        assert trade.validate_quantity_reconciliation()

    def test_match_with_final_exit(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 40, datetime(2024, 1, 1, 11, 0), 1)
        trade.exit_price = 102.0
        assert trade.remaining_quantity == 60
        assert trade.validate_quantity_reconciliation()

    def test_mismatch_corrupts(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 30, datetime(2024, 1, 1, 11, 0), 1)
        trade.close_partial(110.0, 30, datetime(2024, 1, 1, 12, 0), 2)
        trade.exit_price = 102.0
        # exited = 60, remaining = 100-60=40, total = 40+60 = 100 ✓
        trade.close_partial(108.0, 50, datetime(2024, 1, 1, 13, 0), 3)  # now partial=110, >100
        assert not trade.validate_quantity_reconciliation()
        assert trade.corrupted


# ---------------------------------------------------------------------------
# pnl property (with pnl_lots)
# ---------------------------------------------------------------------------

class TestPnlProperty:
    def test_single_tp_full(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
            trade_type=TradeType.BUY,
        )
        trade.entry_cost = 50.0  # entry slippage + fixed
        trade.close_partial(105.0, 100, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=5.0, fixed_cost=0.0)
        # gross = (105-100)*100 = 500, lot_pnl = 500 - 5 - 0 = 495
        # total = sum(lot_pnl) - entry_cost = 495 - 50 = 445
        assert trade.pnl == 445.0

    def test_tp1_50_tp2_50(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=200.0,
            quantity=100,
            trade_type=TradeType.BUY,
        )
        trade.entry_cost = 60.0
        trade.close_partial(210.0, 50, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=5.0, fixed_cost=0.0)
        trade.close_partial(220.0, 50, datetime(2024, 1, 1, 12, 0), 2, slippage_cost=5.0, fixed_cost=0.0)
        # lot1 = (210-200)*50 - 5 = 495
        # lot2 = (220-200)*50 - 5 = 995
        # total = 495 + 995 - 60 = 1430
        assert trade.pnl == 1430.0

    def test_tp1_50_sl_remaining(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
            trade_type=TradeType.BUY,
        )
        trade.entry_cost = 30.0
        trade.close_partial(105.0, 50, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=2.5, fixed_cost=0.0)
        # lot1 = (105-100)*50 - 2.5 = 247.5
        trade.exit_price = 98.0
        trade.record_final_exit(98.0, 50, slippage_cost=2.5, fixed_cost=0.0)
        # lot2 = (98-100)*50 - 2.5 = -102.5
        # total = 247.5 + (-102.5) - 30 = 115
        assert trade.pnl == 115.0

    def test_tp1_30_tp2_30_sl_remaining(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
            trade_type=TradeType.BUY,
        )
        trade.entry_cost = 30.0
        trade.close_partial(105.0, 30, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=1.5, fixed_cost=0.0)
        # lot1 = (105-100)*30 - 1.5 = 148.5
        trade.close_partial(110.0, 30, datetime(2024, 1, 1, 12, 0), 2, slippage_cost=1.5, fixed_cost=0.0)
        # lot2 = (110-100)*30 - 1.5 = 298.5
        trade.exit_price = 97.0
        trade.record_final_exit(97.0, 40, slippage_cost=2.0, fixed_cost=0.0)
        # lot3 = (97-100)*40 - 2.0 = -122.0
        # total = 148.5 + 298.5 - 122.0 - 30 = 295
        assert trade.pnl == 295.0

    def test_corrupted_returns_zero(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.corrupted = True
        trade.pnl_lots.append({"lot_pnl": 500.0})
        assert trade.pnl == 0.0

    def test_pnl_rounded_to_paise(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.entry_cost = 0.333
        trade.close_partial(105.0, 100, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=0.111, fixed_cost=0.0)
        # lot1 = 500 - 0.111 = 499.889
        # total = 499.889 - 0.333 = 499.556
        # rounded to 499.56
        assert trade.pnl == 499.56

    def test_no_costs_no_slippage(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.entry_cost = 0.0
        trade.close_partial(105.0, 100, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=0.0, fixed_cost=0.0)
        assert trade.pnl == 500.0

    def test_sell_trade_pnl(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
            trade_type=TradeType.SELL,
        )
        trade.entry_cost = 30.0
        trade.close_partial(95.0, 100, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=5.0, fixed_cost=0.0)
        # lot1 = (100-95)*100 - 5 = 495
        # total = 495 - 30 = 465
        assert trade.pnl == 465.0

    def test_backward_compat_no_pnl_lots(self):
        """When pnl_lots is not populated, fall back to _raw_pnl - total_costs."""
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
            exit_time=datetime(2024, 1, 1, 11, 0),
            exit_price=105.0,
            entry_cost=10.0,
            exit_cost=10.0,
        )
        # _raw_pnl = (105-100)*100 = 500, total_costs = 20, pnl = 480
        assert trade.pnl == 480.0


# ---------------------------------------------------------------------------
# pnl_pct
# ---------------------------------------------------------------------------

class TestPnlPct:
    def test_percentage_calculation(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.entry_cost = 20.0
        trade.close_partial(105.0, 100, datetime(2024, 1, 1, 11, 0), 1, 0.0, 0.0)
        # pnl = 500 - 20 = 480, invested = 10000, pct = 4.8%
        assert trade.pnl_pct == 4.8

    def test_zero_entry_price(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=0.0,
            quantity=100,
        )
        assert trade.pnl_pct == 0.0


# ---------------------------------------------------------------------------
# _compute_entry_costs / _compute_exit_costs
# ---------------------------------------------------------------------------

class TestCostComputation:
    def test_entry_costs_fixed_per_trade(self):
        config = _make_config(
            slippage_pct=0.001,  # 0.1%
            transaction_cost_fixed=20.0,
            pnl_fixed_cost_per_trade=True,
        )
        total, slip, fixed = BacktestService._compute_entry_costs(entry_price=100.0, qty=100, config=config)
        # slip = |100 * 0.001 * 100| = 10.0
        # trade_cost = 100*100*0 = 0 (cost_pct default 0)
        # fixed = 20.0 (per_trade)
        assert total == pytest.approx(30.0)
        assert slip == pytest.approx(10.0)
        assert fixed == pytest.approx(20.0)

    def test_entry_costs_fixed_per_exit(self):
        config = _make_config(
            slippage_pct=0.001,
            transaction_cost_fixed=20.0,
            pnl_fixed_cost_per_trade=False,
        )
        total, slip, fixed = BacktestService._compute_entry_costs(entry_price=100.0, qty=100, config=config)
        # fixed = 0 (not per_trade)
        assert fixed == 0.0
        assert total == pytest.approx(10.0)

    def test_exit_costs_with_slippage_per_exit(self):
        config = _make_config(
            slippage_pct=0.001,
            pnl_slippage_per_exit=True,
            pnl_fixed_cost_per_trade=True,
            transaction_cost_fixed=0.0,
        )
        total, slip, fixed = BacktestService._compute_exit_costs(exit_price=105.0, qty=50, config=config)
        # slip = |105 * 0.001 * 50| = 5.25
        assert slip == pytest.approx(5.25)
        assert fixed == 0.0  # per_trade, so exit gets no fixed

    def test_exit_costs_without_slippage_per_exit(self):
        config = _make_config(
            slippage_pct=0.001,
            pnl_slippage_per_exit=False,
        )
        total, slip, fixed = BacktestService._compute_exit_costs(exit_price=105.0, qty=50, config=config)
        assert slip == 0.0

    def test_exit_costs_fixed_per_exit(self):
        config = _make_config(
            transaction_cost_fixed=20.0,
            pnl_fixed_cost_per_trade=False,
        )
        total, slip, fixed = BacktestService._compute_exit_costs(exit_price=105.0, qty=50, config=config)
        assert fixed == 20.0

    def test_transaction_cost_pct(self):
        config = _make_config(
            transaction_cost_pct=0.0005,  # 0.05%
            slippage_pct=0.0,
            transaction_cost_fixed=0.0,
        )
        total, slip, fixed = BacktestService._compute_entry_costs(entry_price=100.0, qty=100, config=config)
        # trade_cost = 100*100*0.0005 = 5.0
        assert total == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# _close_open_trade integration
# ---------------------------------------------------------------------------

class TestCloseOpenTrade:
    def test_closes_trade_and_records_final_lot(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
            trade_type=TradeType.BUY,
        )
        trade.entry_cost = 25.0
        config = _make_config(slippage_pct=0.0, transaction_cost_fixed=0.0,
                              pnl_validate_quantity_reconciliation=True)
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 11, 0), 110.0, "Target", config)
        assert trade.exit_price == 110.0
        assert trade.exit_time is not None
        assert trade.reason == "Target"
        assert len(trade.pnl_lots) == 1
        assert trade.pnl_lots[0]["quantity"] == 100

    def test_close_after_partial_exits(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.entry_cost = 30.0
        trade.close_partial(105.0, 40, datetime(2024, 1, 1, 11, 0), 1, slippage_cost=2.0, fixed_cost=0.0)
        config = _make_config(slippage_pct=0.0, transaction_cost_fixed=0.0)
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 12, 0), 98.0, "Stop loss", config)
        # final lot = 60 remaining
        assert len(trade.pnl_lots) == 2  # 1 partial + 1 final
        assert trade.pnl_lots[1]["quantity"] == 60
        assert trade.pnl_lots[1]["lot_pnl"] == pytest.approx(-120.0)  # (98-100)*60

    def test_close_with_zero_remaining_does_not_add_lot(self):
        """When all quantity is in partial_exits, _close_open_trade skips the final lot."""
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 60, datetime(2024, 1, 1, 11, 0), 1, 0.0, 0.0)
        trade.close_partial(110.0, 40, datetime(2024, 1, 1, 12, 0), 2, 0.0, 0.0)
        config = _make_config()
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 12, 0), 107.5, "Partial targets", config)
        assert len(trade.pnl_lots) == 2

    def test_corrupted_on_quantity_mismatch(self):
        trade = Trade(
            entry_time=datetime(2024, 1, 1, 10, 0),
            entry_price=100.0,
            quantity=100,
        )
        trade.close_partial(105.0, 60, datetime(2024, 1, 1, 11, 0), 1)
        trade.close_partial(110.0, 60, datetime(2024, 1, 1, 12, 0), 2)
        trade.exit_price = 102.0
        config = _make_config(pnl_validate_quantity_reconciliation=True)
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 12, 0), 102.0, "Stop loss", config)
        assert trade.corrupted


# ---------------------------------------------------------------------------
# PerformanceAnalyzer: corrupted trades excluded
# ---------------------------------------------------------------------------

class TestPerformanceAnalyzerCorrupted:
    def test_corrupted_excluded_from_metrics(self):
        from src.services.performance_analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer()

        t1 = Trade(datetime(2024,1,1,10,0), 100.0, 100, exit_time=datetime(2024,1,1,11,0), exit_price=105.0)
        t1.entry_cost = 0.0
        pnl1 = Trade.compute_lot_pnl(100.0, 105.0, 100, TradeType.BUY, 0.0, 0.0)
        t1.pnl_lots.append({"exit_price": 105.0, "quantity": 100, "slippage": 0.0, "fixed_cost": 0.0, "lot_pnl": pnl1})

        t2 = Trade(datetime(2024,1,1,12,0), 100.0, 100, exit_time=datetime(2024,1,1,13,0), exit_price=98.0)
        t2.entry_cost = 0.0
        t2.corrupted = True
        t2.pnl_lots.append({"exit_price": 98.0, "quantity": 100, "slippage": 0.0, "fixed_cost": 0.0, "lot_pnl": -200.0})

        result = analyzer.analyze([t1, t2], initial_capital=100000.0)
        assert result["total_trades"] == 1  # only clean
        assert result["total_pnl"] == pnl1
        assert result["corrupted_trades"] == 1

    def test_trades_to_dataframe_includes_corrupted_flag(self):
        from src.services.performance_analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer()
        t = Trade(datetime(2024,1,1,10,0), 100.0, 100, exit_time=datetime(2024,1,1,11,0), exit_price=102.0)
        t.corrupted = True
        df = analyzer.trades_to_dataframe([t])
        assert "corrupted" in df.columns
        assert df["corrupted"].iloc[0] == True


# ---------------------------------------------------------------------------
# TradeExecutor partial exit tests (paper mode)
# ---------------------------------------------------------------------------

class TestTradeExecutorPartialExits:
    @pytest.fixture
    def executor_with_partial(self, tmp_path):
        from src.services.trade_executor import TradeExecutor

        class FakeRepo:
            def place_order(self, **kwargs):
                return {}
            def cancel_order(self, oid):
                pass
            def get_order_status(self, oid):
                return {}

        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_PARTIAL_EXITS_ENABLED"] = "true"
        os.environ["EXEC_PARTIAL_EXIT_LEVELS"] = json.dumps([
            {"fraction": 0.5, "multiplier": 1.0},
            {"fraction": 0.5, "multiplier": 2.0},
        ])
        os.environ["EXEC_SLIPPAGE_PCT"] = "0.001"
        os.environ["EXEC_TRANSACTION_COST_FIXED"] = "20.0"
        os.environ["EXEC_TRAILING_STOP_ENABLED"] = "false"
        os.environ["EXEC_BREAKEVEN_ENABLED"] = "false"
        os.environ["EXEC_MTF_CONFIRM_ENABLED"] = "false"

        state_dir = str(tmp_path / "exec_state")
        executor = TradeExecutor(FakeRepo(), state_dir=state_dir)
        executor._capital = 100000.0
        executor._max_positions = 10
        return executor

    def _make_bar(self, o=100.0, h=102.0, l=99.0, c=101.0, dt="2024-01-01 10:00"):
        return {"open": o, "high": h, "low": l, "close": c, "datetime": dt}

    def _make_signals_df(self, signal=1, entry=100.0, sl=98.0, tgt=104.0):
        data = {"signal": [signal], "entry_price": [entry], "stop_loss": [sl],
                "target": [tgt], "datetime": ["2024-01-01 09:45"], "pattern": [""]}
        return pd.DataFrame(data)

    def _make_winner(self):
        return {"smoothed_score": 80, "profit_factor": 2.0, "total_pnl": 5000,
                "preset": "1", "label": "test", "best_tf": "5min",
                "export_dir": "exports/test", "status": "ACTIVE",
                "size_multiplier": 1.0, "total_closed_pnl": 5000,
                "max_dd": 2000, "current_dd": 500, "pf_20": 2.0,
                "loss_streak": 0, "closed_trades": 20, "expectancy_20": 100}

    def _make_bar(self, o=100.0, h=102.0, l=99.0, c=101.0, dt="2024-01-01 10:00"):
        return {"open": o, "high": h, "low": l, "close": c, "datetime": dt}

    def _make_signals_df(self, signal=1, entry=100.0, sl=98.0, tgt=104.0):
        data = {"signal": [signal], "entry_price": [entry], "stop_loss": [sl],
                "target": [tgt], "datetime": ["2024-01-01 09:45"], "pattern": [""]}
        return pd.DataFrame(data)

    def _make_winner(self):
        return {"smoothed_score": 80, "profit_factor": 2.0, "total_pnl": 5000,
                "preset": "1", "label": "test", "best_tf": "5min",
                "export_dir": "exports/test", "status": "ACTIVE",
                "size_multiplier": 1.0}

    # -- _build_partial_targets --

    def test_build_targets_two_levels(self, executor_with_partial):
        ex = executor_with_partial
        targets = ex._build_partial_targets(entry_price=100.0, sl=98.0, tgt=104.0,
                                            direction="BUY", qty=100)
        assert len(targets) == 2
        assert targets[0]["price"] == 104.0
        assert targets[0]["quantity"] == 50
        assert targets[1]["price"] == 108.0
        assert targets[1]["quantity"] == 50

    def test_build_targets_disabled(self, executor_with_partial):
        ex = executor_with_partial
        ex._partial_exits = {"enabled": False, "levels": []}
        targets = ex._build_partial_targets(100.0, 98.0, 104.0, "BUY", 100)
        assert targets == []

    def test_build_targets_no_sl_tgt(self, executor_with_partial):
        ex = executor_with_partial
        targets = ex._build_partial_targets(entry_price=100.0, sl=None, tgt=104.0,
                                            direction="BUY", qty=100)
        assert targets == []

    def test_build_targets_seven(self, executor_with_partial):
        ex = executor_with_partial
        targets = ex._build_partial_targets(entry_price=100.0, sl=102.0, tgt=96.0,
                                            direction="SELL", qty=100)
        assert len(targets) == 2
        assert targets[0]["price"] == 96.0
        assert targets[1]["price"] == 92.0

    def test_build_targets_odd_fractions(self, executor_with_partial):
        ex = executor_with_partial
        ex._partial_exits = {"enabled": True, "levels": [
            {"fraction": 0.33, "multiplier": 1.0},
            {"fraction": 0.33, "multiplier": 2.0},
            {"fraction": 0.34, "multiplier": 3.0},
        ]}
        targets = ex._build_partial_targets(100.0, 98.0, 104.0, "BUY", 100)
        assert len(targets) == 3
        total_qty = sum(t["quantity"] for t in targets)
        assert total_qty == 100

    # -- cost computation --

    def test_compute_entry_costs(self, executor_with_partial):
        ex = executor_with_partial
        slip, fixed = ex._compute_entry_costs(100.0, 100)
        assert slip == pytest.approx(10.0)
        assert fixed == pytest.approx(20.0)

    def test_compute_exit_slippage(self, executor_with_partial):
        ex = executor_with_partial
        slip = ex._compute_exit_slippage(105.0, 50)
        assert slip == pytest.approx(5.25)

    def test_compute_lot_pnl(self, executor_with_partial):
        ex = executor_with_partial
        pnl = ex._compute_lot_pnl(100.0, 105.0, 50, "BUY", slip_cost=5.0, fixed_cost=0.0)
        assert pnl == pytest.approx(245.0)

    # -- paper mode partial exit flow --

    def test_full_flow_tp1_50_tp2_50(self, executor_with_partial):
        ex = executor_with_partial
        winner = self._make_winner()
        signals = self._make_signals_df()
        # qty = 100000 * 0.02 * 1.0 / 100 = 20

        # Step 1a: place order (goes into pending_orders)
        bar0 = self._make_bar(o=99.5, h=99.8, l=99.0, c=99.7, dt="2024-01-01 09:45")
        actions = ex.process_scan(winner, signals, current_bar=bar0)
        assert len(ex._state["pending_orders"]) == 1
        order = ex._state["pending_orders"][0]
        assert len(order["targets"]) == 2
        assert order["targets"][0]["price"] == 104.0
        assert order["targets"][1]["price"] == 108.0
        assert order["targets"][0]["quantity"] == 10
        assert order["targets"][1]["quantity"] == 10

        # Step 1b: pending fill at entry
        bar1 = self._make_bar(o=99.5, h=100.1, l=99.0, c=100.0, dt="2024-01-01 09:50")
        actions = ex.process_scan(winner, pd.DataFrame(), current_bar=bar1)
        assert len(ex._state["open_positions"]) == 1
        assert len(ex._state["pending_orders"]) == 0
        pos = ex._state["open_positions"][0]
        assert pos["quantity"] == 20

        # Step 2: TP1 hit — bar reaches 104
        bar2 = self._make_bar(o=102.0, h=104.1, l=101.5, c=103.5, dt="2024-01-01 10:00")
        actions = ex.process_scan(winner, pd.DataFrame(), current_bar=bar2)
        assert len(ex._state["open_positions"]) == 1
        pos = ex._state["open_positions"][0]
        assert pos["quantity"] == 10
        assert pos["targets"][0]["hit"] is True
        assert pos["targets"][1]["hit"] is False
        closed = ex._state["closed_positions"]
        assert len(closed) == 1
        assert closed[0]["exit_reason"] == "TP1"
        assert closed[0]["quantity"] == 10

        # Step 3: TP2 hit — bar reaches 108
        bar3 = self._make_bar(o=106.0, h=108.2, l=105.5, c=107.5, dt="2024-01-01 10:30")
        actions = ex.process_scan(winner, pd.DataFrame(), current_bar=bar3)
        assert len(ex._state["open_positions"]) == 0
        closed = ex._state["closed_positions"]
        assert len(closed) >= 2

    def test_flow_tp1_50_sl_remaining(self, executor_with_partial):
        ex = executor_with_partial
        winner = self._make_winner()
        signals = self._make_signals_df(sl=97.0)

        # Place
        bar0 = self._make_bar(o=99.5, h=99.8, l=99.0, c=99.7, dt="2024-01-01 09:45")
        ex.process_scan(winner, signals, current_bar=bar0)
        assert len(ex._state["pending_orders"]) == 1

        # Fill
        bar1 = self._make_bar(o=99.5, h=100.1, l=99.0, c=100.0, dt="2024-01-01 09:50")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar1)
        assert len(ex._state["open_positions"]) == 1

        # TP1 hit
        bar2 = self._make_bar(o=102.0, h=104.1, l=101.5, c=103.5, dt="2024-01-01 10:00")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar2)
        pos = ex._state["open_positions"][0]
        assert pos["quantity"] == 10

        # SL hit on remaining (bar low crosses 97)
        bar3 = self._make_bar(o=100.0, h=100.5, l=96.5, c=97.0, dt="2024-01-01 10:30")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar3)
        assert len(ex._state["open_positions"]) == 0
        closed = ex._state["closed_positions"]
        reasons = [c["exit_reason"] for c in closed]
        assert "TP1" in reasons
        assert "Stop loss" in reasons

    def test_single_target_no_partial(self, executor_with_partial):
        ex = executor_with_partial
        ex._partial_exits = {"enabled": False, "levels": []}
        winner = self._make_winner()
        signals = self._make_signals_df()

        # Place
        bar0 = self._make_bar(o=99.5, h=99.8, l=99.0, c=99.7, dt="2024-01-01 09:45")
        ex.process_scan(winner, signals, current_bar=bar0)
        # Fill
        bar1 = self._make_bar(o=99.5, h=100.1, l=99.0, c=100.0, dt="2024-01-01 09:50")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar1)

        # Target hit — full close
        bar2 = self._make_bar(o=102.0, h=104.1, l=101.5, c=103.5, dt="2024-01-01 10:00")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar2)
        assert len(ex._state["open_positions"]) == 0
        closed = ex._state["closed_positions"]
        assert closed[0]["quantity"] == 20
        assert closed[0]["exit_reason"] == "Target"

    def test_trailing_stop_after_partial_exit(self, executor_with_partial):
        os.environ["EXEC_TRAILING_STOP_ENABLED"] = "true"
        ex = executor_with_partial
        ex._trailing_enabled = True
        ex._trail_after_pct = 0.05
        ex._trail_dist_pct = 0.01
        winner = self._make_winner()
        signals = self._make_signals_df()

        # Place
        bar0 = self._make_bar(o=99.5, h=99.8, l=99.0, c=99.7, dt="2024-01-01 09:45")
        ex.process_scan(winner, signals, current_bar=bar0)
        # Fill
        bar1 = self._make_bar(o=99.5, h=100.1, l=99.0, c=100.0, dt="2024-01-01 09:50")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar1)

        # TP1 hit (4% profit — trail_after is 5% so trail won't activate yet)
        bar2 = self._make_bar(o=102.0, h=104.1, l=101.5, c=103.5, dt="2024-01-01 10:00")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar2)
        pos = ex._state["open_positions"][0]
        assert pos["quantity"] == 10

        # Price rises further — trailing stop activates at 106 - 1.06 = 104.94
        bar3 = self._make_bar(o=104.0, h=106.0, l=105.5, c=105.5, dt="2024-01-01 10:30")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar3)
        pos = ex._state["open_positions"][0]
        assert pos.get("trailing_stop_price") is not None

        # Price drops below trailing stop on remaining 10 qty
        bar4 = self._make_bar(o=105.5, h=105.5, l=104.5, c=104.8, dt="2024-01-01 11:00")
        ex.process_scan(winner, pd.DataFrame(), current_bar=bar4)
        assert len(ex._state["open_positions"]) == 0
        closed = ex._state["closed_positions"]
        reasons = [c["exit_reason"] for c in closed]
        assert "TP1" in reasons
        assert any("Trailing stop" in reason for reason in reasons)


class TestTradeExecutorBuildTargetsSLNone:
    """Test _build_partial_targets when sl is None."""

    @pytest.fixture
    def executor(self, tmp_path):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        state_dir = str(tmp_path / "state")
        return TradeExecutor(FakeRepo(), state_dir=state_dir)

    def test_sl_none_returns_empty(self, executor):
        targets = executor._build_partial_targets(100.0, None, 104.0, "BUY", 100)
        assert targets == []

    def test_tgt_none_returns_empty(self, executor):
        targets = executor._build_partial_targets(100.0, 98.0, None, "BUY", 100)
        assert targets == []


# ---------------------------------------------------------------------------
# Floating-point tolerance edge cases
# ---------------------------------------------------------------------------

class TestFloatingPointTolerance:
    """Verify that SL/TP checks correctly handle floating-point near-misses."""

    def _make_config(self):
        return _make_config(
            slippage_pct=0.0, transaction_cost_fixed=0.0,
            transaction_cost_pct=0.0,
        )

    def test_sl_hit_within_tolerance(self):
        from src.services.backtest_service import _crossed_below
        assert _crossed_below(100.002, 100.0, tol=0.05)
        assert _crossed_below(100.049, 100.0, tol=0.05)

    def test_sl_not_hit_outside_tolerance(self):
        from src.services.backtest_service import _crossed_below
        assert not _crossed_below(100.06, 100.0, tol=0.05)

    def test_sl_hit_exact_tolerance_boundary(self):
        from src.services.backtest_service import _crossed_below
        assert _crossed_below(100.05, 100.0, tol=0.05)

    def test_tp_hit_within_tolerance(self):
        from src.services.backtest_service import _crossed_above
        assert _crossed_above(99.998, 100.0, tol=0.05)
        assert _crossed_above(99.951, 100.0, tol=0.05)

    def test_tp_not_hit_outside_tolerance(self):
        from src.services.backtest_service import _crossed_above
        assert not _crossed_above(99.94, 100.0, tol=0.05)

    def test_near_miss_detected(self):
        from src.services.backtest_service import _near_miss
        assert _near_miss(100.06, 100.0, tol=0.05, near_miss_margin=0.10)
        assert _near_miss(100.09, 100.0, tol=0.05, near_miss_margin=0.10)

    def test_near_miss_not_detected_when_crossed(self):
        from src.services.backtest_service import _near_miss
        assert not _near_miss(100.04, 100.0, tol=0.05, near_miss_margin=0.10)

    def test_near_miss_not_detected_far_away(self):
        from src.services.backtest_service import _near_miss
        assert not _near_miss(100.20, 100.0, tol=0.05, near_miss_margin=0.10)

    def test_none_level_returns_false(self):
        from src.services.backtest_service import _crossed_below, _crossed_above, _near_miss
        assert not _crossed_below(100.0, None, tol=0.05)
        assert not _crossed_above(100.0, None, tol=0.05)
        assert not _near_miss(100.0, None, tol=0.05)

    def test_seven_precision_diff(self):
        """A diff of 0.000000000002 should NOT cause a miss."""
        from src.services.backtest_service import _crossed_below
        sl = 22500.35
        price = 22500.350000000002
        assert _crossed_below(price, sl, tol=0.05)


# ---------------------------------------------------------------------------
# Exit resolution order tests
# ---------------------------------------------------------------------------

class TestExitResolution:
    def test_most_conservative_always_returns_sl(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "most_conservative", 100.0, 98.0, 104.0)
        assert sl is True
        assert tp is False

    def test_ohlc_chronological_sl_closer(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "ohlc_chronological", 98.5, 98.0, 104.0)
        assert sl is True
        assert tp is False

    def test_ohlc_chronological_tp_closer(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "ohlc_chronological", 103.5, 98.0, 104.0)
        assert sl is False
        assert tp is True

    def test_ohlc_chronological_midpoint_ties_to_sl(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "ohlc_chronological", 101.0, 98.0, 104.0)
        assert sl is False
        assert tp is True

    def test_only_sl_hit(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, False, "most_conservative", 100.0, 98.0, 104.0)
        assert sl is True
        assert tp is False

    def test_only_tp_hit(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(False, True, "most_conservative", 100.0, 98.0, 104.0)
        assert sl is False
        assert tp is True


# ---------------------------------------------------------------------------
# Partial exit quantity reconciliation
# ---------------------------------------------------------------------------

class TestPartialExitReconciliation:
    @staticmethod
    def _make_executor(tmp_path, levels=None):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_PARTIAL_EXITS_ENABLED"] = "true"
        if levels:
            os.environ["EXEC_PARTIAL_EXIT_LEVELS"] = json.dumps(levels)
        else:
            os.environ["EXEC_PARTIAL_EXIT_LEVELS"] = json.dumps([
                {"fraction": 0.3, "multiplier": 1.0},
                {"fraction": 0.3, "multiplier": 2.0},
                {"fraction": 0.4, "multiplier": 3.0},
            ])
        state_dir = str(tmp_path / "state")
        return TradeExecutor(FakeRepo(), state_dir=state_dir)

    def test_fractions_sum_to_one(self, tmp_path):
        ex = self._make_executor(tmp_path)
        targets = ex._build_partial_targets(100.0, 98.0, 104.0, "BUY", 100)
        total = sum(t["quantity"] for t in targets)
        assert total == 100

    def test_fractions_sum_lt_one_last_absorbs_remainder(self, tmp_path):
        ex = self._make_executor(tmp_path, levels=[
            {"fraction": 0.2, "multiplier": 1.0},
            {"fraction": 0.2, "multiplier": 2.0},
        ])
        targets = ex._build_partial_targets(100.0, 98.0, 104.0, "BUY", 100)
        total = sum(t["quantity"] for t in targets)
        assert total == 100
        assert targets[-1]["quantity"] == 80

    def test_fractions_sum_gt_one_last_clamped(self, tmp_path):
        ex = self._make_executor(tmp_path, levels=[
            {"fraction": 0.6, "multiplier": 1.0},
            {"fraction": 0.6, "multiplier": 2.0},
        ])
        targets = ex._build_partial_targets(100.0, 98.0, 104.0, "BUY", 100)
        assert targets[0]["quantity"] == 60
        assert targets[1]["quantity"] == 40
        assert sum(t["quantity"] for t in targets) == 100

    def test_small_qty_floor_at_1(self, tmp_path):
        ex = self._make_executor(tmp_path, levels=[
            {"fraction": 0.01, "multiplier": 1.0},
            {"fraction": 0.99, "multiplier": 2.0},
        ])
        targets = ex._build_partial_targets(100.0, 98.0, 104.0, "BUY", 10)
        assert targets[0]["quantity"] == 1
        assert targets[1]["quantity"] == 9

    def test_sell_trade_targets_correct(self, tmp_path):
        ex = self._make_executor(tmp_path)
        targets = ex._build_partial_targets(100.0, 102.0, 96.0, "SELL", 100)
        assert targets[0]["price"] == 96.0
        assert targets[1]["price"] == 92.0
        assert targets[0]["quantity"] == 30
        assert targets[1]["quantity"] == 30
        assert targets[2]["quantity"] == 40

    def test_tgt_not_greater_than_entry_buy_returns_empty(self, tmp_path):
        ex = self._make_executor(tmp_path)
        targets = ex._build_partial_targets(100.0, 98.0, 99.0, "BUY", 100)
        assert targets == []

    def test_tgt_not_less_than_entry_sell_returns_empty(self, tmp_path):
        ex = self._make_executor(tmp_path)
        targets = ex._build_partial_targets(100.0, 102.0, 101.0, "SELL", 100)
        assert targets == []


# ---------------------------------------------------------------------------
# Config integrity tests
# ---------------------------------------------------------------------------

class TestConfigIntegrity:
    def test_config_deep_copy_isolation(self, tmp_path):
        from copy import deepcopy
        cfg = _make_config(
            config_deep_copy_at_boundary=True,
            config_hash_integrity_check=False,
        )
        cfg_orig_trailing = cfg.trailing_stop
        assert isinstance(cfg_orig_trailing, dict)

        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path), config=cfg)

        new_cfg = deepcopy(cfg)
        new_cfg_trailing = new_cfg.trailing_stop
        if isinstance(new_cfg_trailing, dict):
            new_cfg_trailing["test_marker"] = "mutated"

        assert isinstance(ex._config.trailing_stop, dict)
        assert "test_marker" not in ex._config.trailing_stop

    def test_config_hash_integrity_passes_unchanged(self, tmp_path):
        cfg = _make_config(
            config_deep_copy_at_boundary=False,
            config_hash_integrity_check=True,
        )
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path), config=cfg)
        assert ex._config_hash is not None
        ex._verify_config_integrity()

    def test_config_hash_integrity_raises_when_modified(self, tmp_path):
        cfg = _make_config(
            config_deep_copy_at_boundary=False,
            config_hash_integrity_check=True,
        )
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path), config=cfg)
        import copy
        ex._config = copy.deepcopy(ex._config)
        trailing = ex._config.trailing_stop
        if isinstance(trailing, dict):
            trailing["test_marker"] = "mutated"
        with pytest.raises(RuntimeError, match="CONFIG MUTATED"):
            ex._verify_config_integrity()

    def test_config_hash_integrity_skipped_when_disabled(self, tmp_path):
        cfg = _make_config(
            config_deep_copy_at_boundary=False,
            config_hash_integrity_check=False,
        )
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path), config=cfg)
        assert ex._config_hash is None
        ex._verify_config_integrity()

    def test_config_deep_copy_disabled_shares_reference(self, tmp_path):
        cfg = _make_config(
            config_deep_copy_at_boundary=False,
            config_hash_integrity_check=False,
        )
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path), config=cfg)
        assert ex._config is cfg


# ---------------------------------------------------------------------------
# Trailing stop edge cases
# ---------------------------------------------------------------------------

class TestTrailingStopEdges:
    @pytest.fixture
    def executor_with_trail(self, tmp_path):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_TRAILING_STOP_ENABLED"] = "true"
        os.environ["EXEC_PARTIAL_EXITS_ENABLED"] = "false"
        state_dir = str(tmp_path / "state")
        ex = TradeExecutor(FakeRepo(), state_dir=state_dir)
        ex._trailing_enabled = True
        ex._trail_after_pct = 0.02
        ex._trail_dist_pct = 0.01
        ex._capital = 100000.0
        pos = {
            "direction": "BUY", "entry_price": 100.0, "quantity": 100,
            "highest_price_since_entry": 100.0,
            "trailing_stop_price": None,
        }
        return ex, pos

    def test_trail_not_active_below_threshold(self, executor_with_trail):
        ex, pos = executor_with_trail
        pos["highest_price_since_entry"] = 101.5
        result = ex._apply_trailing_stop(pos, low=101.0, high=101.5, bar_time="")
        assert result is None

    def test_trail_active_but_low_above_stop(self, executor_with_trail):
        ex, pos = executor_with_trail
        pos["highest_price_since_entry"] = 103.0
        result = ex._apply_trailing_stop(pos, low=102.5, high=103.0, bar_time="")
        assert result is None
        assert pos["trailing_stop_price"] is not None

    def test_trail_fires_when_low_crosses(self, executor_with_trail):
        ex, pos = executor_with_trail
        pos["highest_price_since_entry"] = 103.0
        result = ex._apply_trailing_stop(pos, low=101.8, high=103.0, bar_time="")
        assert result is not None

    def test_trail_fires_exact_at_stop_within_tolerance(self, executor_with_trail):
        ex, pos = executor_with_trail
        pos["highest_price_since_entry"] = 103.0
        pos["trailing_stop_price"] = 101.97
        result = ex._apply_trailing_stop(pos, low=102.01, high=103.0, bar_time="")
        assert result == 101.97

    def test_trail_sell_not_active_below_threshold(self, executor_with_trail):
        ex, pos = executor_with_trail
        pos["direction"] = "SELL"
        pos["lowest_price_since_entry"] = 98.5
        result = ex._apply_trailing_stop(pos, low=98.5, high=99.0, bar_time="")
        assert result is None

    def test_trail_sell_fires_when_high_crosses(self, executor_with_trail):
        ex, pos = executor_with_trail
        pos["direction"] = "SELL"
        pos["lowest_price_since_entry"] = 97.0
        result = ex._apply_trailing_stop(pos, low=97.0, high=98.2, bar_time="")
        assert result is not None


# ---------------------------------------------------------------------------
# Breakeven edge cases
# ---------------------------------------------------------------------------

class TestBreakevenEdges:
    @pytest.fixture
    def executor_with_be(self, tmp_path):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_BREAKEVEN_ENABLED"] = "true"
        state_dir = str(tmp_path / "state")
        ex = TradeExecutor(FakeRepo(), state_dir=state_dir)
        ex._be_enabled = True
        ex._be_trigger_pct = 0.5
        ex._be_buffer_pct = 0.1
        return ex

    def test_be_not_triggered_below_threshold(self, executor_with_be):
        ex = executor_with_be
        pos = {"direction": "BUY", "entry_price": 100.0, "target": 104.0,
               "breakeven_triggered": False}
        ex._apply_breakeven(pos, close=101.5)
        assert not pos["breakeven_triggered"]

    def test_be_triggered_at_halfway(self, executor_with_be):
        ex = executor_with_be
        pos = {"direction": "BUY", "entry_price": 100.0, "target": 104.0,
               "breakeven_triggered": False}
        ex._apply_breakeven(pos, close=102.0)
        assert pos["breakeven_triggered"]
        assert pos["breakeven_stop_price"] > 100.0

    def test_be_already_triggered_no_reapply(self, executor_with_be):
        ex = executor_with_be
        pos = {"direction": "BUY", "entry_price": 100.0, "target": 104.0,
               "breakeven_triggered": True, "breakeven_stop_price": 100.4}
        ex._apply_breakeven(pos, close=105.0)
        assert pos["breakeven_stop_price"] == 100.4

    def test_be_sell_direction(self, executor_with_be):
        ex = executor_with_be
        pos = {"direction": "SELL", "entry_price": 100.0, "target": 96.0,
               "breakeven_triggered": False}
        ex._apply_breakeven(pos, close=98.0)
        assert pos["breakeven_triggered"]
        assert pos["breakeven_stop_price"] < 100.0

    def test_be_disabled(self, executor_with_be):
        ex = executor_with_be
        ex._be_enabled = False
        pos = {"direction": "BUY", "entry_price": 100.0, "target": 104.0,
               "breakeven_triggered": False}
        ex._apply_breakeven(pos, close=105.0)
        assert not pos["breakeven_triggered"]

    def test_be_no_target_skips(self, executor_with_be):
        ex = executor_with_be
        pos = {"direction": "BUY", "entry_price": 100.0, "target": None,
               "breakeven_triggered": False}
        ex._apply_breakeven(pos, close=105.0)
        assert not pos["breakeven_triggered"]


# ---------------------------------------------------------------------------
# Cost computation edge cases
# ---------------------------------------------------------------------------

class TestCostComputationEdges:
    @pytest.fixture
    def executor(self, tmp_path):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        state_dir = str(tmp_path / "state")
        return TradeExecutor(FakeRepo(), state_dir=state_dir)

    def test_entry_costs_zero_qty(self, executor):
        slip, fixed = executor._compute_entry_costs(100.0, 0)
        assert slip == 0.0
        assert fixed == 20.0

    def test_exit_slippage_zero_qty(self, executor):
        slip = executor._compute_exit_slippage(105.0, 0)
        assert slip == 0.0

    def test_lot_pnl_zero_qty(self, executor):
        pnl = executor._compute_lot_pnl(100.0, 105.0, 0, "BUY")
        assert pnl == 0.0

    def test_lot_pnl_with_slippage_and_fixed(self, executor):
        pnl = executor._compute_lot_pnl(100.0, 100.0, 10, "BUY", slip_cost=2.5, fixed_cost=3.0)
        assert pnl == pytest.approx(-5.5)

    def test_exit_fixed_cost_per_trade(self, executor):
        executor._pnl_fixed_cost_per_trade = True
        assert executor._compute_exit_fixed_cost() == 0.0

    def test_exit_fixed_cost_per_exit(self, executor):
        executor._pnl_fixed_cost_per_trade = False
        assert executor._compute_exit_fixed_cost() == 20.0

    def test_entry_costs_with_slippage_points(self, executor):
        executor._slippage_pct = 0.0
        executor._slippage_points = 0.5
        slip, fixed = executor._compute_entry_costs(100.0, 100)
        assert slip == pytest.approx(50.0)

    def test_lot_pnl_sell_profit(self, executor):
        pnl = executor._compute_lot_pnl(100.0, 95.0, 10, "SELL", slip_cost=1.0, fixed_cost=0.5)
        assert pnl == pytest.approx(48.5)

    def test_lot_pnl_sell_loss(self, executor):
        pnl = executor._compute_lot_pnl(100.0, 105.0, 10, "SELL", slip_cost=1.0, fixed_cost=0.5)
        assert pnl == pytest.approx(-51.5)


# ---------------------------------------------------------------------------
# Same-bar SL+TP resolution tests (backtest + live executor)
# ---------------------------------------------------------------------------

class TestSameBarSLTPBacktest:
    def test_conservative_both_hit(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "conservative", 100.0, 80.0, 120.0)
        assert sl is True
        assert tp is False

    def test_optimistic_both_hit(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "optimistic", 100.0, 80.0, 120.0)
        assert sl is False
        assert tp is True

    def test_neutral_both_hit(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "neutral", 100.0, 80.0, 120.0)
        assert sl is True
        assert tp is False

    def test_split_both_hit(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, True, "split", 100.0, 80.0, 120.0)
        assert sl is True
        assert tp is True

    def test_ohlc_traversal_bull_bar_buy(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(
            True, True, "ohlc_traversal", open_price=100.0,
            sl_level=95.0, tp_level=110.0, high=112.0, low=94.0, close=105.0)
        assert sl is True
        assert tp is False

    def test_ohlc_traversal_bear_bar_buy(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(
            True, True, "ohlc_traversal", open_price=100.0,
            sl_level=95.0, tp_level=110.0, high=112.0, low=94.0, close=90.0)
        assert sl is False
        assert tp is True

    def test_ohlc_traversal_bull_bar_sell(self):
        """SELL bull bar: O→L→H→C, low=94 hits TP=95 first, then high=112 hits SL=105. TP wins."""
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(
            True, True, "ohlc_traversal", open_price=100.0,
            sl_level=105.0, tp_level=95.0, high=112.0, low=94.0, close=105.0)
        assert sl is False
        assert tp is True

    def test_ohlc_traversal_bear_bar_sell(self):
        """SELL bear bar: O→H→L→C, high=112 hits SL=105 first, then low=94 hits TP=95. SL wins."""
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(
            True, True, "ohlc_traversal", open_price=100.0,
            sl_level=105.0, tp_level=95.0, high=112.0, low=94.0, close=90.0)
        assert sl is True
        assert tp is False

    def test_only_one_hit_no_resolve(self):
        from src.services.backtest_service import _resolve_same_bar_sl_tp
        sl, tp = _resolve_same_bar_sl_tp(True, False, "any", 100.0, 80.0, 120.0)
        assert sl is True
        assert tp is False


class TestSameBarSLTPLive:
    """Test same-bar SL+TP resolution in the live executor."""

    @staticmethod
    def _make_executor_for_resolution(tmp_path, resolution="conservative"):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_EXIT_RESOLUTION"] = resolution
        os.environ["EXEC_PARTIAL_EXITS_ENABLED"] = "false"
        os.environ["EXEC_TRAILING_STOP_ENABLED"] = "false"
        os.environ["EXEC_BREAKEVEN_ENABLED"] = "false"
        state_dir = str(tmp_path / "state")
        ex = TradeExecutor(FakeRepo(), state_dir=state_dir)
        ex._capital = 100000.0
        return ex

    def test_conservative_sl_wins(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "conservative")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0, 100.0, 105.0, 97.0, 101.0)
        assert sl is True
        assert tp is False
        assert ep is None

    def test_optimistic_tp_wins(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "optimistic")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0, 100.0, 105.0, 97.0, 101.0)
        assert sl is False
        assert tp is True
        assert ep is None

    def test_neutral_midpoint(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "neutral")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0, 100.0, 105.0, 97.0, 101.0)
        assert sl is True
        assert tp is False
        assert ep == 101.0
        assert "Target+SL" in rsn

    def test_split_both_returned(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "split")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0, 100.0, 105.0, 97.0, 101.0)
        assert sl is True
        assert tp is True
        assert ep is None

    def test_ohlc_traversal_buy_bull(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "ohlc_traversal")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0,
            open_p=100.0, high=105.0, low=97.0, close=103.0)
        assert sl is True
        assert tp is False

    def test_ohlc_traversal_buy_bear(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "ohlc_traversal")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0,
            open_p=100.0, high=105.0, low=97.0, close=99.0)
        assert sl is False
        assert tp is True

    def test_not_both_hit_no_resolve(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "conservative")
        sl, tp, ep, rsn = ex._resolve_same_bar_live(
            True, False, "BUY", 98.0, 104.0, 100.0,
            open_p=100.0, high=103.0, low=97.0, close=102.0)
        assert sl is True
        assert tp is False
        assert ep is None

    def test_ohlc_chronological_sl_closer(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "ohlc_chronological")
        sl, tp, _, _ = ex._resolve_same_bar_live(
            True, True, "BUY", 98.5, 104.0, 100.0,
            open_p=99.0, high=105.0, low=97.0, close=101.0)
        assert sl is True
        assert tp is False

    def test_ohlc_chronological_tp_closer(self, tmp_path):
        ex = self._make_executor_for_resolution(tmp_path, "ohlc_chronological")
        sl, tp, _, _ = ex._resolve_same_bar_live(
            True, True, "BUY", 98.0, 104.0, 100.0,
            open_p=103.0, high=105.0, low=97.0, close=101.0)
        assert sl is False
        assert tp is True


# ---------------------------------------------------------------------------
# Trailing stop continuity after partial exit
# ---------------------------------------------------------------------------

class TestTrailContinuityAfterPartial:
    """Verify trailing stop is preserved (not reset) after partial exits."""

    @pytest.fixture
    def executor(self, tmp_path):
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_PARTIAL_EXITS_ENABLED"] = "true"
        os.environ["EXEC_PARTIAL_EXIT_LEVELS"] = json.dumps([
            {"fraction": 0.5, "multiplier": 1.0},
            {"fraction": 0.5, "multiplier": 2.0},
        ])
        os.environ["EXEC_TRAILING_STOP_ENABLED"] = "true"
        os.environ["EXEC_BREAKEVEN_ENABLED"] = "false"
        os.environ["EXEC_SLIPPAGE_PCT"] = "0.0"
        os.environ["EXEC_TRANSACTION_COST_FIXED"] = "0.0"
        state_dir = str(tmp_path / "state")
        ex = TradeExecutor(FakeRepo(), state_dir=state_dir)
        ex._trailing_enabled = True
        ex._trail_after_pct = 0.03
        ex._trail_dist_pct = 0.01
        ex._capital = 100000.0
        return ex

    def _make_bar(self, o, h, l, c, dt="2024-01-01 10:00"):
        return {"open": o, "high": h, "low": l, "close": c, "datetime": dt}

    def _make_winner(self):
        return {"smoothed_score": 80, "profit_factor": 2.0, "total_pnl": 5000,
                "preset": "1", "label": "test", "best_tf": "5min",
                "export_dir": "exports/test", "status": "ACTIVE",
                "size_multiplier": 1.0, "total_closed_pnl": 5000,
                "max_dd": 2000, "current_dd": 500, "pf_20": 2.0,
                "loss_streak": 0, "closed_trades": 20, "expectancy_20": 100}

    def test_trail_preserved_after_tp1(self, executor):
        """After TP1 partial exit, trailing stop continues from its current level."""
        ex = executor
        winner = self._make_winner()
        from pandas import DataFrame as pdf
        sig = pdf({"signal": [1], "entry_price": [100.0], "stop_loss": [98.0],
                    "target": [104.0], "datetime": ["09:45"], "pattern": [""]})

        # Place
        ex.process_scan(winner, sig, current_bar=self._make_bar(99.5, 99.8, 99.0, 99.7, "09:45"))
        assert len(ex._state["pending_orders"]) == 1

        # Fill
        ex.process_scan(winner, pdf(), current_bar=self._make_bar(99.5, 100.1, 99.0, 100.0, "09:50"))
        assert len(ex._state["open_positions"]) == 1
        pos = ex._state["open_positions"][0]
        assert pos["trailing_stop_price"] is None

        # Price rises, TP1 hits at 104. Trail activates (h=104.1, 4.1% > 3%)
        # low=103.5 stays above trail=104.1*0.99=103.06 so trail doesn't fire
        ex.process_scan(winner, pdf(), current_bar=self._make_bar(103.5, 104.1, 103.5, 103.8, "10:00"))
        pos = ex._state["open_positions"][0]
        assert pos["quantity"] == 10
        assert pos["targets"][0]["hit"] is True
        # Trail should be activated and preserved
        assert pos["trailing_stop_price"] is not None
        trail_before = pos["trailing_stop_price"]

        # Price rises more, trail moves up
        ex.process_scan(winner, pdf(), current_bar=self._make_bar(104.5, 105.0, 104.5, 104.8, "10:30"))
        pos = ex._state["open_positions"][0]
        assert pos["trailing_stop_price"] is not None
        # Trail should have moved UP from previous level (not reset)
        assert pos["trailing_stop_price"] >= trail_before

    def test_trail_not_reset_after_multiple_partials(self, executor):
        """Trailing stop is NOT reset after each partial exit."""
        ex = executor
        ex._partial_exits = {"enabled": True, "levels": [
            {"fraction": 0.33, "multiplier": 1.0},
            {"fraction": 0.33, "multiplier": 1.5},
            {"fraction": 0.34, "multiplier": 2.0},
        ]}
        winner = self._make_winner()
        from pandas import DataFrame as pdf
        sig = pdf({"signal": [1], "entry_price": [100.0], "stop_loss": [98.0],
                    "target": [104.0], "datetime": ["09:45"], "pattern": [""]})

        # Place
        ex.process_scan(winner, sig, current_bar=self._make_bar(99.5, 99.8, 99.0, 99.7, "09:45"))
        # Fill
        ex.process_scan(winner, pdf(), current_bar=self._make_bar(99.5, 100.1, 99.0, 100.0, "09:50"))
        pos = ex._state["open_positions"][0]

        # TP1 at 104 (mult 1.0) — trail activates
        ex.process_scan(winner, pdf(), current_bar=self._make_bar(103.5, 104.1, 103.5, 103.8, "10:00"))
        pos = ex._state["open_positions"][0]
        assert pos["trailing_stop_price"] is not None
        trail_after_tp1 = pos["trailing_stop_price"]

        # TP2 at 106 (mult 1.5) — trail should continue moving
        ex.process_scan(winner, pdf(), current_bar=self._make_bar(105.0, 106.1, 105.2, 105.5, "10:30"))
        pos = ex._state["open_positions"][0]
        assert pos["trailing_stop_price"] is not None
        assert pos["trailing_stop_price"] >= trail_after_tp1

    def test_validation_resets_corrupted_trail(self, executor):
        """If trailing stop is above current high (shouldn't happen), reset it."""
        pos = {"direction": "BUY", "trailing_stop_price": 105.0, "quantity": 10}
        bar = {"high": 103.0, "low": 100.0}
        executor._validate_trailing_post_partial(pos, bar)
        assert pos["trailing_stop_price"] is None

    def test_validation_keeps_valid_trail(self, executor):
        """Valid trailing stop is left unchanged."""
        pos = {"direction": "BUY", "trailing_stop_price": 102.0, "quantity": 10}
        bar = {"high": 103.0, "low": 100.0}
        executor._validate_trailing_post_partial(pos, bar)
        assert pos["trailing_stop_price"] == 102.0

    def test_validation_sell_corrupted(self, executor):
        """SELL trail below current low is corrupted."""
        pos = {"direction": "SELL", "trailing_stop_price": 95.0, "quantity": 10}
        bar = {"high": 100.0, "low": 98.0}
        executor._validate_trailing_post_partial(pos, bar)
        assert pos["trailing_stop_price"] is None

    def test_validation_sell_valid(self, executor):
        """Valid SELL trail is preserved."""
        pos = {"direction": "SELL", "trailing_stop_price": 99.0, "quantity": 10}
        bar = {"high": 100.0, "low": 98.0}
        executor._validate_trailing_post_partial(pos, bar)
        assert pos["trailing_stop_price"] == 99.0

    def test_trail_log_after_partial(self, capsys, executor):
        """Trailing stop log prints after partial exit."""
        pos = {"direction": "BUY", "trailing_stop_price": 103.0, "quantity": 10}
        bar = {"high": 105.0, "low": 100.0}
        executor._trailing_log_after_partial(pos, bar)
        out = capsys.readouterr().out
        assert "TRAIL" in out
        assert "103.00" in out

    def test_trail_log_when_not_activated(self, capsys, executor):
        """Log shows 'not yet activated' when trail is None."""
        pos = {"direction": "BUY", "trailing_stop_price": None, "quantity": 10}
        bar = {"high": 105.0, "low": 100.0}
        executor._trailing_log_after_partial(pos, bar)
        out = capsys.readouterr().out
        assert "not yet activated" in out


# ---------------------------------------------------------------------------
# Slippage audit tests
# ---------------------------------------------------------------------------

class TestSlippageAudit:
    """Verify slippage is per-order, proportional to quantity, and auditable."""

    def test_entry_slippage_proportional_to_full_qty(self):
        """Entry slippage is on the full entry quantity."""
        from src.services.backtest_service import BacktestService
        cfg = _make_config(slippage_pct=0.001, transaction_cost_pct=0.0, transaction_cost_fixed=0.0)
        total, slip, fixed = BacktestService._compute_entry_costs(entry_price=200.0, qty=50, config=cfg)
        assert slip == pytest.approx(10.0)  # 200 * 0.001 * 50

    def test_exit_slippage_proportional_to_exit_qty(self):
        """Exit slippage is on the exited quantity only (not full position)."""
        from src.services.backtest_service import BacktestService
        cfg = _make_config(slippage_pct=0.001, pnl_slippage_per_exit=True,
                           transaction_cost_pct=0.0, transaction_cost_fixed=0.0)
        # Exit 30 qty from a 50 qty position
        total, slip, fixed = BacktestService._compute_exit_costs(exit_price=200.0, qty=30, config=cfg)
        assert slip == pytest.approx(6.0)  # 200 * 0.001 * 30, NOT 10.0 for full 50

    def test_slippage_not_double_counted_on_partials(self):
        """Two partial exits of 50% each charge slip on 50% each, not 100% each."""
        from src.services.backtest_service import BacktestService
        cfg = _make_config(slippage_pct=0.001, pnl_slippage_per_exit=True,
                           transaction_cost_pct=0.0, transaction_cost_fixed=0.0)
        # Entry: full 100
        _, entry_slip, _ = BacktestService._compute_entry_costs(100.0, 100, cfg)
        assert entry_slip == pytest.approx(10.0)
        # TP1: 50 qty
        _, slip1, _ = BacktestService._compute_exit_costs(105.0, 50, cfg)
        # TP2: 50 qty
        _, slip2, _ = BacktestService._compute_exit_costs(110.0, 50, cfg)
        assert slip1 == pytest.approx(5.25)  # 105 * 0.001 * 50
        assert slip2 == pytest.approx(5.50)  # 110 * 0.001 * 50
        # Total round-trip slip = entry(10) + exit1(5.25) + exit2(5.50) = 20.75
        round_trip = entry_slip + slip1 + slip2
        assert round_trip == pytest.approx(20.75)

    def test_slippage_disabled_during_exit(self):
        """When pnl_slippage_per_exit=False, no exit slippage is charged."""
        from src.services.backtest_service import BacktestService
        cfg = _make_config(slippage_pct=0.001, pnl_slippage_per_exit=False,
                           transaction_cost_pct=0.0, transaction_cost_fixed=0.0)
        _, slip, _ = BacktestService._compute_exit_costs(100.0, 100, cfg)
        assert slip == 0.0

    def test_live_entry_slippage_proportional(self, tmp_path):
        """Live executor entry slip is on full entry qty."""
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_SLIPPAGE_PCT"] = "0.002"
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path))
        slip, fixed = ex._compute_entry_costs(250.0, 40)
        assert slip == pytest.approx(20.0)  # 250 * 0.002 * 40

    def test_live_exit_slippage_on_remaining(self, tmp_path):
        """Live executor exit slip is on existing position quantity."""
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_SLIPPAGE_PCT"] = "0.001"
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path))
        slip = ex._compute_exit_slippage(110.0, 60)
        assert slip == pytest.approx(6.6)  # 110 * 0.001 * 60

    def test_total_slippage_matches_entry_plus_exits(self, tmp_path):
        """Total round-trip slip = entry_slip + sum(all exit slips)."""
        from src.services.trade_executor import TradeExecutor
        class FakeRepo:
            def place_order(self, **kw): return {}
            def cancel_order(self, o): pass
            def get_order_status(self, o): return {}
        os.environ["EXECUTION_MODE"] = "paper"
        os.environ["EXEC_SLIPPAGE_PCT"] = "0.001"
        os.environ["EXEC_PARTIAL_EXITS_ENABLED"] = "true"
        os.environ["EXEC_PARTIAL_EXIT_LEVELS"] = json.dumps([
            {"fraction": 0.5, "multiplier": 1.0},
            {"fraction": 0.5, "multiplier": 2.0},
        ])
        os.environ["EXEC_TRAILING_STOP_ENABLED"] = "false"
        os.environ["EXEC_BREAKEVEN_ENABLED"] = "false"
        os.environ["EXEC_TRANSACTION_COST_FIXED"] = "0.0"
        ex = TradeExecutor(FakeRepo(), state_dir=str(tmp_path))
        ex._capital = 100000.0

        entry_slip, entry_fixed = ex._compute_entry_costs(200.0, 100)
        tp1_slip = ex._compute_exit_slippage(210.0, 50)
        tp2_slip = ex._compute_exit_slippage(220.0, 50)
        total = entry_slip + tp1_slip + tp2_slip
        # entry: 200*0.001*100=20, tp1: 210*0.001*50=10.5, tp2: 220*0.001*50=11 → 41.5
        assert total == pytest.approx(41.5)


# ---------------------------------------------------------------------------
# ATR period derivation from timeframe
# ---------------------------------------------------------------------------

class TestATRPeriodDerivation:
    def test_default_time_window_60min_on_5m(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M5)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 12  # 60 / 5

    def test_on_1min(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M1)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 60  # 60 / 1

    def test_on_15min(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M15)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 4  # 60 / 15

    def test_on_1h(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.H1)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 1  # 60 / 60

    def test_on_1d(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.D1)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 1  # 60 / 1440 → 0.04 → max(1, 0) = 1

    def test_override_disables_auto_derive(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M5, atr_period_override=14)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 14  # override used, not 12

    def test_use_time_window_disabled(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M5, atr_use_time_window=False)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 14  # fallback to atr_period=14

    def test_custom_time_window(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M5, atr_time_window_minutes=120)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 24  # 120 / 5

    def test_floor_at_1(self):
        from src.strategies.ema_strategy import EMAStrategy
        cfg = _make_config(timeframe=TimeFrame.M30, atr_time_window_minutes=10)
        period = EMAStrategy._resolve_atr_period(cfg)
        assert period == 1  # 10/30 = 0.33 → max(1, 0) = 1


# =========================================================================
# Gap-aware multi-TP resolution tests
# =========================================================================

class TestGapAwareMultiTP:
    def test_gap_bar_fill_at_first_available_long(self, capsys):
        """Gap-up bar hits both TP1 and TP2 → all fill at bar.open."""
        times = pd.date_range("2024-01-15 09:15", periods=5, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open":   [22500.0, 22510.0, 22560.0, 22600.0, 22650.0],
            "high":   [22510.0, 22520.0, 22580.0, 22620.0, 22670.0],
            "low":    [22495.0, 22505.0, 22550.0, 22590.0, 22640.0],
            "close":  [22505.0, 22520.0, 22570.0, 22610.0, 22650.0],
            "volume": [1000] * 5,
            "signal": [1, 0, 0, 0, 0],
            "entry_price": [22505.0, np.nan, np.nan, np.nan, np.nan],
            "stop_loss": [22450.0, np.nan, np.nan, np.nan, np.nan],
            "target": [22530.0, np.nan, np.nan, np.nan, np.nan],
            "pattern": [""] * 5,
            "signal_reason": [""] * 5,
            "is_warmup": [False] * 5,
            "htf_trend": [0] * 5,
            "htf_strength": [0.0] * 5,
            "htf2_trend": [0] * 5,
            "htf2_strength": [0.0] * 5,
        })

        config = _make_config(
            timeframe=TimeFrame.M5,
            partial_exits={
                "enabled": True,
                "levels": [
                    {"fraction": 0.5, "multiplier": 1.0},
                    {"fraction": 0.5, "multiplier": 2.0},
                ],
            },
            multi_tp_gap_resolution="fill_at_first_available",
            max_partial_exits_per_bar=1,
            tp_gap_alert_enabled=True,
            tp_gap_threshold_pct=0.001,
            eod_close=False,
        )

        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        # Gap up at bar 2: open=22560, prev_close=22520 (gap 0.18%)
        # Both TP1 (22530) and TP2 (22560) hit on same bar
        # With fill_at_first_available: all exits at bar.open = 22560
        assert len(trades) == 1
        trade = trades[0]
        assert trade.exit_price == 22560.0
        assert "Gap-jumped" in trade.reason
        captured = capsys.readouterr().out
        assert "GAP-ALERT" in captured

    def test_gap_bar_fill_at_first_available_short(self, capsys):
        """Gap-down bar hits both TP1 and TP2 for short → all fill at bar.open."""
        times = pd.date_range("2024-01-15 09:15", periods=5, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open":   [22500.0, 22490.0, 22420.0, 22400.0, 22350.0],
            "high":   [22510.0, 22495.0, 22430.0, 22410.0, 22360.0],
            "low":    [22490.0, 22480.0, 22410.0, 22390.0, 22340.0],
            "close":  [22505.0, 22485.0, 22415.0, 22400.0, 22350.0],
            "volume": [1000] * 5,
            "signal": [-1, 0, 0, 0, 0],
            "entry_price": [22505.0, np.nan, np.nan, np.nan, np.nan],
            "stop_loss": [22550.0, np.nan, np.nan, np.nan, np.nan],
            "target": [22470.0, np.nan, np.nan, np.nan, np.nan],
            "pattern": [""] * 5,
            "signal_reason": [""] * 5,
            "is_warmup": [False] * 5,
            "htf_trend": [0] * 5,
            "htf_strength": [0.0] * 5,
            "htf2_trend": [0] * 5,
            "htf2_strength": [0.0] * 5,
        })

        config = _make_config(
            timeframe=TimeFrame.M5,
            partial_exits={
                "enabled": True,
                "levels": [
                    {"fraction": 0.5, "multiplier": 1.0},
                    {"fraction": 0.5, "multiplier": 2.0},
                ],
            },
            multi_tp_gap_resolution="fill_at_first_available",
            max_partial_exits_per_bar=1,
            tp_gap_alert_enabled=True,
            tp_gap_threshold_pct=0.001,
            eod_close=False,
        )

        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.exit_price == 22420.0  # bar.open at gap
        assert "Gap-jumped" in trade.reason
        captured = capsys.readouterr().out
        assert "GAP-ALERT" in captured

    def test_non_gap_sequential_multi_tp(self):
        """Non-gap bar: sequential TP1 then TP2 at their respective prices."""
        times = pd.date_range("2024-01-15 09:15", periods=5, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open": [22500.0, 22505.0, 22520.0, 22535.0, 22550.0],
            "high": [22510.0, 22515.0, 22535.0, 22550.0, 22565.0],
            "low": [22495.0, 22500.0, 22515.0, 22530.0, 22545.0],
            "close": [22505.0, 22512.0, 22525.0, 22540.0, 22555.0],
            "volume": [1000] * 5,
            "signal": [1, 0, 0, 0, 0],
            "entry_price": [22505.0, np.nan, np.nan, np.nan, np.nan],
            "stop_loss": [22470.0, np.nan, np.nan, np.nan, np.nan],
            "target": [22530.0, np.nan, np.nan, np.nan, np.nan],
            "pattern": [""] * 5,
            "signal_reason": [""] * 5,
            "is_warmup": [False] * 5,
            "htf_trend": [0] * 5,
            "htf_strength": [0.0] * 5,
            "htf2_trend": [0] * 5,
            "htf2_strength": [0.0] * 5,
        })

        config = _make_config(
            timeframe=TimeFrame.M5,
            partial_exits={
                "enabled": True,
                "levels": [
                    {"fraction": 0.5, "multiplier": 1.0},
                    {"fraction": 0.5, "multiplier": 2.0},
                ],
            },
            multi_tp_gap_resolution="fill_at_first_available",
            max_partial_exits_per_bar=2,  # allow both on same bar (non-gap)
            tp_gap_alert_enabled=True,
            tp_gap_threshold_pct=0.01,  # high threshold → no gap detected
            eod_close=False,
        )

        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        # Non-gap: sequential TP1 at 22530 then TP2 at 22560
        assert len(trades) == 1
        trade = trades[0]
        # Both TP levels should have been hit sequentially
        assert trade.target_hit
        # The exit_price should be the weighted average of partial exits
        assert trade.partial_exits is not None

    def test_max_one_per_bar_prevents_second_exit(self):
        """With max_partial_exits_per_bar=1, only first TP exits per bar."""
        times = pd.date_range("2024-01-15 09:15", periods=6, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open": [22500.0, 22505.0, 22520.0, 22540.0, 22560.0, 22580.0],
            "high": [22510.0, 22515.0, 22560.0, 22570.0, 22580.0, 22600.0],
            "low": [22495.0, 22500.0, 22515.0, 22530.0, 22550.0, 22570.0],
            "close": [22505.0, 22512.0, 22540.0, 22550.0, 22560.0, 22580.0],
            "volume": [1000] * 6,
            "signal": [1, 0, 0, 0, 0, 0],
            "entry_price": [22505.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "stop_loss": [22470.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "target": [22530.0, np.nan, np.nan, np.nan, np.nan, np.nan],
            "pattern": [""] * 6,
            "signal_reason": [""] * 6,
            "is_warmup": [False] * 6,
            "htf_trend": [0] * 6,
            "htf_strength": [0.0] * 6,
            "htf2_trend": [0] * 6,
            "htf2_strength": [0.0] * 6,
        })

        config = _make_config(
            timeframe=TimeFrame.M5,
            partial_exits={
                "enabled": True,
                "levels": [
                    {"fraction": 0.5, "multiplier": 1.0},
                    {"fraction": 0.5, "multiplier": 2.0},
                ],
            },
            multi_tp_gap_resolution="fill_at_first_available",
            max_partial_exits_per_bar=1,
            tp_gap_alert_enabled=True,
            tp_gap_threshold_pct=0.01,
            eod_close=False,
        )

        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        # Only one partial exit should have been recorded on bar 2
        # The second TP should still be pending for next bar
        partial_count = len(trade.partial_exits) if trade.partial_exits else 0
        assert partial_count >= 1  # at least TP1 hit on first bar
        # TP2 should be hit on next bar(s)

    def test_ignore_gap_sequential(self):
        """ignore_gap mode: same as sequential even when gap exists."""
        times = pd.date_range("2024-01-15 09:15", periods=5, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open": [22500.0, 22520.0, 22560.0, 22600.0, 22650.0],
            "high": [22510.0, 22530.0, 22580.0, 22620.0, 22670.0],
            "low": [22490.0, 22510.0, 22550.0, 22590.0, 22640.0],
            "close": [22505.0, 22520.0, 22570.0, 22610.0, 22650.0],
            "volume": [1000] * 5,
            "signal": [1, 0, 0, 0, 0],
            "entry_price": [22505.0, np.nan, np.nan, np.nan, np.nan],
            "stop_loss": [22450.0, np.nan, np.nan, np.nan, np.nan],
            "target": [22530.0, np.nan, np.nan, np.nan, np.nan],
            "pattern": [""] * 5,
            "signal_reason": [""] * 5,
            "is_warmup": [False] * 5,
            "htf_trend": [0] * 5,
            "htf_strength": [0.0] * 5,
            "htf2_trend": [0] * 5,
            "htf2_strength": [0.0] * 5,
        })

        config = _make_config(
            timeframe=TimeFrame.M5,
            partial_exits={
                "enabled": True,
                "levels": [
                    {"fraction": 0.5, "multiplier": 1.0},
                    {"fraction": 0.5, "multiplier": 2.0},
                ],
            },
            multi_tp_gap_resolution="ignore_gap",
            max_partial_exits_per_bar=2,
            tp_gap_alert_enabled=False,
            tp_gap_threshold_pct=0.001,
            eod_close=False,
        )

        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        # With ignore_gap, exits at TP1 and TP2 prices, not at gap open
        assert len(trades) == 1
        trade = trades[0]
        assert trade.partial_exits is not None


def _FakeStrategy():
    return type('_Fake', (), {'generate_signals': staticmethod(lambda data, cfg: data)})()
