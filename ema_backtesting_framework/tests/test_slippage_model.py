"""
Unit tests for the per-order directional slippage model.

Covers:
  - apply_slippage (buy/sell/None/direction aliases)
  - effective slippage (index -> zero, futures -> configured)
  - entry/exit cost helpers with index vs futures
  - slippage audit fields on the trade ledger
  - total-slippage reconciliation on full + partial exits
"""
import os
import pytest
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import TradeType
from src.models.trade import Trade
from src.models.backtest_config import BacktestConfig, TimeFrame
from src.services.backtest_service import (
    BacktestService,
    apply_slippage,
)


def _cfg(**overrides):
    defaults = dict(
        symbol="NIFTY",
        start_date="2024-01-01",
        end_date="2024-01-10",
        timeframe=TimeFrame.M5,
        quantity=100,
        slippage_pct=0.001,
        slippage_points=0.0,
        transaction_cost_pct=0.0,
        transaction_cost_fixed=0.0,
        pnl_fixed_cost_per_trade=True,
        pnl_slippage_per_exit=True,
        pnl_validate_quantity_reconciliation=True,
        pnl_validate_slippage=True,
        slippage_log_detailed=False,
        instrument_type="futures",
    )
    defaults.update(overrides)
    return BacktestConfig(**defaults)


# ----------------------------------------------------------------
# apply_slippage
# ----------------------------------------------------------------

class TestApplySlippage:
    def test_buy_fills_higher(self):
        assert apply_slippage(100.0, "buy", 10, 0.01) == pytest.approx(101.0)

    def test_sell_fills_lower(self):
        assert apply_slippage(100.0, "sell", 10, 0.01) == pytest.approx(99.0)

    def test_none_price(self):
        assert apply_slippage(None, "buy", 10, 0.01) is None

    def test_direction_aliases(self):
        assert apply_slippage(100.0, "long", 1, 0.01) == 101.0
        assert apply_slippage(100.0, "1", 1, 0.01) == 101.0
        assert apply_slippage(100.0, "short", 1, 0.01) == 99.0
        assert apply_slippage(100.0, "-1", 1, 0.01) == 99.0

    def test_zero_slippage(self):
        assert apply_slippage(100.0, "buy", 10, 0.0) == 100.0


# ----------------------------------------------------------------
# effective slippage (index vs futures)
# ----------------------------------------------------------------

class TestEffectiveSlippage:
    def test_futures_uses_configured_slippage(self):
        pct, pts = BacktestService._effective_slippage(
            _cfg(slippage_pct=0.001, slippage_points=0.5, instrument_type="futures"))
        assert pct == 0.001
        assert pts == 0.5

    def test_index_zero_slippage(self):
        pct, pts = BacktestService._effective_slippage(
            _cfg(slippage_pct=0.001, slippage_points=0.5, instrument_type="index"))
        assert pct == 0.0
        assert pts == 0.0

    def test_index_alias_indices(self):
        pct, _ = BacktestService._effective_slippage(
            _cfg(slippage_pct=0.001, instrument_type="indices"))
        assert pct == 0.0


class TestIndexCostHelpers:
    def test_index_entry_has_no_slippage(self):
        cfg = _cfg(slippage_pct=0.001, instrument_type="index")
        total, slip, _ = BacktestService._compute_entry_costs(200.0, 50, cfg)
        assert slip == 0.0
        assert total == 0.0

    def test_index_exit_has_no_slippage(self):
        cfg = _cfg(slippage_pct=0.001, instrument_type="index", pnl_slippage_per_exit=True)
        _, slip, _ = BacktestService._compute_exit_costs(200.0, 30, cfg)
        assert slip == 0.0


# ----------------------------------------------------------------
# slippage audit on trade ledger
# ----------------------------------------------------------------

def _trade(entry_price=100.0, qty=100, trade_type=TradeType.BUY):
    return Trade(
        entry_time=datetime(2024, 1, 1, 10, 0),
        entry_price=entry_price,
        quantity=qty,
        trade_type=trade_type,
    )


class TestSlippageAuditFields:
    def test_full_exit_audit(self):
        trade = _trade()
        cfg = _cfg(slippage_pct=0.001)
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 11, 0), 110.0, "Target", cfg)
        assert trade.entry_slippage_pct == 0.001
        assert trade.exit_slippage_pct == 0.001
        # entry: 100*0.001*100=10 ; exit: 110*0.001*100=11 -> 21
        assert trade.total_slippage_pnl == pytest.approx(21.0)

    def test_partial_exit_audit(self):
        trade = _trade()
        cfg = _cfg(slippage_pct=0.001)
        BacktestService._apply_partial_exit(trade, 1, datetime(2024, 1, 1, 11, 0), 105.0, 50, cfg)
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 12, 0), 110.0, "Target", cfg)
        # entry 10 + tp1 105*0.001*50=5.25 + final 110*0.001*50=5.5 -> 20.75
        assert trade.total_slippage_pnl == pytest.approx(20.75)

    def test_index_zero_total_slippage(self):
        trade = _trade()
        cfg = _cfg(slippage_pct=0.001, instrument_type="index")
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 11, 0), 110.0, "Target", cfg)
        assert trade.entry_slippage_pct == 0.0
        assert trade.total_slippage_pnl == 0.0

    def test_reconciliation_no_mismatch(self, capsys):
        trade = _trade()
        cfg = _cfg(slippage_pct=0.001)
        BacktestService._apply_partial_exit(trade, 1, datetime(2024, 1, 1, 11, 0), 105.0, 40, cfg)
        BacktestService._close_open_trade(trade, datetime(2024, 1, 1, 12, 0), 110.0, "Stop loss", cfg)
        assert "Mismatch" not in capsys.readouterr().out
