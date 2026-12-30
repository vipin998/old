"""Trailing-stop exit tests for the P0 float/str comparison remediation.

Pins the acceptance cases from ``impromentDocs/__Download errorslogs.md__.md``
section 3: buy and sell triggers, intrabar ordering and the actual exit P&L,
plus the typed-boundary guarantees that killed the
``'>= ' not supported between float and str`` crash.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from trading_engine.execution.exit_trailing import ExitTrailingMixin
from trading_engine.models import Trade, TradeType


class _Trailing(ExitTrailingMixin):
    pass


def _trade(direction, entry=100.0):
    return Trade(
        trade_id=f"{direction}-1",
        trade_type=TradeType.BUY if direction == "BUY" else TradeType.SELL,
        entry_price=entry,
        quantity=1,
        entry_time=datetime(2026, 12, 24, 10, 0),
        trailing_stop_enabled=True,
        trail_stop_after_profit_pct=0.01,   # 1%
        trail_stop_distance_pct=0.005,      # 0.5%
    )


class TestTrailingTriggers:
    def test_buy_trigger_arms_then_exits_on_intrabar_low(self):
        trade = _trade("BUY", entry=100.0)
        # Bar 1: high reaches +1% -> stop armed at 101 - 101*0.5% = 100.495.
        trade.highest_price_since_entry = 101.0
        _Trailing()._check_trailing_stop(
            trade, low=100.8, high=101.0, now=datetime(2026, 12, 24, 10, 1))
        assert trade.exit_time is None
        assert trade.trailing_stop_price == pytest.approx(100.495, abs=0.01)

        # Bar 2: low breaches the trailing stop -> exit at the stop price.
        exited = _Trailing()._check_trailing_stop(
            trade, low=100.4, high=101.0, now=datetime(2026, 12, 24, 10, 2))
        assert exited is True
        assert trade.reason == "Trailing stop"
        assert trade.exit_price == pytest.approx(100.495, abs=0.01)
        assert trade.pnl == pytest.approx(0.495, abs=0.01)

    def test_sell_trigger_arms_then_exits_on_intrabar_high(self):
        trade = _trade("SELL", entry=100.0)
        # Bar 1: low reaches -1% -> stop armed at 99 + 99*0.5% = 99.495.
        trade.lowest_price_since_entry = 99.0
        _Trailing()._check_trailing_stop(
            trade, low=99.0, high=99.2, now=datetime(2026, 12, 24, 10, 1))
        assert trade.exit_time is None
        assert trade.trailing_stop_price == pytest.approx(99.495, abs=0.01)

        # Bar 2: high breaches the trailing stop -> exit at the stop price.
        exited = _Trailing()._check_trailing_stop(
            trade, low=99.0, high=99.6, now=datetime(2026, 12, 24, 10, 2))
        assert exited is True
        assert trade.reason == "Trailing stop"
        assert trade.exit_price == pytest.approx(99.495, abs=0.01)
        assert trade.pnl == pytest.approx(0.505, abs=0.01)

    def test_stop_only_raises_never_lowers_buy(self):
        trade = _trade("BUY", entry=100.0)
        # First: best price 101 -> stop 100.495.
        trade.highest_price_since_entry = 101.0
        _Trailing()._check_trailing_stop(
            trade, low=100.9, high=101.0, now=datetime(2026, 12, 24, 10, 1))
        first_stop = trade.trailing_stop_price
        # Later: best price 100.5 (still >= 1% profit) -> recomputed stop is
        # 100.5 - 100.5*0.5% = 99.9975, LOWER than the armed stop: must not
        # lower (intrabar ordering: trailing stops only move in favor).
        trade.highest_price_since_entry = 100.5
        _Trailing()._check_trailing_stop(
            trade, low=100.3, high=100.6, now=datetime(2026, 12, 24, 10, 2))
        assert trade.trailing_stop_price == first_stop

    def test_below_threshold_does_not_arm(self):
        trade = _trade("BUY", entry=100.0)
        trade.highest_price_since_entry = 100.5
        _Trailing()._check_trailing_stop(
            trade, low=100.0, high=100.5, now=datetime(2026, 12, 24, 10, 1))
        assert trade.trailing_stop_price is None
        assert trade.exit_time is None

    def test_invalid_typed_threshold_is_skipped_not_crashed(self):
        """A malformed (string) threshold can no longer reach the float
        comparison: the boundary parser rejects it and the check returns
        False (exit management continues on other rules)."""
        trade = _trade("BUY", entry=100.0)
        trade.highest_price_since_entry = 101.0
        trade.trail_stop_after_profit_pct = "bad"  # type: ignore[assignment]
        exited = _Trailing()._check_trailing_stop(
            trade, low=100.0, high=100.0, now=datetime(2026, 12, 24, 10, 1))
        assert exited is False
        assert trade.exit_time is None

    def test_string_numeric_threshold_parses(self):
        trade = _trade("BUY", entry=100.0)
        trade.highest_price_since_entry = 101.0
        trade.trail_stop_after_profit_pct = "0.01"  # type: ignore[assignment]
        _Trailing()._check_trailing_stop(
            trade, low=100.8, high=101.0, now=datetime(2026, 12, 24, 10, 1))
        assert trade.trailing_stop_price is not None
