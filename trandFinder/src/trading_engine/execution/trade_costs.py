"""TradeCostsMixin - extracted from backtester.py (instance methods).

All calls are made via ``self.`` so mixin composition preserves the
original behaviour exactly.
"""
from __future__ import annotations

import logging
import numpy as np

_log = logging.getLogger(__name__)


class TradeCostsMixin:
    def _effective_slippage(self, config):
        """Return (slippage_pct, slippage_points) effective for this instrument.

        Index positions (computed, not executable) have zero slippage; futures /
        equity / options have real slippage.
        """
        instrument = str(getattr(config, "instrument_type", "futures") or "futures").lower()
        if instrument in ("index", "indices"):
            _log.debug("[costs] effective slippage | instrument=%s -> (0, 0)", instrument)
            return 0.0, 0.0
        pct = float(getattr(config, "slippage_pct", 0.0) or 0.0)
        pts = float(getattr(config, "slippage_points", 0.0) or 0.0)
        _log.debug(
            "[costs] effective slippage | instrument=%s pct=%.4f pts=%.4f",
            instrument, pct, pts,
        )
        return pct, pts

    def _compute_entry_costs(self, entry_price, qty, config):
        """Compute entry-side costs. Returns (total, slippage, fixed)."""
        slip_pct, slip_pts = self._effective_slippage(config)
        cost_pct = float(getattr(config, "transaction_cost_pct", 0.0) or 0.0)
        fixed_cost = float(getattr(config, "transaction_cost_fixed", 0.0) or 0.0)
        fixed_per_trade = bool(getattr(config, "pnl_fixed_cost_per_trade", True))

        slip = abs(entry_price * slip_pct * qty) + slip_pts * qty
        trade_cost = entry_price * qty * cost_pct
        fixed = fixed_cost if fixed_per_trade else 0.0
        total = slip + trade_cost + fixed
        _log.debug(
            "[costs] entry | price=%.2f qty=%d slip=%.4f trade_cost=%.4f "
            "fixed=%.4f total=%.4f",
            entry_price, qty, slip, trade_cost, fixed, total,
        )
        return total, slip, fixed

    def _compute_exit_costs(self, exit_price, qty, config):
        """Compute exit-side costs for one lot. Returns (total, slippage, fixed)."""
        slip_pct, slip_pts = self._effective_slippage(config)
        cost_pct = float(getattr(config, "transaction_cost_pct", 0.0) or 0.0)
        fixed_cost = float(getattr(config, "transaction_cost_fixed", 0.0) or 0.0)
        fixed_per_trade = bool(getattr(config, "pnl_fixed_cost_per_trade", True))
        slippage_per_exit = bool(getattr(config, "pnl_slippage_per_exit", True))

        if slippage_per_exit:
            slip = abs(exit_price * slip_pct * qty) + slip_pts * qty
        else:
            slip = 0.0
        trade_cost = exit_price * qty * cost_pct
        fixed = fixed_cost if not fixed_per_trade else 0.0
        total = slip + trade_cost + fixed
        _log.debug(
            "[costs] exit | price=%.2f qty=%d slip=%.4f trade_cost=%.4f "
            "fixed=%.4f total=%.4f (slippage_per_exit=%s)",
            exit_price, qty, slip, trade_cost, fixed, total, slippage_per_exit,
        )
        return total, slip, fixed
