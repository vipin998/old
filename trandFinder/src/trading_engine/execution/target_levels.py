"""TargetLevelsMixin - extracted from backtester.py (instance methods).

All calls are made via ``self.`` so mixin composition preserves the
original behaviour exactly.
"""
from __future__ import annotations

import logging
import numpy as np
from trading_engine.models import Trade, TradeType

_log = logging.getLogger(__name__)


class TargetLevelsMixin:
    def _build_partial_levels(self, trade, config):
        """Build partial-exit target levels and store on trade.targets."""
        partial = getattr(config, "partial_exits", {})
        if not partial or not partial.get("enabled", False):
            _log.debug("[targets] partial exits disabled | id=%s", trade.trade_id)
            return

        entry = trade.entry_price
        base_sl = trade.stop_loss
        base_tgt = trade.target
        if base_sl is None or base_tgt is None:
            _log.debug(
                "[targets] partial exits skipped | id=%s sl=%s tgt=%s",
                trade.trade_id, base_sl, base_tgt,
            )
            return

        levels = partial.get("levels", [])
        if not levels:
            _log.debug("[targets] partial exits: no levels defined | id=%s", trade.trade_id)
            return

        # compute total risk distance
        if trade.trade_type == TradeType.BUY and base_tgt > entry:
            total_range = base_tgt - entry
            sl_dist = entry - base_sl
        elif trade.trade_type == TradeType.SELL and base_tgt < entry:
            total_range = entry - base_tgt
            sl_dist = base_sl - entry
        else:
            return

        trade.targets = []
        cum_frac = 0.0
        allocated = 0
        for i, lvl in enumerate(levels):
            fraction = float(lvl.get("fraction", 0))
            mult = float(lvl.get("multiplier", 1.0))
            if fraction <= 0:
                continue
            cum_frac += fraction
            if trade.trade_type == TradeType.BUY:
                price = entry + total_range * mult
            else:
                price = entry - total_range * mult
            if i == len(levels) - 1:
                tgt_qty = max(1, trade.quantity - allocated)
            else:
                tgt_qty = max(1, round(trade.quantity * fraction))
            allocated += tgt_qty
            trade.targets.append({
                "level": i + 1,
                "price": price,
                "fraction": fraction,
                "hit": False,
                "multiplier": mult,
                "quantity": tgt_qty,
            })

        # update overall target to the first level
        if trade.targets:
            trade.target = trade.targets[0]["price"]
            _log.debug(
                "[targets] built %d partial levels | id=%s entry=%.2f sl=%.2f "
                "levels=%s first_tp=%.2f",
                len(trade.targets), trade.trade_id, entry, base_sl,
                [(t["level"], round(t["price"], 2), t["quantity"]) for t in trade.targets],
                trade.target,
            )

    def _mark_target_hit(self, open_trade, level_label):
        """Mark the specified TP level as hit in open_trade.targets."""
        if open_trade is None or not open_trade.targets:
            return
        for tgt in open_trade.targets:
            tgt_level = tgt.get("level")
            if tgt_level == level_label:
                tgt["hit"] = True
            elif isinstance(level_label, str) and level_label == "GAP_ALL":
                tgt["hit"] = True

    # ------------------------------------------------------------------
    # P&L cost helpers
    # ------------------------------------------------------------------

    def _apply_partial_exit(self, trade, level, exit_time, exit_price, qty, config):
        total_cost, slip_cost, fixed_cost = self._compute_exit_costs(exit_price, qty, config)
        trade.exit_cost += total_cost
        _log.debug(
            "[targets] partial exit | id=%s level=%s price=%.2f qty=%d cost=%.2f "
            "remaining=%d",
            trade.trade_id, level, exit_price, qty, total_cost,
            trade.remaining_quantity - qty,
        )
        trade.close_partial(exit_price, qty, exit_time, level, slip_cost, fixed_cost)
