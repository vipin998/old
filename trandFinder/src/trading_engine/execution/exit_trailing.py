"""ExitTrailingMixin - extracted from backtester.py (instance methods).

All calls are made via ``self.`` so mixin composition preserves the
original behaviour exactly.
"""
from __future__ import annotations

import logging
import numpy as np
from .backtest_math import _crossed_above, _crossed_below, _safe_round
from trading_engine.models import Trade, TradeType
from trading_engine.utils.guards import parse_trail_after, parse_trailing_pct

_log = logging.getLogger(__name__)


class ExitTrailingMixin:
    def _atr_trail_settings(self, config, engine="scalp"):
        """ATR trailing settings for an entry engine.

        "trend" entries use the trend-engine settings; every other entry
        ("scalp") uses the shared defaults, active only when
        ``atr_trail_all_engines`` is enabled. Returns (enabled, trail_mult,
        breakeven_mult).
        """
        if str(engine) == "trend":
            enabled = bool(getattr(config, "trend_atr_trail_enabled", True))
            mult = float(getattr(config, "trend_trail_atr_mult", 1.3) or 1.3)
            be_mult = float(getattr(config, "trend_breakeven_atr", 1.0) or 1.0)
            _log.debug(
                "[trail] ATR settings | engine=trend enabled=%s mult=%.2f be_mult=%.2f",
                enabled, mult, be_mult,
            )
            return (enabled, mult, be_mult)
        enabled = (
            bool(getattr(config, "atr_trail_all_engines", False))
            or bool(getattr(config, "ride_trend_mode", False))
        )
        mult = float(getattr(config, "atr_trail_mult_default", 1.5) or 1.5)
        be_mult = float(getattr(config, "atr_breakeven_mult_default", 1.0) or 1.0)
        _log.debug(
            "[trail] ATR settings | engine=%s enabled=%s mult=%.2f be_mult=%.2f",
            engine, enabled, mult, be_mult,
        )
        return (enabled, mult, be_mult)

    def _update_extreme_prices(self, trade, high, low, config=None):
        """Track highest/lowest price since entry for trailing stops & MFE/MAE."""
        if trade.trade_type == TradeType.BUY:
            if trade.highest_price_since_entry is None or high > trade.highest_price_since_entry:
                trade.highest_price_since_entry = high
            if trade.max_favorable_excursion is None or high > trade.max_favorable_excursion:
                trade.max_favorable_excursion = high
            if trade.max_adverse_excursion is None or low < trade.max_adverse_excursion:
                trade.max_adverse_excursion = low
        else:
            if trade.lowest_price_since_entry is None or low < trade.lowest_price_since_entry:
                trade.lowest_price_since_entry = low
            if trade.max_favorable_excursion is None or low < trade.max_favorable_excursion:
                trade.max_favorable_excursion = low
            if trade.max_adverse_excursion is None or high > trade.max_adverse_excursion:
                trade.max_adverse_excursion = high

    def _check_breakeven(self, trade, config, close):
        """Move stop loss to entry price (+ small buffer) once enough profit is reached."""
        if trade.breakeven_triggered:
            return
        be = getattr(config, "breakeven_stop", {})
        if not be or not be.get("enabled", False):
            return
        try:
            trigger_pct = parse_trailing_pct(
                be.get("breakeven_trigger_pct", 0.5),
                field="breakeven_stop.breakeven_trigger_pct", default=0.5,
            )
            buffer_pct = parse_trailing_pct(
                be.get("breakeven_buffer_pct", 0.1),
                field="breakeven_stop.breakeven_buffer_pct", default=0.1,
            )
        except (TypeError, ValueError) as exc:
            _log.error("[trail] invalid breakeven config (skipped): %s", exc)
            return

        if trade.trade_type == TradeType.BUY:
            if trade.target is not None and trade.target > trade.entry_price:
                target_dist = trade.target - trade.entry_price
                profit_needed = target_dist * trigger_pct
                current_profit = close - trade.entry_price
                if current_profit >= profit_needed:
                    buffer = target_dist * buffer_pct if buffer_pct else 0
                    trade.breakeven_stop_price = trade.entry_price + buffer
                    trade.breakeven_triggered = True
                    _log.debug(
                        "[trail] breakeven armed (BUY) | id=%s be=%.2f "
                        "(profit %.2f >= %.2f needed)",
                        trade.trade_id, trade.breakeven_stop_price,
                        current_profit, profit_needed,
                    )
        else:
            if trade.target is not None and trade.target < trade.entry_price:
                target_dist = trade.entry_price - trade.target
                profit_needed = target_dist * trigger_pct
                current_profit = trade.entry_price - close
                if current_profit >= profit_needed:
                    buffer = target_dist * buffer_pct if buffer_pct else 0
                    trade.breakeven_stop_price = trade.entry_price - buffer
                    trade.breakeven_triggered = True
                    _log.debug(
                        "[trail] breakeven armed (SELL) | id=%s be=%.2f "
                        "(profit %.2f >= %.2f needed)",
                        trade.trade_id, trade.breakeven_stop_price,
                        current_profit, profit_needed,
                    )

        # -- ATR trailing (engine-aware) --
        # Trend-engine trades trail by ATR distance from the best price;
        # scalp trades only when atr_trail_all_engines is enabled.
        engine = getattr(trade, "entry_engine", "") or "scalp"
        enabled, mult, be_mult = self._atr_trail_settings(config, engine)
        trade.atr_trail_enabled = bool(enabled)
        trade.atr_trail_mult = float(mult or 0.0)
        trade.atr_breakeven_mult = float(be_mult or 0.0)

    def _check_atr_trail(self, trade, low, high, now, atr, tol=0.05):
        """ATR-based trailing stop + ATR breakeven.

        Longs: stop trails (highest - trail_mult * ATR), never below entry once
        breakeven has been reached (favorable move >= breakeven_mult * ATR).
        Returns True when the stop was hit (exit prices set on the trade).
        """
        if not trade.atr_trail_enabled or trade.atr_trail_mult <= 0 or atr <= 0:
            return False
        entry = trade.entry_price
        mult = trade.atr_trail_mult
        be_mult = trade.atr_breakeven_mult

        if trade.trade_type == TradeType.BUY:
            best = trade.highest_price_since_entry
            if best is None:
                return False
            if not trade.atr_breakeven_done and be_mult > 0:
                if (best - entry) >= be_mult * atr:
                    trade.stop_loss = entry
                    trade.atr_breakeven_done = True
                    _log.debug(
                        "[trail] ATR breakeven reached (BUY) | id=%s sl=entry %.2f",
                        trade.trade_id, entry,
                    )
            new_stop = _safe_round(best - mult * atr, True)
            if trade.atr_breakeven_done and new_stop < entry:
                new_stop = entry
            newly_armed = trade.atr_trail_price is None
            if trade.atr_trail_price is None or new_stop > trade.atr_trail_price:
                trade.atr_trail_price = new_stop
            if newly_armed:
                # Arm this bar; evaluate hits from the NEXT bar so a wide
                # activation bar cannot stop the position out with its own
                # low (parity with the live executor).
                _log.debug(
                    "[trail] ATR trail armed (BUY) | id=%s trail=%.2f atr=%.2f",
                    trade.trade_id, trade.atr_trail_price, atr,
                )
                return False
            if _crossed_below(low, trade.atr_trail_price, tol):
                trade.exit_time = now
                trade.exit_price = trade.atr_trail_price
                trade.reason = "ATR trail"
                return True
        else:
            best = trade.lowest_price_since_entry
            if best is None:
                return False
            if not trade.atr_breakeven_done and be_mult > 0:
                if (entry - best) >= be_mult * atr:
                    trade.stop_loss = entry
                    trade.atr_breakeven_done = True
                    _log.debug(
                        "[trail] ATR breakeven reached (SELL) | id=%s sl=entry %.2f",
                        trade.trade_id, entry,
                    )
            new_stop = _safe_round(best + mult * atr, True)
            if trade.atr_breakeven_done and new_stop > entry:
                new_stop = entry
            newly_armed = trade.atr_trail_price is None
            if trade.atr_trail_price is None or new_stop < trade.atr_trail_price:
                trade.atr_trail_price = new_stop
            if newly_armed:
                _log.debug(
                    "[trail] ATR trail armed (SELL) | id=%s trail=%.2f atr=%.2f",
                    trade.trade_id, trade.atr_trail_price, atr,
                )
                return False
            if _crossed_above(high, trade.atr_trail_price, tol):
                trade.exit_time = now
                trade.exit_price = trade.atr_trail_price
                trade.reason = "ATR trail"
                return True
        return False

    def _check_trailing_stop(self, trade, low, high, now, tol=0.05):
        if not trade.trailing_stop_enabled:
            return False
        entry = trade.entry_price
        try:
            trail_after = parse_trail_after(trade.trail_stop_after_profit_pct, default=0.0)
            trail_dist = parse_trailing_pct(
                trade.trail_stop_distance_pct,
                field="trail_stop_distance_pct", default=0.0,
            )
        except (TypeError, ValueError) as exc:
            _log.error(
                "[trail] invalid trailing stop threshold (skipped): %s", exc
            )
            return False

        if trade.trade_type == TradeType.BUY:
            best = trade.highest_price_since_entry
            if best is None:
                return False
            profit_pct = (best - entry) / entry if entry > 0 else 0
            if profit_pct >= trail_after:
                dist = best * trail_dist
                new_stop = _safe_round(best - dist, True)
                if trade.trailing_stop_price is None or new_stop > trade.trailing_stop_price:
                    trade.trailing_stop_price = new_stop
                    _log.debug(
                        "[trail] trailing stop raised (BUY) | id=%s trail=%.2f "
                        "(profit %.2f%% >= %.2f%%)",
                        trade.trade_id, trade.trailing_stop_price,
                        profit_pct * 100, trail_after * 100,
                    )
                if _crossed_below(low, trade.trailing_stop_price, tol):
                    trade.exit_time = now
                    trade.exit_price = trade.trailing_stop_price
                    trade.reason = "Trailing stop"
                    return True
        else:
            best = trade.lowest_price_since_entry
            if best is None:
                return False
            profit_pct = (entry - best) / entry if entry > 0 else 0
            if profit_pct >= trail_after:
                dist = best * trail_dist
                new_stop = _safe_round(best + dist, True)
                if trade.trailing_stop_price is None or new_stop < trade.trailing_stop_price:
                    trade.trailing_stop_price = new_stop
                    _log.debug(
                        "[trail] trailing stop lowered (SELL) | id=%s trail=%.2f "
                        "(profit %.2f%% >= %.2f%%)",
                        trade.trade_id, trade.trailing_stop_price,
                        profit_pct * 100, trail_after * 100,
                    )
                if _crossed_above(high, trade.trailing_stop_price, tol):
                    trade.exit_time = now
                    trade.exit_price = trade.trailing_stop_price
                    trade.reason = "Trailing stop"
                    return True
        return False
