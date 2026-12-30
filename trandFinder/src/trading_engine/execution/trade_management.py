"""TradeManagementMixin - extracted from backtester.py (instance methods).

All calls are made via ``self.`` so mixin composition preserves the
original behaviour exactly.
"""
from __future__ import annotations

import logging
import math
import numpy as np
from datetime import timedelta

from .backtest_helpers import _expected_bars_per_session, _timeframe_minutes
from .backtest_math import _is_nan, _safe_round
from trading_engine.models import Trade, TradeType
from trading_engine.utils.guards import parse_trail_after, parse_trailing_pct

_log = logging.getLogger(__name__)


class TradeManagementMixin:
    def _apply_trade_extras(self, trade, config):
        """Wire up trailing target, trailing stop, breakeven, partial exits."""
        # -- trailing target (profit-taking trail) --
        trail_tgt = getattr(config, "trailing_target", {})
        if isinstance(trail_tgt, dict) and trail_tgt.get("enabled", False):
            try:
                after = parse_trail_after(
                    trail_tgt.get("trail_after_profit_pct", 0.5), default=0.5
                )
                dist = parse_trailing_pct(
                    trail_tgt.get("trail_distance_pct", 0.3),
                    field="trailing_target.trail_distance_pct", default=0.3,
                )
                trade.trailing_target_enabled = True
                trade.trail_after_profit_pct = after
                trade.trail_distance_pct = dist
            except (TypeError, ValueError) as exc:
                _log.error(
                    "[trade] invalid trailing_target config (disabled for new trades): %s",
                    exc,
                )

        # -- trailing stop loss (profit-protection trail) --
        trail_stop = getattr(config, "trailing_stop", {})
        if isinstance(trail_stop, dict) and trail_stop.get("enabled", False):
            try:
                after = parse_trail_after(
                    trail_stop.get("trail_after_profit_pct", 0.5), default=0.5
                )
                dist = parse_trailing_pct(
                    trail_stop.get("trail_distance_pct", 0.3),
                    field="trailing_stop.trail_distance_pct", default=0.3,
                )
                trade.trailing_stop_enabled = True
                trade.trail_stop_after_profit_pct = after
                trade.trail_stop_distance_pct = dist
            except (TypeError, ValueError) as exc:
                _log.error(
                    "[trade] invalid trailing_stop config (disabled for new trades): %s",
                    exc,
                )

        # -- breakeven stop --
        be = getattr(config, "breakeven_stop", {})
        if be and be.get("enabled", False):
            trade.breakeven_enabled = True

        _log.debug(
            "[trade] extras | id=%s trailing_target=%s trailing_stop=%s "
            "breakeven=%s",
            trade.trade_id, trade.trailing_target_enabled,
            trade.trailing_stop_enabled, trade.breakeven_enabled,
        )

    def _denan_sl_tp(self, sl, tgt, entry_price, sig, config):
        fallback_pct = float(getattr(config, "fallback_sl_pct", 0.01) or 0.01)
        min_dist = float(getattr(config, "min_sl_distance_points", 5) or 5)
        do_validate = bool(getattr(config, "trade_validate_sl_tp", True))

        if not do_validate:
            return sl, tgt

        def _is_nan_float(v):
            return v is not None and isinstance(v, (float, np.floating)) and (math.isnan(float(v)) or v != v)

        sl_nan = _is_nan_float(sl)
        tgt_nan = _is_nan_float(tgt)

        if sl_nan and entry_price is not None and not _is_nan(entry_price) and entry_price > 0:
            fallback = entry_price * (1 - fallback_pct) if sig == 1 else entry_price * (1 + fallback_pct)
            _log.warning(
                "[trade] SL NaN -> fallback | entry=%.2f sig=%d fallback=%.2f (%.2f%%)",
                entry_price, sig, fallback, fallback_pct * 100,
            )
            print(
                f"  [SL-GUARD] SL is NaN. Applying fallback SL at {_safe_round(fallback, True):.2f} "
                f"({fallback_pct * 100:.1f}% from entry)."
            )
            sl = _safe_round(fallback, True)

        if tgt_nan and entry_price is not None and not _is_nan(entry_price) and entry_price > 0:
            fallback = entry_price * (1 + fallback_pct * 2) if sig == 1 else entry_price * (1 - fallback_pct * 2)
            _log.warning(
                "[trade] target NaN -> fallback | entry=%.2f sig=%d fallback=%.2f (%.2f%%)",
                entry_price, sig, fallback, fallback_pct * 200,
            )
            print(
                f"  [TP-GUARD] Target is NaN. Applying fallback target at {_safe_round(fallback, True):.2f} "
                f"({fallback_pct * 200:.1f}% from entry)."
            )
            tgt = _safe_round(fallback, True)

        if sl is not None and tgt is not None and not _is_nan(sl) and not _is_nan(tgt):
            sl_dist = abs(entry_price - sl) if not _is_nan(entry_price) else 0
            if 0 < sl_dist < min_dist:
                if sig == 1:
                    widened = entry_price - min_dist
                else:
                    widened = entry_price + min_dist
                _log.warning(
                    "[trade] SL distance %.2f pts < min %.2f pts -> widened to %.2f",
                    sl_dist, min_dist, widened,
                )
                print(
                    f"  [SL-GUARD] SL distance {sl_dist:.2f} pts < min {min_dist} pts. "
                    f"Widened SL to {_safe_round(widened, True):.2f}."
                )
                sl = _safe_round(widened, True)

        return sl, tgt

    def _check_trade_health(self, trade, now, close, config):
        sl = getattr(trade, "stop_loss", None)
        tgt = getattr(trade, "target", None)
        if sl is not None and isinstance(sl, float) and math.isnan(sl):
            _log.critical(
                "[trade] NaN stop_loss emergency close | id=%s close=%.2f",
                getattr(trade, 'trade_id', '?'), close,
            )
            print(
                f"  [CRITICAL] Trade {getattr(trade, 'trade_id', '?')} has NaN stop_loss. "
                f"Emergency closed at {close:.2f}."
            )
            self._close_open_trade(trade, now, close, "NaN SL emergency close", config)
            return True
        if tgt is not None and isinstance(tgt, float) and math.isnan(tgt):
            _log.critical(
                "[trade] NaN target emergency close | id=%s close=%.2f",
                getattr(trade, 'trade_id', '?'), close,
            )
            print(
                f"  [CRITICAL] Trade {getattr(trade, 'trade_id', '?')} has NaN target. "
                f"Emergency closed at {close:.2f}."
            )
            self._close_open_trade(trade, now, close, "NaN target emergency close", config)
            return True
        return False

    def _direction_loss_lock_active(self, trades, direction, now, config):
        """True when the same-direction loss lock is active at ``now``.

        The rule is evaluated from the already-closed trades, so it works with
        every exit path (SL, target, trail, breakeven, EOD, regime flip) and
        does not need separate bookkeeping in the main loop.
        """
        max_losses = int(getattr(config, "max_same_direction_losses", 0) or 0)
        lock_minutes = int(getattr(config, "direction_lock_minutes", 60) or 60)
        if max_losses <= 0 or lock_minutes <= 0:
            return False

        streak = 0
        newest_loss_exit = None
        for trade in reversed(trades):
            if trade.is_open or trade.exit_time is None:
                continue
            if bool(getattr(trade, "is_warmup", False)):
                continue
            if trade.trade_type != direction:
                continue
            if trade.pnl >= 0:
                break
            streak += 1
            if newest_loss_exit is None:
                newest_loss_exit = trade.exit_time
            if streak >= max_losses:
                break

        if streak < max_losses or newest_loss_exit is None:
            return False
        try:
            active = now < newest_loss_exit + timedelta(minutes=lock_minutes)
            _log.debug(
                "[trade] direction loss lock | dir=%s streak=%d/%d newest_exit=%s "
                "lock_min=%d active=%s",
                direction.value, streak, max_losses, newest_loss_exit, lock_minutes, active,
            )
            return active
        except Exception:
            _log.exception("[trade] loss-lock time comparison failed")
            return False

    def _close_open_trade(self, trade, exit_time, exit_price, reason, config):
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.reason = reason

        rem_qty = trade.remaining_quantity
        if rem_qty > 0:
            total_cost, slip_cost, fixed_cost = self._compute_exit_costs(exit_price, rem_qty, config)
            trade.exit_cost += total_cost
            trade.record_final_exit(exit_price, rem_qty, slip_cost, fixed_cost)

        if bool(getattr(config, "pnl_validate_quantity_reconciliation", True)):
            if not trade.validate_quantity_reconciliation():
                trade.corrupted = True
                _log.debug(
                    "[backtest] trade %s CLOSED CORRUPTED | entry=%s reason=%s "
                    "exit=%.2f pnl=%.2f",
                    trade.trade_id, trade.entry_time, reason,
                    exit_price if exit_price is not None else float("nan"),
                    trade.pnl,
                )
                print(
                    f"  [CORRUPTED] Trade {trade.entry_time}: quantity mismatch "
                    f"(entered={trade.quantity}, "
                    f"partial_exited={sum(pe.get('quantity', 0) for pe in trade.partial_exits)}, "
                    f"remaining={trade.remaining_quantity}, exit_price={trade.exit_price})"
                )
            else:
                _log.debug(
                    "[backtest] trade %s CLOSED | %s entry=%.2f@%s reason=%s "
                    "exit=%.2f@%s pnl=%.2f",
                    trade.trade_id,
                    trade.trade_type.value,
                    trade.entry_price,
                    trade.entry_time,
                    reason,
                    exit_price if exit_price is not None else float("nan"),
                    exit_time,
                    trade.pnl,
                )

        # ---- Slippage audit: record entry/exit slippage separately ----
        slip_pct, slip_pts = self._effective_slippage(config)
        slippage_per_exit = bool(getattr(config, "pnl_slippage_per_exit", True))
        entry_slip = abs(trade.entry_price * slip_pct * trade.quantity) + slip_pts * trade.quantity
        exit_slips = [lot.get("slippage", 0.0) for lot in trade.pnl_lots]
        total_exit_slip = sum(exit_slips)

        trade.entry_slippage_pct = slip_pct
        trade.exit_slippage_pct = slip_pct if slippage_per_exit else 0.0
        trade.total_slippage_pnl = round(entry_slip + total_exit_slip, 2)

        # Reconcile: entry slippage + sum(exit-lot slippage) must match the
        # per-order model (entry on full qty, each exit on its own lot qty).
        if bool(getattr(config, "pnl_validate_slippage", True)):
            expected_exit_slip = 0.0
            for lot in trade.pnl_lots:
                lot_price = lot.get("exit_price", exit_price)
                lot_qty = lot.get("quantity", 0)
                if slippage_per_exit:
                    expected_exit_slip += abs(lot_price * slip_pct * lot_qty) + slip_pts * lot_qty
            if abs(expected_exit_slip - total_exit_slip) > 1e-6:
                _log.warning(
                    "[trade] slippage audit mismatch | id=%s recorded=%.4f expected=%.4f",
                    trade.trade_id, total_exit_slip, expected_exit_slip,
                )
                print(
                    f"  [SLIPPAGE-AUDIT] Mismatch for trade {trade.trade_id}: "
                    f"recorded exit slip={total_exit_slip:.4f} vs expected={expected_exit_slip:.4f}"
                )

        if bool(getattr(config, "slippage_log_detailed", True)):
            _log.debug(
                "[trade] slippage detail | id=%s entry=%.2f pct=%.4f%% exits=%d lots "
                "exit_total=%.2f total_pnl=%.2f",
                trade.trade_id, entry_slip, slip_pct * 100, len(exit_slips),
                total_exit_slip, trade.total_slippage_pnl,
            )
            print(f"  [SLIPPAGE] Entry: {entry_slip:.2f} ({slip_pct * 100:.4f}%) | "
                  f"Exits ({len(exit_slips)} lots): {[f'{s:.2f}' for s in exit_slips]} "
                  f"total={total_exit_slip:.2f} | "
                  f"total_slippage_pnl={trade.total_slippage_pnl:.2f}")

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------

    def _print_session_composition(self, summary, config, tradeable_bars):
        full_days = int(summary.get("full_days", 0))
        partial_first = 1 if summary.get("partial_first_day") else 0
        partial_last = 1 if summary.get("partial_last_day") else 0
        total_days = int(summary.get("total_days", full_days + partial_first + partial_last))
        if total_days <= 0:
            return
        handling = str(summary.get("handling") or
                       getattr(config, "partial_session_handling", "trim") or "trim")
        max_pct = float(getattr(config, "partial_session_max_pct", 20.0) or 20.0)

        print(f"  [SESSION] Session composition: {full_days} full days, "
              f"{partial_first} partial first day, {partial_last} partial last day")

        tf_minutes = _timeframe_minutes(config)
        expected = _expected_bars_per_session(config, tf_minutes)
        if expected is not None and expected > 0:
            expected_total = total_days * expected
            print(f"  [SESSION] Total tradeable bars: {tradeable_bars} "
                  f"(expected ~{expected_total} for {total_days} full days)")

        trimmed = int(summary.get("trimmed_bars", 0))
        if handling == "trim" and trimmed > 0:
            print(f"  [SESSION] partial_session_handling=trim: dropped "
                  f"{trimmed} bar(s) from partial day(s)")

        partial_pct = float(summary.get("partial_pct", 0.0))
        if partial_pct > max_pct:
            print(f"  [SESSION] WARNING: Backtest range has significant partial-day data "
                  f"({partial_pct:.0f}% of range vs {max_pct:.0f}% limit). "
                  f"Consider extending to full trading days.")
