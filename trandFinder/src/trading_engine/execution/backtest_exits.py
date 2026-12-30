"""BacktestExitsMixin - per-bar exit guards (health, extremes, breakeven, trails). Extracted verbatim from backtester.py ``run``."""
from __future__ import annotations

import logging
import os
from trading_engine.models import TradeType
from trading_engine.utils.guards import parse_trail_after, parse_trailing_pct
from .backtest_math import _crossed_above, _crossed_below, _is_nan, _safe_round

_log = logging.getLogger(__name__)


class BacktestExitsMixin:
    def _bar_exit_guards(self, ctx, bar, config):
        ctx.bars_since_entry += 1
        ctx.bars_since_last_trade = 0
        if self._check_trade_health(ctx.open_trade, bar.now, bar.close, config):
            ctx.open_trade = None
            return "continue"
        self._update_extreme_prices(ctx.open_trade, bar.high, bar.low, config)

        # Intra-bar P&L path divergence alert
        divergence_alert_pct = float(os.getenv("EXEC_PNL_PATH_DIVERGENCE_ALERT_PCT", "50"))
        if divergence_alert_pct > 0 and ctx.open_trade.entry_price > 0:
            if ctx.open_trade.trade_type == TradeType.BUY:
                close_pnl = (bar.close - ctx.open_trade.entry_price) * ctx.open_trade.quantity
                mfe_pnl = (ctx.open_trade.max_favorable_excursion - ctx.open_trade.entry_price) * ctx.open_trade.quantity if ctx.open_trade.max_favorable_excursion else 0
                mae_pnl = (ctx.open_trade.max_adverse_excursion - ctx.open_trade.entry_price) * ctx.open_trade.quantity if ctx.open_trade.max_adverse_excursion else 0
                mfe_pts = ctx.open_trade.max_favorable_excursion - ctx.open_trade.entry_price if ctx.open_trade.max_favorable_excursion else 0
                mae_pts = ctx.open_trade.max_adverse_excursion - ctx.open_trade.entry_price if ctx.open_trade.max_adverse_excursion else 0
            else:
                close_pnl = (ctx.open_trade.entry_price - bar.close) * ctx.open_trade.quantity
                mfe_pnl = (ctx.open_trade.entry_price - ctx.open_trade.max_favorable_excursion) * ctx.open_trade.quantity if ctx.open_trade.max_favorable_excursion else 0
                mae_pnl = (ctx.open_trade.entry_price - ctx.open_trade.max_adverse_excursion) * ctx.open_trade.quantity if ctx.open_trade.max_adverse_excursion else 0
                mfe_pts = ctx.open_trade.entry_price - ctx.open_trade.max_favorable_excursion if ctx.open_trade.max_favorable_excursion else 0
                mae_pts = ctx.open_trade.entry_price - ctx.open_trade.max_adverse_excursion if ctx.open_trade.max_adverse_excursion else 0
            if close_pnl != 0:
                max_extreme = max(abs(mfe_pnl), abs(mae_pnl))
                if max_extreme > 0:
                    diverged = abs(max_extreme - abs(close_pnl)) / abs(close_pnl) * 100
                    if diverged >= divergence_alert_pct:
                        _log.warning(
                            "[exits] path divergence | bar=%s dir=%s mfe=%.2fpts "
                            "mae=%.2fpts close_pnl=%.2f diverged=%.0f%%",
                            bar.now, ctx.open_trade.trade_type.value,
                            mfe_pts, mae_pts, close_pnl, diverged,
                        )
                        print(f"  [PATH-DIVERGE] Bar {bar.now}: {ctx.open_trade.trade_type.value} "
                              f"MFE={mfe_pts:.2f}pts close-P&L={close_pnl:.2f} "
                              f"MAE={mae_pts:.2f}pts diverged={diverged:.0f}% > {divergence_alert_pct:.0f}%")

        # 1-3. Exit management (breakeven, trailing stop, ATR trail, trailing
        # target). Any malformed config or unexpected exit-guard error must
        # never crash the backtest or silently suppress risk management: log
        # the error and close the position safely at the bar close.
        try:
            if self._run_bar_exit_guards(ctx, bar, config):
                ctx.open_trade = None
                return "continue"
        except Exception as exc:  # noqa: BLE001 - safe exit fallback
            _log.error(
                "[exits] exit-guard failure (safe close at bar close) | "
                "bar=%s trade=%s error=%s",
                bar.now, getattr(ctx.open_trade, "trade_id", "?"), exc,
                exc_info=True,
            )
            trade = ctx.open_trade
            self._close_open_trade(
                trade, bar.now, bar.close, "Exit guard error", config
            )
            ctx.open_trade = None
            return "continue"

    def _run_bar_exit_guards(self, ctx, bar, config) -> bool:
        """Run breakeven/trailing/target guards. Return True if trade closed."""
        # 1. Breakeven stop management (move SL to entry + buffer)
        self._check_breakeven(ctx.open_trade, config, bar.close)

        # 2. Trailing stop loss check (profit-protection)
        if self._check_trailing_stop(ctx.open_trade, bar.low, bar.high, bar.now, ctx.tol):
            _log.debug(
                "[exits] trailing stop hit | bar=%s trade=%s exit=%.2f",
                bar.now, ctx.open_trade.trade_id, ctx.open_trade.exit_price,
            )
            self._close_open_trade(ctx.open_trade, ctx.open_trade.exit_time, ctx.open_trade.exit_price, ctx.open_trade.reason, config)
            return True

        # 2b. ATR trailing stop (engine-aware: trend ctx.trades use trend
        #     settings; scalp ctx.trades only when atr_trail_all_engines)
        if ctx.open_trade.atr_trail_enabled and ctx.has_atr_col:
            _atr_i = float(ctx.atr_arr[bar.i])
            if not _is_nan(_atr_i) and self._check_atr_trail(
                    ctx.open_trade, bar.low, bar.high, bar.now, _atr_i, ctx.tol):
                _log.debug(
                    "[exits] ATR trail hit | bar=%s trade=%s atr=%.2f exit=%.2f",
                    bar.now, ctx.open_trade.trade_id, _atr_i,
                    ctx.open_trade.exit_price,
                )
                self._close_open_trade(
                    ctx.open_trade, ctx.open_trade.exit_time,
                    ctx.open_trade.exit_price, ctx.open_trade.reason, config)
                return True

        # 3. Trailing target check (profit-taking trail)
        if ctx.open_trade.trailing_target_enabled:
            try:
                trail_after_tgt = parse_trail_after(
                    ctx.open_trade.trail_after_profit_pct, default=0.5
                )
                trail_dist_pct = parse_trailing_pct(
                    ctx.open_trade.trail_distance_pct,
                    field="trail_distance_pct", default=0.3,
                )
            except (TypeError, ValueError) as exc:
                _log.error(
                    "[exits] invalid trailing target config (skipped): %s", exc
                )
                return False
            if ctx.open_trade.trade_type == TradeType.BUY:
                current_profit_pct = (bar.close - ctx.open_trade.entry_price) / ctx.open_trade.entry_price if ctx.open_trade.entry_price > 0 else 0
                if current_profit_pct >= trail_after_tgt:
                    trail_distance = ctx.open_trade.entry_price * trail_dist_pct
                    new_trail = _safe_round(bar.close - trail_distance, ctx.use_decimal)
                    if ctx.open_trade.trailing_target_price is None or new_trail > ctx.open_trade.trailing_target_price:
                        ctx.open_trade.trailing_target_price = new_trail
                    if ctx.open_trade.trailing_target_price is not None and _crossed_below(bar.low, ctx.open_trade.trailing_target_price, ctx.tol):
                        _log.debug(
                            "[exits] trailing target hit (BUY) | bar=%s trade=%s "
                            "exit=%.2f",
                            bar.now, ctx.open_trade.trade_id,
                            ctx.open_trade.trailing_target_price,
                        )
                        self._close_open_trade(ctx.open_trade, bar.now, ctx.open_trade.trailing_target_price, "Trailing target", config)
                        return True
            else:
                current_profit_pct = (ctx.open_trade.entry_price - bar.close) / ctx.open_trade.entry_price if ctx.open_trade.entry_price > 0 else 0
                if current_profit_pct >= trail_after_tgt:
                    trail_distance = ctx.open_trade.entry_price * trail_dist_pct
                    new_trail = _safe_round(bar.close + trail_distance, ctx.use_decimal)
                    if ctx.open_trade.trailing_target_price is None or new_trail < ctx.open_trade.trailing_target_price:
                        ctx.open_trade.trailing_target_price = new_trail
                    if ctx.open_trade.trailing_target_price is not None and _crossed_above(bar.high, ctx.open_trade.trailing_target_price, ctx.tol):
                        _log.debug(
                            "[exits] trailing target hit (SELL) | bar=%s trade=%s "
                            "exit=%.2f",
                            bar.now, ctx.open_trade.trade_id,
                            ctx.open_trade.trailing_target_price,
                        )
                        self._close_open_trade(ctx.open_trade, bar.now, ctx.open_trade.trailing_target_price, "Trailing target", config)
                        return True
        return False
