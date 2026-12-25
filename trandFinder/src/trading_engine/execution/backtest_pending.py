"""BacktestPendingMixin - next-bar pending entry confirmation. Extracted verbatim from backtester.py ``run``."""
from __future__ import annotations

import logging
from .backtest_math import _crossed_above, _crossed_below, _safe_round
from trading_engine.models import Trade, TradeType

_log = logging.getLogger(__name__)


class BacktestPendingMixin:
    def _bar_pending_phase(self, ctx, bar, config):
        ctx.pending["pending_bars"] = int(ctx.pending.get("pending_bars", 0)) + 1

        # Cooldown check on confirmation bar
        if ctx.cooldown_enabled and ctx.cooldown_bars > 0 and ctx.bars_since_last_trade < ctx.cooldown_bars:
            sig_time = ctx.pending.get("signal_time", "unknown")
            _log.debug(
                "[pending] cooldown expiry | signal=%s bars_since_last=%d/%d",
                sig_time, ctx.bars_since_last_trade, ctx.cooldown_bars,
            )
            print(f"  [CONFIRMATION] Signal at {sig_time} expired: "
                  f"cooldown active ({ctx.bars_since_last_trade}/{ctx.cooldown_bars} bars since last trade)")
            ctx.pending = None
            return "continue"

        # Re-check MTF alignment at confirmation time (ALL anchors, if strong)
        # Only when confirmation_live_backtest_parity is True (match live behavior)
        if ctx.confirmation_parity:
            skip_pending = False
            _pending_engine = str(ctx.pending.get("engine", "scalp"))
            if bool(ctx.pending.get("transition", False)):
                # Transition-pass entry: keep it only while the fast
                # regime still supports the counter-anchor direction.
                if (ctx.has_regime and ctx.regime_valid_arr[bar.i]
                        and int(ctx.regime_dir_arr[bar.i]) == int(ctx.pending["sig"])):
                    pass
                else:
                    skip_pending = True
            elif _pending_engine == "trend":
                # Trend-engine entries carry their own regime gate: drop
                # the entry if the regime already flipped against it.
                if (ctx.has_regime and ctx.regime_valid_arr[bar.i]
                        and int(ctx.regime_dir_arr[bar.i]) != 0
                        and int(ctx.regime_dir_arr[bar.i]) != int(ctx.pending["sig"])):
                    skip_pending = True
            else:
                if ctx.has_htf:
                    if ctx.htf_t_arr[bar.i] != 0 and ctx.pending["sig"] != ctx.htf_t_arr[bar.i]:
                        if (ctx.htf_s_arr is not None
                                and ctx.htf_s_arr[bar.i] >= ctx.mtf_veto_min
                                and ctx.htf_s_arr[bar.i] >= ctx.mtf_neutral_pass):
                            skip_pending = True
                if not skip_pending and ctx.has_htf2:
                    if ctx.htf2_t_arr[bar.i] != 0 and ctx.pending["sig"] != ctx.htf2_t_arr[bar.i]:
                        if (ctx.htf2_s_arr is not None
                                and ctx.htf2_s_arr[bar.i] >= ctx.mtf_veto_min
                                and ctx.htf2_s_arr[bar.i] >= ctx.mtf_neutral_pass):
                            skip_pending = True
            if skip_pending:
                sig_time = ctx.pending.get("signal_time", "unknown")
                _log.debug(
                    "[pending] MTF reject at confirmation | signal=%s sig=%d engine=%s",
                    sig_time, ctx.pending["sig"], _pending_engine,
                )
                print(f"  [CONFIRMATION] Signal at {sig_time} rejected: MTF trend opposed")
                ctx.pending = None
                return "continue"

        # Timeout check
        max_bars = 1
        if ctx.confirmation_timeout == "two_bars":
            max_bars = 2
        elif ctx.confirmation_timeout == "no_timeout":
            max_bars = 999999
        if ctx.pending["pending_bars"] > max_bars:
            sig_time = ctx.pending.get("signal_time", "unknown")
            _log.debug(
                "[pending] timeout expiry | signal=%s pending_bars=%d > %d (timeout=%s)",
                sig_time, ctx.pending["pending_bars"], max_bars, ctx.confirmation_timeout,
            )
            print(f"  [CONFIRMATION] Signal at {sig_time} expired: "
                  f"next bar(s) did not breach trigger level (timeout={ctx.confirmation_timeout})")
            ctx.pending = None
            return "continue"

        # Determine entry price based on ctx.confirmation_entry_mode
        confirmed = False
        entry_price = None

        if ctx.confirmation_entry_mode == "next_bar_open":
            entry_price = bar.open_price
            confirmed = True

        elif ctx.confirmation_entry_mode == "next_bar_close":
            entry_price = bar.close
            confirmed = True

        elif ctx.confirmation_entry_mode == "trigger_breach":
            trigger_pct = ctx.confirmation_trigger_pct / 100.0
            if ctx.pending["sig"] == 1:
                signal_high = float(ctx.pending.get("signal_bar_high", bar.high))
                trigger = _safe_round(signal_high * (1.0 + trigger_pct), ctx.use_decimal)
                if _crossed_above(bar.open_price, trigger, ctx.tol):
                    entry_price = trigger
                    confirmed = True
                elif _crossed_above(bar.high, trigger, ctx.tol):
                    entry_price = trigger
                    confirmed = True
            else:
                signal_low = float(ctx.pending.get("signal_bar_low", bar.low))
                trigger = _safe_round(signal_low * (1.0 - trigger_pct), ctx.use_decimal)
                if _crossed_below(bar.open_price, trigger, ctx.tol):
                    entry_price = trigger
                    confirmed = True
                elif _crossed_below(bar.low, trigger, ctx.tol):
                    entry_price = trigger
                    confirmed = True

        else:
            # Legacy fallback: enter when bar crosses trigger price
            if ctx.pending["sig"] == 1:
                if _crossed_above(bar.high, ctx.pending["trigger"], ctx.tol):
                    entry_price = ctx.pending["trigger"]
                    confirmed = True
            else:
                if _crossed_below(bar.low, ctx.pending["trigger"], ctx.tol):
                    entry_price = ctx.pending["trigger"]
                    confirmed = True

        if not confirmed:
            _log.debug(
                "[pending] not confirmed yet | signal=%s mode=%s pending_bars=%d",
                ctx.pending.get("signal_time", "unknown"),
                ctx.confirmation_entry_mode, ctx.pending["pending_bars"],
            )
            return "continue"

        direction = TradeType.BUY if ctx.pending["sig"] == 1 else TradeType.SELL
        _log.debug(
            "[pending] confirmed | signal=%s bar=%s mode=%s entry=%.2f dir=%s",
            ctx.pending.get("signal_time", "unknown"), bar.now,
            ctx.confirmation_entry_mode, entry_price, direction.value,
        )
        if self._direction_loss_lock_active(ctx.trades, direction, bar.now, config):
            _log.info(
                "[pending] loss lock skip | bar=%s direction=%s",
                bar.now, direction.value,
            )
            print(f"  [RISK] {direction.value} entry at {bar.now} skipped: "
                  f"same-direction loss lock active")
            ctx.pending = None
            return "continue"
        sl_pending = ctx.pending["sl"]
        tgt_pending = ctx.pending["tgt"]
        sl_pending, tgt_pending = self._denan_sl_tp(
            sl_pending, tgt_pending, entry_price,
            1 if direction == TradeType.BUY else -1, config)
        if bool(getattr(config, "ride_trend_mode", False)):
            # Ride mode: no fixed target, the position rides the
            # ATR trail until trail/SL/MTF-regime flip/EOD.
            tgt_pending = None
        _pending_engine = str(ctx.pending.get("engine", "scalp"))
        _entry_qty = config.quantity
        if ctx.pending.get("transition", False) and ctx.mtf_transition_size > 0:
            _entry_qty = max(1, int(round(config.quantity * ctx.mtf_transition_size)))
            _log.debug(
                "[pending] transition half-size | bar=%s qty=%s (%.2fx)",
                bar.now, _entry_qty, ctx.mtf_transition_size,
            )
        self._trade_counter += 1
        trade_id = Trade.generate_trade_id(self._session_short, self._trade_counter)
        ctx.open_trade = Trade(
            entry_time=bar.now,
            entry_price=entry_price,
            quantity=_entry_qty,
            trade_type=direction,
            trade_id=trade_id,
            stop_loss=sl_pending,
            target=tgt_pending,
            pattern=ctx.pending.get("pattern", ""),
            reason=ctx.pending.get("reason", ""),
            is_warmup=ctx.pending.get("is_warmup", False),
            entry_engine=_pending_engine,
        )
        self._apply_trade_extras(ctx.open_trade, config)
        self._build_partial_levels(ctx.open_trade, config)
        e_cost_total, _, _ = self._compute_entry_costs(entry_price, _entry_qty, config)
        ctx.open_trade.entry_cost = e_cost_total
        ctx.trades.append(ctx.open_trade)
        _log.debug(
            "[backtest] trade %s OPENED (confirmed) | %s qty=%s @%.2f "
            "sl=%.2f tp=%s pattern=%s engine=%s",
            ctx.open_trade.trade_id, direction.value, _entry_qty, entry_price,
            sl_pending if sl_pending is not None else float("nan"),
            tgt_pending if tgt_pending is not None else "-",
            ctx.pending.get("pattern", ""), _pending_engine,
        )
        ctx.bars_since_entry = 0
        ctx.bars_since_last_trade = 0
        ctx.pending = None
        return "continue"
