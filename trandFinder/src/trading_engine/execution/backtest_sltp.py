"""BacktestSltpMixin - per-bar SL/TP resolution, multi-TP, stagnation and flip exits. Extracted verbatim from backtester.py ``run``."""
from __future__ import annotations

import logging
from .backtest_math import (_crossed_above, _crossed_below, _is_gap_bar,
                           _near_miss, _resolve_multi_tp_gap,
                           _resolve_same_bar_sl_tp, _safe_round,
                           _same_bar_sl_tp_warning)
from trading_engine.models import TradeType

_log = logging.getLogger(__name__)


class BacktestSltpMixin:
    def _bar_sltp_phase(self, ctx, bar, config):
        # 4. Stop loss check (original SL or breakeven SL) — with
        #    same-bar SL+TP resolution if both fire
        effective_sl = ctx.open_trade.stop_loss
        if ctx.open_trade.breakeven_triggered and ctx.open_trade.breakeven_stop_price is not None:
            if ctx.open_trade.trade_type == TradeType.BUY:
                effective_sl = max(ctx.open_trade.stop_loss, ctx.open_trade.breakeven_stop_price) if ctx.open_trade.stop_loss is not None else ctx.open_trade.breakeven_stop_price
            else:
                effective_sl = min(ctx.open_trade.stop_loss, ctx.open_trade.breakeven_stop_price) if ctx.open_trade.stop_loss is not None else ctx.open_trade.breakeven_stop_price

        if ctx.open_trade.trade_type == TradeType.BUY:
            sl_hit = effective_sl is not None and _crossed_below(bar.low, effective_sl, ctx.tol)
            tp_hit = ctx.open_trade.target is not None and _crossed_above(bar.high, ctx.open_trade.target, ctx.tol)
            tp_hit_orig = tp_hit
            if sl_hit or tp_hit:
                _log.debug(
                    "[sltp] BUY check | bar=%s trade=%s low=%.2f high=%.2f "
                    "sl=%.2f(hit=%s) tp=%s(hit=%s)",
                    bar.now, ctx.open_trade.trade_id, bar.low, bar.high,
                    effective_sl if effective_sl is not None else float("nan"), sl_hit,
                    ctx.open_trade.target if ctx.open_trade.target is not None else "-", tp_hit,
                )
            if ctx.log_near_miss and not sl_hit and effective_sl is not None:
                if _near_miss(bar.low, effective_sl, ctx.tol):
                    print(f"  [NEAR-MISS SL] BUY low={bar.low:.2f} sl={effective_sl:.2f} diff={abs(bar.low - effective_sl):.4f}")
            if ctx.log_near_miss and not tp_hit and ctx.open_trade.target is not None:
                if _near_miss(bar.high, ctx.open_trade.target, ctx.tol):
                    print(f"  [NEAR-MISS TP] BUY high={bar.high:.2f} tp={ctx.open_trade.target:.2f} diff={abs(bar.high - ctx.open_trade.target):.4f}")
            sl_hit, tp_hit = _resolve_same_bar_sl_tp(
                sl_hit, tp_hit, ctx.exit_resolution, bar.close, effective_sl,
                ctx.open_trade.target, high=bar.high, low=bar.low, close=bar.close)
            if bool(getattr(config, "log_same_bar_sl_tp", True)):
                _same_bar_sl_tp_warning(sl_hit, tp_hit, bar.high, bar.low, effective_sl, ctx.open_trade.target)
            if ctx.exit_resolution == "neutral" and sl_hit and tp_hit_orig:
                mid_price = round((float(effective_sl) + float(ctx.open_trade.target)) / 2, 2)
                _log.debug(
                    "[sltp] neutral same-bar exit | bar=%s trade=%s mid=%.2f",
                    bar.now, ctx.open_trade.trade_id, mid_price,
                )
                self._close_open_trade(ctx.open_trade, bar.now, mid_price, "Target+SL (neutral)", config)
                ctx.open_trade = None
                return "continue"
            if ctx.exit_resolution == "split" and sl_hit and tp_hit and not ctx.open_trade.targets:
                tp_qty = max(1, ctx.open_trade.quantity // 2)
                tp_costs = self._compute_exit_costs(ctx.open_trade.target, tp_qty, config)
                _log.debug(
                    "[sltp] split same-bar exit | bar=%s trade=%s tp_qty=%d",
                    bar.now, ctx.open_trade.trade_id, tp_qty,
                )
                ctx.open_trade.close_partial(ctx.open_trade.target, tp_qty, bar.now, "Split-TP",
                                         tp_costs[1], tp_costs[2])
                ctx.open_trade.target_hit = True
                ctx.open_trade.target_hit_time = bar.now
                ctx.open_trade.target_hit_price = ctx.open_trade.target
                self._close_open_trade(ctx.open_trade, bar.now, effective_sl, "Stop loss", config)
                ctx.open_trade = None
                return "continue"
            if tp_hit and not ctx.open_trade.targets:
                _log.debug(
                    "[sltp] TP exit | bar=%s trade=%s exit=%.2f",
                    bar.now, ctx.open_trade.trade_id, ctx.open_trade.target,
                )
                self._close_open_trade(ctx.open_trade, bar.now, ctx.open_trade.target, "Target", config)
                ctx.open_trade.target_hit = True
                ctx.open_trade.target_hit_time = bar.now
                ctx.open_trade.target_hit_price = ctx.open_trade.target
                ctx.open_trade = None
                return "continue"
            if sl_hit:
                _log.debug(
                    "[sltp] SL exit | bar=%s trade=%s exit=%.2f",
                    bar.now, ctx.open_trade.trade_id, effective_sl,
                )
                self._close_open_trade(ctx.open_trade, bar.now, effective_sl, "Stop loss", config)
                ctx.open_trade = None
                return "continue"
        else:
            sl_hit = effective_sl is not None and _crossed_above(bar.high, effective_sl, ctx.tol)
            tp_hit = ctx.open_trade.target is not None and _crossed_below(bar.low, ctx.open_trade.target, ctx.tol)
            tp_hit_orig = tp_hit
            if sl_hit or tp_hit:
                _log.debug(
                    "[sltp] SELL check | bar=%s trade=%s low=%.2f high=%.2f "
                    "sl=%.2f(hit=%s) tp=%s(hit=%s)",
                    bar.now, ctx.open_trade.trade_id, bar.low, bar.high,
                    effective_sl if effective_sl is not None else float("nan"), sl_hit,
                    ctx.open_trade.target if ctx.open_trade.target is not None else "-", tp_hit,
                )
            if ctx.log_near_miss and not sl_hit and effective_sl is not None:
                if _near_miss(bar.high, effective_sl, ctx.tol):
                    print(f"  [NEAR-MISS SL] SELL high={bar.high:.2f} sl={effective_sl:.2f} diff={abs(bar.high - effective_sl):.4f}")
            if ctx.log_near_miss and not tp_hit and ctx.open_trade.target is not None:
                if _near_miss(bar.low, ctx.open_trade.target, ctx.tol):
                    print(f"  [NEAR-MISS TP] SELL low={bar.low:.2f} tp={ctx.open_trade.target:.2f} diff={abs(bar.low - ctx.open_trade.target):.4f}")
            sl_hit, tp_hit = _resolve_same_bar_sl_tp(
                sl_hit, tp_hit, ctx.exit_resolution, bar.close, effective_sl,
                ctx.open_trade.target, high=bar.high, low=bar.low, close=bar.close)
            if bool(getattr(config, "log_same_bar_sl_tp", True)):
                _same_bar_sl_tp_warning(sl_hit, tp_hit, bar.high, bar.low, effective_sl, ctx.open_trade.target)
            if ctx.exit_resolution == "neutral" and sl_hit and tp_hit_orig:
                mid_price = round((float(effective_sl) + float(ctx.open_trade.target)) / 2, 2)
                _log.debug(
                    "[sltp] neutral same-bar exit | bar=%s trade=%s mid=%.2f",
                    bar.now, ctx.open_trade.trade_id, mid_price,
                )
                self._close_open_trade(ctx.open_trade, bar.now, mid_price, "Target+SL (neutral)", config)
                ctx.open_trade = None
                return "continue"
            if ctx.exit_resolution == "split" and sl_hit and tp_hit and not ctx.open_trade.targets:
                tp_qty = max(1, ctx.open_trade.quantity // 2)
                tp_costs = self._compute_exit_costs(ctx.open_trade.target, tp_qty, config)
                _log.debug(
                    "[sltp] split same-bar exit | bar=%s trade=%s tp_qty=%d",
                    bar.now, ctx.open_trade.trade_id, tp_qty,
                )
                ctx.open_trade.close_partial(ctx.open_trade.target, tp_qty, bar.now, "Split-TP",
                                         tp_costs[1], tp_costs[2])
                ctx.open_trade.target_hit = True
                ctx.open_trade.target_hit_time = bar.now
                ctx.open_trade.target_hit_price = ctx.open_trade.target
                self._close_open_trade(ctx.open_trade, bar.now, effective_sl, "Stop loss", config)
                ctx.open_trade = None
                return "continue"
            if tp_hit and not ctx.open_trade.targets:
                _log.debug(
                    "[sltp] TP exit | bar=%s trade=%s exit=%.2f",
                    bar.now, ctx.open_trade.trade_id, ctx.open_trade.target,
                )
                self._close_open_trade(ctx.open_trade, bar.now, ctx.open_trade.target, "Target", config)
                ctx.open_trade.target_hit = True
                ctx.open_trade.target_hit_time = bar.now
                ctx.open_trade.target_hit_price = ctx.open_trade.target
                ctx.open_trade = None
                return "continue"
            if sl_hit:
                _log.debug(
                    "[sltp] SL exit | bar=%s trade=%s exit=%.2f",
                    bar.now, ctx.open_trade.trade_id, effective_sl,
                )
                self._close_open_trade(ctx.open_trade, bar.now, effective_sl, "Stop loss", config)
                ctx.open_trade = None
                return "continue"

        # 5. Target / partial exit check
        if ctx.open_trade.targets:
            any_hit = False
            targets_hit_this_bar = []

            for tgt in ctx.open_trade.targets:
                if tgt["hit"]:
                    continue
                hit = False
                if ctx.open_trade.trade_type == TradeType.BUY:
                    if tgt["price"] is not None and _crossed_above(bar.high, tgt["price"], ctx.tol):
                        hit = True
                else:
                    if tgt["price"] is not None and _crossed_below(bar.low, tgt["price"], ctx.tol):
                        hit = True
                if hit:
                    tgt_quantity = tgt.get("quantity", max(1, round(ctx.open_trade.quantity * tgt["fraction"])))
                    targets_hit_this_bar.append({
                        "level": tgt["level"],
                        "price": tgt["price"],
                        "quantity": tgt_quantity,
                    })
                    any_hit = True

            # Gap-aware multi-TP resolution: if multiple TPs hit same bar and
            # bar is a gap, apply gap resolution policy.
            gap_detected = False
            gap_resolved = False
            if any_hit and len(targets_hit_this_bar) >= 2:
                gap_detected = _is_gap_bar(bar.open_price, ctx.prev_close_actual, ctx.tp_gap_threshold_pct)
                if gap_detected and ctx.tp_gap_alert_enabled:
                    tp_prices = [t["price"] for t in targets_hit_this_bar]
                    opener = bar.open_price
                    close_v = ctx.prev_close_actual or 0
                    direction_str = "UP" if bar.open_price > (ctx.prev_close_actual or 0) else "DOWN"
                    _log.warning(
                        "[sltp] gap bar multi-TP | bar=%s dir=%s open=%.2f prev_close=%.2f "
                        "tps=%s resolution=%s",
                        bar.now, direction_str, opener, close_v, tp_prices,
                        ctx.multi_tp_gap_resolution,
                    )
                    print(f"  [GAP-ALERT] Gap {direction_str} bar at {bar.now} | "
                          f"open={opener:.2f} prev_close={close_v:.2f} | "
                          f"Both TPs ({tp_prices}) hit -> "
                          f"resolution={ctx.multi_tp_gap_resolution}")

                resolved = _resolve_multi_tp_gap(
                    ctx.open_trade.trade_type, targets_hit_this_bar,
                    bar.open_price, bar.close, gap_detected, config,
                )
                if resolved is not None:
                    gap_resolved = True
                    _log.debug(
                        "[sltp] gap resolution applied | bar=%s trade=%s exits=%s",
                        bar.now, ctx.open_trade.trade_id, resolved,
                    )
                    for level_label, exit_pr, qty in resolved:
                        if isinstance(level_label, str) and level_label == "GAP_ALL":
                            actual_qty = min(qty, ctx.open_trade.remaining_quantity)
                            self._close_open_trade(
                                ctx.open_trade, bar.now, exit_pr,
                                f"Gap-jumped targets: all filled at {exit_pr:.2f}", config,
                            )
                            ctx.open_trade.target_hit = True
                            ctx.open_trade.target_hit_time = bar.now
                            ctx.open_trade.target_hit_price = exit_pr
                            self._mark_target_hit(ctx.open_trade, "GAP_ALL")
                            ctx.open_trade = None
                            break
                        else:
                            actual_qty = min(qty, ctx.open_trade.remaining_quantity)
                            if actual_qty > 0:
                                self._apply_partial_exit(
                                    ctx.open_trade, level_label, bar.now, exit_pr, actual_qty, config,
                                )
                                self._mark_target_hit(ctx.open_trade, level_label)
                                if not ctx.open_trade.target_hit:
                                    ctx.open_trade.target_hit = True
                                    ctx.open_trade.target_hit_time = bar.now
                                    ctx.open_trade.target_hit_price = exit_pr

                    if ctx.open_trade is None:
                        return "continue"

                    next_targets = [t for t in ctx.open_trade.targets if not t.get("hit", False)]
                    if next_targets:
                        ctx.open_trade.target = next_targets[0]["price"]

            # Standard sequential exits: for single TP, non-gap multi-TP, or
            # when gap resolution does not apply.
            if not gap_resolved and ctx.open_trade is not None and any_hit:
                exits_applied = 0
                for tgt_hit in targets_hit_this_bar:
                    if ctx.max_partial_exits_per_bar > 0 and exits_applied >= ctx.max_partial_exits_per_bar:
                        continue
                    actual_qty = min(tgt_hit["quantity"], ctx.open_trade.remaining_quantity)
                    if actual_qty > 0:
                        self._apply_partial_exit(
                            ctx.open_trade, tgt_hit["level"], bar.now,
                            tgt_hit["price"], actual_qty, config,
                        )
                        self._mark_target_hit(ctx.open_trade, tgt_hit["level"])
                        if not ctx.open_trade.target_hit:
                            ctx.open_trade.target_hit = True
                            ctx.open_trade.target_hit_time = bar.now
                            ctx.open_trade.target_hit_price = tgt_hit["price"]
                        exits_applied += 1

            if ctx.open_trade is not None and any_hit:
                next_targets = [t for t in ctx.open_trade.targets if not t.get("hit", False)]
                if next_targets:
                    ctx.open_trade.target = next_targets[0]["price"]

                next_targets = [t for t in ctx.open_trade.targets if not t.get("hit", False)]
                if next_targets:
                    ctx.open_trade.target = next_targets[0]["price"]

                if ctx.open_trade.trailing_stop_enabled and bool(getattr(config, "trailing_log_on_partial", True)):
                    trail = ctx.open_trade.trailing_stop_price
                    rem = ctx.open_trade.remaining_quantity
                    if trail is not None:
                        cur = bar.high if ctx.open_trade.trade_type == TradeType.BUY else bar.low
                        print(f"  [TRAIL] Partial exit: remaining_qty={rem}, "
                              f"trailing_SL={trail:.2f}, price_dist={abs(cur - trail):.2f}")
                    else:
                        print(f"  [TRAIL] Partial exit: remaining_qty={rem}, "
                              f"trailing_SL=not yet activated")

            if any_hit and all(t["hit"] for t in ctx.open_trade.targets) and ctx.open_trade.partial_exits:
                total_qty = sum(pe["quantity"] for pe in ctx.open_trade.partial_exits)
                weighted_price = sum(pe["exit_price"] * pe["quantity"] for pe in ctx.open_trade.partial_exits) / total_qty if total_qty else bar.close
                _log.debug(
                    "[sltp] all partial levels filled | bar=%s trade=%s "
                    "weighted=%.2f lots=%d",
                    bar.now, ctx.open_trade.trade_id, weighted_price,
                    len(ctx.open_trade.partial_exits),
                )
                self._close_open_trade(ctx.open_trade, ctx.open_trade.partial_exits[-1]["exit_time"], weighted_price, "Partial targets", config)
                ctx.open_trade.target_hit = True
                ctx.open_trade.target_hit_time = ctx.open_trade.exit_time
                ctx.open_trade.target_hit_price = weighted_price
                ctx.open_trade = None
                return "continue"

        # 6. Stagnation exit: bar.close if trade has been open too many bars
        if ctx.open_trade is not None:
            stag_enabled = bool(getattr(config, "stagnation_exit_enabled", False))
            if stag_enabled:
                tf_str = getattr(config, "timeframe", None)
                tf_val = tf_str.value if hasattr(tf_str, "value") else str(tf_str) if tf_str else ""
                stag_bars_cfg = getattr(config, "stagnation_bars_by_tf", {})
                max_bars = int(stag_bars_cfg.get(tf_val, getattr(config, "stagnation_bars", 5)))
                if max_bars > 0 and ctx.bars_since_entry >= max_bars:
                    _log.debug(
                        "[sltp] stagnation exit | bar=%s trade=%s bars_since_entry=%d >= %d",
                        bar.now, ctx.open_trade.trade_id, ctx.bars_since_entry, max_bars,
                    )
                    self._close_open_trade(ctx.open_trade, bar.now, bar.close, "Stagnation exit", config)
                    ctx.open_trade = None
                    return "continue"

        # 7. MTF trend flip exit: bar.close if a higher timeframe trend has
        #    reversed against the open position.
        if ctx.open_trade is not None:
            sig_dir = 1 if ctx.open_trade.trade_type == TradeType.BUY else -1
            flip = False
            if ctx.has_htf:
                if ctx.htf_t_arr[bar.i] != 0 and sig_dir != ctx.htf_t_arr[bar.i]:
                    if ctx.htf_s_arr is not None and ctx.htf_s_arr[bar.i] >= ctx.mtf_veto_min:
                        flip = True
            if not flip and ctx.has_htf2:
                if ctx.htf2_t_arr[bar.i] != 0 and sig_dir != ctx.htf2_t_arr[bar.i]:
                    if ctx.htf2_s_arr is not None and ctx.htf2_s_arr[bar.i] >= ctx.mtf_veto_min:
                        flip = True
            if flip:
                _log.debug(
                    "[sltp] MTF trend flip exit | bar=%s trade=%s sig_dir=%d",
                    bar.now, ctx.open_trade.trade_id, sig_dir,
                )
                self._close_open_trade(ctx.open_trade, bar.now, bar.close, "MTF trend flip", config)
                ctx.open_trade = None
                return "continue"

        # 7b. Regime flip exit: bar.close a trend-engine trade when the
        #     5-minute regime turns against it. This is the hard exit
        #     that stops the trend trade from giving back its gains.
        if (ctx.open_trade is not None and ctx.has_regime
                and bool(getattr(config, "trend_exit_on_regime_flip", True))):
            _engine = getattr(ctx.open_trade, "entry_engine", "") or "scalp"
            if _engine == "trend" and ctx.regime_valid_arr[bar.i]:
                _r_dir = int(ctx.regime_dir_arr[bar.i])
                _sig_dir = 1 if ctx.open_trade.trade_type == TradeType.BUY else -1
                if _r_dir != 0 and _r_dir != _sig_dir:
                    _log.debug(
                        "[sltp] regime flip exit | bar=%s trade=%s regime_dir=%d sig_dir=%d",
                        bar.now, ctx.open_trade.trade_id, _r_dir, _sig_dir,
                    )
                    self._close_open_trade(ctx.open_trade, bar.now, bar.close, "Regime flip", config)
                    ctx.open_trade = None
                    return "continue"
