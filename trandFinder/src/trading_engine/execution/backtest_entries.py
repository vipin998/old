"""BacktestEntriesMixin - MTF/regime signal filter and new-entry creation. Extracted verbatim from backtester.py ``run``."""
from __future__ import annotations

import logging
from .backtest_math import _is_nan
from trading_engine.models import Trade, TradeType

_log = logging.getLogger(__name__)


class BacktestEntriesMixin:
    def _bar_entry_phase(self, ctx, bar, config):
        if ctx.open_trade is None and bar.sig_val in (1.0, -1.0):
            sig_dir = int(bar.sig_val)
            transition_entry = False
            _is_trend_sig = (bar.engine_val == "trend")
            skip = False
            skip_reason = ""
            if not _is_trend_sig:
                if ctx.has_htf:
                    if ctx.htf_t_arr[bar.i] != 0 and sig_dir != ctx.htf_t_arr[bar.i]:
                        if (ctx.htf_s_arr is not None
                                and ctx.htf_s_arr[bar.i] >= ctx.mtf_veto_min
                                and ctx.htf_s_arr[bar.i] >= ctx.mtf_neutral_pass):
                            skip = True
                            skip_reason = f"htf={ctx.htf_t_arr[bar.i]} strength={ctx.htf_s_arr[bar.i]:.2f}"
                if not skip and ctx.has_htf2:
                    if ctx.htf2_t_arr[bar.i] != 0 and sig_dir != ctx.htf2_t_arr[bar.i]:
                        if (ctx.htf2_s_arr is not None
                                and ctx.htf2_s_arr[bar.i] >= ctx.mtf_veto_min
                                and ctx.htf2_s_arr[bar.i] >= ctx.mtf_neutral_pass):
                            skip = True
                            skip_reason = f"htf2={ctx.htf2_t_arr[bar.i]} strength={ctx.htf2_s_arr[bar.i]:.2f}"
                if skip and ctx.mtf_transition and ctx.has_regime:
                    # Transition pass: a strongly-confirmed fast regime can
                    # override a weak counter-anchor (half-size entry).
                    if (ctx.regime_valid_arr[bar.i]
                            and int(ctx.regime_dir_arr[bar.i]) == sig_dir
                            and float(ctx.regime_adx_arr[bar.i]) >= ctx.mtf_transition_adx
                            and float(ctx.regime_gap_arr[bar.i]) >= ctx.mtf_transition_gap):
                        skip = False
                        transition_entry = True
                        _log.debug(
                            "[entry] MTF transition pass | bar=%s sig=%d "
                            "regime_dir=%d adx=%.2f gap=%.2f (half-size entry)",
                            bar.now, sig_dir, int(ctx.regime_dir_arr[bar.i]),
                            float(ctx.regime_adx_arr[bar.i]),
                            float(ctx.regime_gap_arr[bar.i]),
                        )
            if skip:
                if not hasattr(self, '_mtf_skip_count'):
                    self._mtf_skip_count = 0
                self._mtf_skip_count += 1
                _log.debug(
                    "[entry] signal vetoed by MTF | bar=%s sig=%d %s",
                    bar.now, sig_dir, skip_reason,
                )
                return "continue"

        # ---- New entry ----
        if ctx.open_trade is None and bar.sig_val in (1.0, -1.0):
            sig = int(bar.sig_val)
            direction = TradeType.BUY if sig == 1 else TradeType.SELL
            if self._direction_loss_lock_active(ctx.trades, direction, bar.now, config):
                _log.info(
                    "[entry] loss lock skip | bar=%s direction=%s",
                    bar.now, direction.value,
                )
                print(f"  [RISK] {direction.value} entry at {bar.now} skipped: "
                      f"same-direction loss lock active")
                return "continue"
            entry = bar.entry_val
            sl = bar.sl_val
            tgt = bar.tgt_val

            entry = bar.close if _is_nan(entry) else float(entry)
            sl, tgt = self._denan_sl_tp(sl, tgt, entry, sig, config)
            sl = None if _is_nan(sl) else float(sl)
            tgt = None if _is_nan(tgt) else float(tgt)
            if bool(getattr(config, "ride_trend_mode", False)):
                # Ride mode: no fixed target, the position rides the
                # ATR trail until trail/SL/MTF-regime flip/EOD.
                tgt = None

            # Validate SL/TP sanity: skip invalid entries
            if sl is not None and tgt is not None and entry > 0:
                if sig == 1 and (sl >= entry or tgt <= entry):
                    _log.debug(
                        "[entry] invalid SL/TP skipped | bar=%s sig=BUY "
                        "entry=%.2f sl=%.2f tp=%.2f",
                        bar.now, entry, sl, tgt,
                    )
                    return "continue"  # invalid SL/TP for BUY
                if sig == -1 and (sl <= entry or tgt >= entry):
                    _log.debug(
                        "[entry] invalid SL/TP skipped | bar=%s sig=SELL "
                        "entry=%.2f sl=%.2f tp=%.2f",
                        bar.now, entry, sl, tgt,
                    )
                    return "continue"  # invalid SL/TP for SELL

            if ctx.confirm_next:
                ctx.pending = {
                    "sig": sig,
                    "trigger": entry,
                    "sl": sl,
                    "tgt": tgt,
                    "pattern": bar.pat_val,
                    "reason": bar.reason_val,
                    "is_warmup": bar.warmup_val,
                    "engine": bar.engine_val,
                    "transition": bool(transition_entry),
                    "signal_bar_high": float(bar.high),
                    "signal_bar_low": float(bar.low),
                    "signal_time": str(bar.now),
                    "pending_bars": 0,
                }
                _log.debug(
                    "[entry] pending confirmation | bar=%s sig=%d trigger=%.2f "
                    "sl=%.2f tp=%s engine=%s transition=%s",
                    bar.now, sig, entry,
                    sl if sl is not None else float("nan"),
                    tgt if tgt is not None else "-",
                    bar.engine_val, bool(transition_entry),
                )
            else:
                _entry_qty = config.quantity
                if transition_entry and ctx.mtf_transition_size > 0:
                    _entry_qty = max(1, int(round(config.quantity * ctx.mtf_transition_size)))
                    _log.debug(
                        "[entry] transition half-size | bar=%s qty=%s (%.2fx)",
                        bar.now, _entry_qty, ctx.mtf_transition_size,
                    )
                self._trade_counter += 1
                trade_id = Trade.generate_trade_id(self._session_short, self._trade_counter)
                ctx.open_trade = Trade(
                    entry_time=bar.now,
                    entry_price=entry,
                    quantity=_entry_qty,
                    trade_type=direction,
                    trade_id=trade_id,
                    stop_loss=sl,
                    target=tgt,
                    pattern=bar.pat_val,
                    reason=bar.reason_val,
                    is_warmup=bar.warmup_val,
                    entry_engine=bar.engine_val,
                )
                self._apply_trade_extras(ctx.open_trade, config)
                self._build_partial_levels(ctx.open_trade, config)
                e_cost_total, _, _ = self._compute_entry_costs(entry, _entry_qty, config)
                ctx.open_trade.entry_cost = e_cost_total
                ctx.trades.append(ctx.open_trade)
                _log.debug(
                    "[backtest] trade %s OPENED | %s qty=%s @%.2f "
                    "sl=%.2f tp=%s pattern=%s engine=%s",
                    ctx.open_trade.trade_id, direction.value, _entry_qty, entry,
                    sl if sl is not None else float("nan"),
                    tgt if tgt is not None else "-",
                    bar.pat_val, bar.engine_val,
                )
                ctx.bars_since_entry = 0
                ctx.bars_since_last_trade = 0
