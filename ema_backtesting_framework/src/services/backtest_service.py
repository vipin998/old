import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.models import Trade, TradeType
from .column_registry import validate_no_column_collisions
from .pandas_guard import validate_signals_dataframe, validate_no_nan
from .session_manager import get_session_short

MIN_MTF_STRENGTH = 0.55

_TIMEFRAME_MINUTES = {
    "1min": 1, "2min": 2, "3min": 3, "5min": 5, "10min": 10,
    "15min": 15, "30min": 30, "1h": 60, "4h": 240, "1d": 1440,
}


def _timeframe_minutes(config) -> int:
    tf = getattr(config, "timeframe", None)
    if tf is None:
        return 1
    tf_str = tf.value if hasattr(tf, "value") else str(tf)
    return _TIMEFRAME_MINUTES.get(tf_str, 1)


# Built-in minimum bars per timeframe (keyed by minutes). These are merged with
# the user-configurable ``tf_min_bars`` so TFs not explicitly listed still get a
# sensible floor. Daily (1440) is included for the "1D" key.
_DEFAULT_TF_MIN_BARS = {
    1: 100, 2: 60, 3: 45, 5: 30, 10: 20,
    15: 15, 30: 10, 60: 5, 240: 3, 1440: 2,
}


def _normalize_tf_min_bar_key(key) -> int:
    """Map a tf_min_bars dict key (int minutes or a daily string) to minutes."""
    if isinstance(key, bool):
        return 0
    if isinstance(key, int):
        return int(key)
    s = str(key).strip().lower()
    if s in ("1d", "d1", "daily", "day", "d"):
        return 1440
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return 0


def _tf_min_bars(config, tf_minutes) -> int:
    """Return the minimum bar count required for a timeframe to be meaningful.

    The user's ``tf_min_bars`` overrides built-in defaults; unknown keys are
    ignored. Unlisted timeframes fall back to a per-minute heuristic floor.
    """
    tf_minutes = max(1, int(tf_minutes))
    table = dict(_DEFAULT_TF_MIN_BARS)
    cfg = getattr(config, "tf_min_bars", None) or {}
    if isinstance(cfg, dict):
        for key, val in cfg.items():
            minutes = _normalize_tf_min_bar_key(key)
            if minutes > 0:
                try:
                    table[minutes] = max(1, int(val))
                except (TypeError, ValueError):
                    continue
    if tf_minutes in table:
        return int(table[tf_minutes])
    # Fallback heuristic: smaller bars need more samples; never below 2.
    return max(2, 100 // tf_minutes)


def _parse_hhmm(value, default):
    try:
        return datetime.strptime(str(value or default), "%H:%M").time()
    except Exception:
        return datetime.strptime(default, "%H:%M").time()


def _expected_bars_per_session(config, tf_minutes):
    session_open = _parse_hhmm(getattr(config, "session_open_time", "09:15"), "09:15")
    session_close = _parse_hhmm(getattr(config, "session_close_time", "15:30"), "15:30")
    open_min = session_open.hour * 60 + session_open.minute
    close_min = session_close.hour * 60 + session_close.minute
    session_min = max(close_min - open_min, 1)
    if session_min % tf_minutes != 0:
        return None  # only exact divisors produce a reliable expected count
    return session_min // tf_minutes


def _build_eod_exit_mask(dt_arr, n, eod_exit_mode, eod_bars_before_end,
                         tf_minutes, session_open_time, session_close_time,
                         eod_time_obj):
    """Return a boolean mask (length n) marking bars that trigger an EOD exit."""
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    eod_bars_before_end = max(int(eod_bars_before_end), 0)

    if eod_exit_mode == "timestamp_check":
        if eod_time_obj is None:
            return mask
        for i, ts in enumerate(dt_arr):
            try:
                if ts.time() >= eod_time_obj:
                    mask[i] = True
            except Exception:
                pass
        return mask

    if eod_exit_mode == "bar_count":
        expected = _expected_bars_per_session_from_times(
            session_open_time, session_close_time, tf_minutes)
        if expected is None or expected <= 0:
            return mask
        cur_date = None
        pos = 0
        for i, ts in enumerate(dt_arr):
            try:
                d = ts.date()
            except Exception:
                continue
            if d != cur_date:
                cur_date = d
                pos = 0
            if pos == expected - 1 - eod_bars_before_end:
                mask[i] = True
            pos += 1
        return mask

    # bar_close (default): the session's last bar is detected by a date change;
    # the final bar of the dataset is also treated as a session end.
    for i in range(n - 1):
        try:
            if dt_arr[i].date() != dt_arr[i + 1].date():
                exit_i = i - eod_bars_before_end
                if 0 <= exit_i < n:
                    mask[exit_i] = True
        except Exception:
            pass
    exit_i = (n - 1) - eod_bars_before_end
    if 0 <= exit_i < n:
        mask[exit_i] = True
    return mask


def _expected_bars_per_session_from_times(session_open_time, session_close_time, tf_minutes):
    session_open = _parse_hhmm(session_open_time, "09:15")
    session_close = _parse_hhmm(session_close_time, "15:30")
    open_min = session_open.hour * 60 + session_open.minute
    close_min = session_close.hour * 60 + session_close.minute
    session_min = max(close_min - open_min, 1)
    if session_min % tf_minutes != 0:
        return None
    return session_min // tf_minutes


def _validate_session_bar_counts(dt_arr, expected):
    """Log a warning if the per-session bar count differs from expected by >5%."""
    if expected is None or expected <= 0 or len(dt_arr) == 0:
        return
    counts = []
    cur_date = None
    cur = 0
    for ts in dt_arr:
        try:
            d = ts.date()
        except Exception:
            continue
        if d != cur_date:
            if cur_date is not None:
                counts.append(cur)
            cur_date = d
            cur = 1
        else:
            cur += 1
    if cur_date is not None:
        counts.append(cur)

    if not counts:
        return

    # Ignore the last (possibly partial) session when comparing against a full
    # session's expected count; use the median of prior full sessions.
    prior = counts[:-1] if len(counts) > 1 else counts
    if not prior:
        return
    median = sorted(prior)[len(prior) // 2]
    if median <= 0:
        return
    diff_pct = abs(median - expected) / expected * 100.0
    if diff_pct > 5.0:
        print(f"  [EOD] Session bar-count validation: median={median} bars/session "
              f"vs expected={expected} ({diff_pct:.1f}% off) -- session detection "
              f"may be wrong")



def _is_nan(value):
    return value is None or (isinstance(value, (float, np.floating)) and (math.isnan(float(value)) or value != value))


def _crossed_below(bar_price, level, tol):
    """True if bar_price dropped to or below level, with floating-point tolerance."""
    if level is None or bar_price is None:
        return False
    return float(bar_price) <= float(level) + float(tol)


def _crossed_above(bar_price, level, tol):
    """True if bar_price rose to or above level, with floating-point tolerance."""
    if level is None or bar_price is None:
        return False
    return float(bar_price) >= float(level) - float(tol)


def _near_miss(bar_price, level, tol, near_miss_margin=0.10):
    """True if price was within near_miss_margin of level but didn't cross it."""
    if level is None or bar_price is None:
        return False
    diff = abs(float(bar_price) - float(level))
    return tol < diff < near_miss_margin


def _resolve_same_bar_sl_tp(sl_hit, tp_hit, resolution, open_price, sl_level,
                           tp_level, high=None, low=None, close=None):
    """When both SL and TP fire on the same bar, resolve which wins.

    resolution modes:
      "most_conservative" / "conservative" → SL wins always
      "optimistic" → TP wins always
      "ohlc_chronological" → closer to open hits first (proximity heuristic)
      "ohlc_traversal" → simulate bar path (bull: O→L→H→C, bear: O→H→L→C)
      "neutral" → exit at (sl + tp) / 2 midpoint (returns sl_hit=True, tp_hit=False)
      "split" → 50% each (returns sl_hit=True, tp_hit=True — caller handles partials)
    """
    if not (sl_hit and tp_hit):
        return sl_hit, tp_hit

    res = str(resolution or "most_conservative")

    if res in ("most_conservative", "conservative"):
        return True, False

    if res == "optimistic":
        return False, True

    if res == "neutral" and sl_level is not None and tp_level is not None:
        return True, False

    if res == "split":
        return True, True

    if res == "ohlc_traversal" and open_price is not None:
        if high is not None and low is not None and close is not None:
            if float(close) >= float(open_price):
                if float(sl_level or 0) < float(tp_level or 0):
                    return True, False
                else:
                    return False, True
            else:
                if float(tp_level or 0) < float(sl_level or 0):
                    return True, False
                else:
                    return False, True

    if res == "ohlc_chronological" and open_price is not None:
        dist_sl = abs(float(open_price) - float(sl_level)) if sl_level is not None else float("inf")
        dist_tp = abs(float(open_price) - float(tp_level)) if tp_level is not None else float("inf")
        if dist_sl < dist_tp:
            return True, False
        else:
            return False, True

    return True, False


def _same_bar_sl_tp_warning(sl_hit, tp_hit, high, low, sl_level, tp_level):
    """Log a warning when both SL and TP are breached on the same bar."""
    if sl_hit and tp_hit:
        print(f"  [SAME-BAR SL+TP] Bar range [{low:.2f}-{high:.2f}] spans "
              f"both SL={sl_level:.2f} and TP={tp_level:.2f} -- "
              f"stops may be too tight for this timeframe's volatility.")


def _safe_round(price, use_decimal):
    """Round price to 2 decimal places if use_decimal is enabled."""
    if price is None:
        return None
    if use_decimal:
        return round(float(price), 2)
    return float(price)


def apply_slippage(price, direction, qty, slippage_pct):
    """Return the directionally-adjusted fill price for one order.

    Buys fill higher (pay more), sells fill lower (receive less). ``qty`` is
    accepted for signature parity but the percentage adjustment is per-unit —
    total slippage cost for the order is ``price * slippage_pct * qty``.
    """
    if price is None:
        return None
    pct = float(slippage_pct or 0.0)
    d = str(direction).lower()
    if d in ("buy", "long", "1"):
        return float(price) * (1.0 + pct)
    return float(price) * (1.0 - pct)


def _is_gap_bar(open_price, prev_close, threshold_pct):
    """True if bar.open is >= threshold_pct% away from prev_bar.close (gap up/down)."""
    if open_price is None or prev_close is None or prev_close <= 0:
        return False
    gap_ratio = abs(float(open_price) - float(prev_close)) / float(prev_close)
    return gap_ratio >= float(threshold_pct)


def _resolve_multi_tp_gap(trade_type, targets_hit, open_price, close, gap_detected, config):
    """Resolve multiple TP levels hit on a gap bar.

    Returns list of (level, exit_price, quantity) tuples, or None
    if standard sequential processing should apply.
    Only applies gap-specific resolution when gap_detected is True.
    """
    if not targets_hit or len(targets_hit) < 2:
        return None

    resolution = str(getattr(config, "multi_tp_gap_resolution", "fill_at_first_available") or "fill_at_first_available")
    max_per_bar = int(getattr(config, "max_partial_exits_per_bar", 1) or 1)

    # Gap-specific resolution: only apply when a gap is detected
    if not gap_detected:
        # Non-gap same-bar multi-TP: respect max_partial_exits_per_bar
        if max_per_bar <= 0:
            max_per_bar = len(targets_hit)
        return [(t["level"], t["price"], t["quantity"]) for t in targets_hit[:max_per_bar]]

    # Gap detected: apply gap resolution policy
    if resolution == "fill_at_first_available":
        fill_price = open_price if open_price is not None else close
        total_qty = sum(t["quantity"] for t in targets_hit)
        return [("GAP_ALL", fill_price, total_qty)]

    if resolution == "sequential":
        if max_per_bar >= len(targets_hit):
            return [(t["level"], t["price"], t["quantity"]) for t in targets_hit]
        else:
            return [(t["level"], t["price"], t["quantity"]) for t in targets_hit[:max_per_bar]]

    if resolution == "ignore_gap":
        return [(t["level"], t["price"], t["quantity"]) for t in targets_hit]

    return None


class BacktestService:
    def __init__(self, strategy):
        self.strategy = strategy
        self._lookahead_checked = False
        self._trade_counter = 0
        self._session_short = get_session_short() or "0000"

    def reset(self):
        self._lookahead_checked = False
        if hasattr(self, "_mtf_skip_count"):
            del self._mtf_skip_count

    def _validate_no_lookahead(self, df, config):
        if self._lookahead_checked:
            return
        if not bool(getattr(config, "lookahead_check_enabled", False)):
            return
        self._lookahead_checked = True

        htf_cols = [c for c in ("htf_trend", "htf2_trend") if c in df.columns]
        if not htf_cols:
            return

        parity = bool(getattr(config, "htf_backtest_live_parity", True))
        lag = int(getattr(config, "htf_lag_bars", 1)) if parity else 0
        lookahead_shift = -(lag + 1)

        threshold_pct = float(getattr(config, "lookahead_pnl_diff_threshold_pct", 1.0))
        shifted = df[htf_cols].shift(lookahead_shift)
        valid_mask = shifted.notna().all(axis=1) & df[htf_cols].notna().all(axis=1)
        valid_len = int(valid_mask.sum())
        if valid_len == 0:
            return
        diffs = {}
        for col in htf_cols:
            stale_count = int(((shifted.loc[valid_mask, col] != df.loc[valid_mask, col])).sum())
            diffs[col] = stale_count

        for col, stale_count in diffs.items():
            if stale_count > 0:
                pct = stale_count / len(df) * 100
                if pct >= threshold_pct:
                    raise ValueError(
                        f"LOOKAHEAD BIAS DETECTED: '{col}' differs from its lagged value "
                        f"on {stale_count}/{len(df)} bars ({pct:.1f}%). "
                        f"Verify all .resample() calls use closed='right', label='right'."
                    )
                print(f"  [LOOKAHEAD-CHECK] '{col}': {stale_count}/{len(df)} bars affected ({pct:.1f}% < {threshold_pct}%)")

        if all(v == 0 for v in diffs.values()):
            print(f"  [LOOKAHEAD-CHECK] passed -- no lookahead bias detected in HTF columns")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _atr_trail_settings(config, engine="scalp"):
        """ATR trailing settings for an entry engine.

        "trend" entries use the trend-engine settings; every other entry
        ("scalp") uses the shared defaults, active only when
        ``atr_trail_all_engines`` is enabled. Returns (enabled, trail_mult,
        breakeven_mult).
        """
        if str(engine) == "trend":
            return (
                bool(getattr(config, "trend_atr_trail_enabled", True)),
                float(getattr(config, "trend_trail_atr_mult", 1.3) or 1.3),
                float(getattr(config, "trend_breakeven_atr", 1.0) or 1.0),
            )
        return (
            bool(getattr(config, "atr_trail_all_engines", False))
            or bool(getattr(config, "ride_trend_mode", False)),
            float(getattr(config, "atr_trail_mult_default", 1.5) or 1.5),
            float(getattr(config, "atr_breakeven_mult_default", 1.0) or 1.0),
        )

    @staticmethod
    def _apply_trade_extras(trade, config):
        """Wire up trailing target, trailing stop, breakeven, partial exits."""
        # -- trailing target (profit-taking trail) --
        trail_tgt = getattr(config, "trailing_target", {})
        if trail_tgt and trail_tgt.get("enabled", False):
            trade.trailing_target_enabled = True
            trade.trail_after_profit_pct = trail_tgt.get("trail_after_profit_pct", 0.5)
            trade.trail_distance_pct = trail_tgt.get("trail_distance_pct", 0.3)

        # -- trailing stop loss (profit-protection trail) --
        trail_stop = getattr(config, "trailing_stop", {})
        if trail_stop and trail_stop.get("enabled", False):
            trade.trailing_stop_enabled = True
            trade.trail_stop_after_profit_pct = trail_stop.get("trail_after_profit_pct", 0.5)
            trade.trail_stop_distance_pct = trail_stop.get("trail_distance_pct", 0.3)

        # -- breakeven stop --
        be = getattr(config, "breakeven_stop", {})
        if be and be.get("enabled", False):
            trade.breakeven_enabled = True

    @staticmethod
    def _update_extreme_prices(trade, high, low, config=None):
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

    @staticmethod
    def _check_breakeven(trade, config, close):
        """Move stop loss to entry price (+ small buffer) once enough profit is reached."""
        if trade.breakeven_triggered:
            return
        be = getattr(config, "breakeven_stop", {})
        if not be or not be.get("enabled", False):
            return
        trigger_pct = float(be.get("breakeven_trigger_pct", 0.5))
        buffer_pct = float(be.get("breakeven_buffer_pct", 0.1))

        if trade.trade_type == TradeType.BUY:
            if trade.target is not None and trade.target > trade.entry_price:
                target_dist = trade.target - trade.entry_price
                profit_needed = target_dist * trigger_pct
                current_profit = close - trade.entry_price
                if current_profit >= profit_needed:
                    buffer = target_dist * buffer_pct if buffer_pct else 0
                    trade.breakeven_stop_price = trade.entry_price + buffer
                    trade.breakeven_triggered = True
        else:
            if trade.target is not None and trade.target < trade.entry_price:
                target_dist = trade.entry_price - trade.target
                profit_needed = target_dist * trigger_pct
                current_profit = trade.entry_price - close
                if current_profit >= profit_needed:
                    buffer = target_dist * buffer_pct if buffer_pct else 0
                    trade.breakeven_stop_price = trade.entry_price - buffer
                    trade.breakeven_triggered = True

        # -- ATR trailing (engine-aware) --
        # Trend-engine trades trail by ATR distance from the best price;
        # scalp trades only when atr_trail_all_engines is enabled.
        engine = getattr(trade, "entry_engine", "") or "scalp"
        enabled, mult, be_mult = BacktestService._atr_trail_settings(config, engine)
        trade.atr_trail_enabled = bool(enabled)
        trade.atr_trail_mult = float(mult or 0.0)
        trade.atr_breakeven_mult = float(be_mult or 0.0)

    @staticmethod
    def _check_atr_trail(trade, low, high, now, atr, tol=0.05):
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
            new_stop = _safe_round(best + mult * atr, True)
            if trade.atr_breakeven_done and new_stop > entry:
                new_stop = entry
            newly_armed = trade.atr_trail_price is None
            if trade.atr_trail_price is None or new_stop < trade.atr_trail_price:
                trade.atr_trail_price = new_stop
            if newly_armed:
                return False
            if _crossed_above(high, trade.atr_trail_price, tol):
                trade.exit_time = now
                trade.exit_price = trade.atr_trail_price
                trade.reason = "ATR trail"
                return True
        return False

    @staticmethod
    def _check_trailing_stop(trade, low, high, now, tol=0.05):
        if not trade.trailing_stop_enabled:
            return False
        entry = trade.entry_price
        trail_after = trade.trail_stop_after_profit_pct
        trail_dist = trade.trail_stop_distance_pct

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
                if _crossed_above(high, trade.trailing_stop_price, tol):
                    trade.exit_time = now
                    trade.exit_price = trade.trailing_stop_price
                    trade.reason = "Trailing stop"
                    return True
        return False

    @staticmethod
    def _build_partial_levels(trade, config):
        """Build partial-exit target levels and store on trade.targets."""
        partial = getattr(config, "partial_exits", {})
        if not partial or not partial.get("enabled", False):
            return

        entry = trade.entry_price
        base_sl = trade.stop_loss
        base_tgt = trade.target
        if base_sl is None or base_tgt is None:
            return

        levels = partial.get("levels", [])
        if not levels:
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

    @staticmethod
    def _mark_target_hit(open_trade, level_label):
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
    @staticmethod
    def _effective_slippage(config):
        """Return (slippage_pct, slippage_points) effective for this instrument.

        Index positions (computed, not executable) have zero slippage; futures /
        equity / options have real slippage.
        """
        instrument = str(getattr(config, "instrument_type", "futures") or "futures").lower()
        if instrument in ("index", "indices"):
            return 0.0, 0.0
        pct = float(getattr(config, "slippage_pct", 0.0) or 0.0)
        pts = float(getattr(config, "slippage_points", 0.0) or 0.0)
        return pct, pts

    @staticmethod
    def _compute_entry_costs(entry_price, qty, config):
        """Compute entry-side costs. Returns (total, slippage, fixed)."""
        slip_pct, slip_pts = BacktestService._effective_slippage(config)
        cost_pct = float(getattr(config, "transaction_cost_pct", 0.0) or 0.0)
        fixed_cost = float(getattr(config, "transaction_cost_fixed", 0.0) or 0.0)
        fixed_per_trade = bool(getattr(config, "pnl_fixed_cost_per_trade", True))

        slip = abs(entry_price * slip_pct * qty) + slip_pts * qty
        trade_cost = entry_price * qty * cost_pct
        fixed = fixed_cost if fixed_per_trade else 0.0
        return slip + trade_cost + fixed, slip, fixed

    @staticmethod
    def _compute_exit_costs(exit_price, qty, config):
        """Compute exit-side costs for one lot. Returns (total, slippage, fixed)."""
        slip_pct, slip_pts = BacktestService._effective_slippage(config)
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
        return slip + trade_cost + fixed, slip, fixed

    @staticmethod
    def _apply_partial_exit(trade, level, exit_time, exit_price, qty, config):
        total_cost, slip_cost, fixed_cost = BacktestService._compute_exit_costs(exit_price, qty, config)
        trade.exit_cost += total_cost
        trade.close_partial(exit_price, qty, exit_time, level, slip_cost, fixed_cost)

    @staticmethod
    def _denan_sl_tp(sl, tgt, entry_price, sig, config):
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
            print(
                f"  [SL-GUARD] SL is NaN. Applying fallback SL at {_safe_round(fallback, True):.2f} "
                f"({fallback_pct * 100:.1f}% from entry)."
            )
            sl = _safe_round(fallback, True)

        if tgt_nan and entry_price is not None and not _is_nan(entry_price) and entry_price > 0:
            fallback = entry_price * (1 + fallback_pct * 2) if sig == 1 else entry_price * (1 - fallback_pct * 2)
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
                print(
                    f"  [SL-GUARD] SL distance {sl_dist:.2f} pts < min {min_dist} pts. "
                    f"Widened SL to {_safe_round(widened, True):.2f}."
                )
                sl = _safe_round(widened, True)

        return sl, tgt

    @staticmethod
    def _check_trade_health(trade, now, close, config):
        sl = getattr(trade, "stop_loss", None)
        tgt = getattr(trade, "target", None)
        if sl is not None and isinstance(sl, float) and math.isnan(sl):
            print(
                f"  [CRITICAL] Trade {getattr(trade, 'trade_id', '?')} has NaN stop_loss. "
                f"Emergency closed at {close:.2f}."
            )
            BacktestService._close_open_trade(trade, now, close, "NaN SL emergency close", config)
            return True
        if tgt is not None and isinstance(tgt, float) and math.isnan(tgt):
            print(
                f"  [CRITICAL] Trade {getattr(trade, 'trade_id', '?')} has NaN target. "
                f"Emergency closed at {close:.2f}."
            )
            BacktestService._close_open_trade(trade, now, close, "NaN target emergency close", config)
            return True
        return False

    @staticmethod
    def _direction_loss_lock_active(trades, direction, now, config):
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
            return now < newest_loss_exit + timedelta(minutes=lock_minutes)
        except Exception:
            return False

    @staticmethod
    def _close_open_trade(trade, exit_time, exit_price, reason, config):
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.reason = reason

        rem_qty = trade.remaining_quantity
        if rem_qty > 0:
            total_cost, slip_cost, fixed_cost = BacktestService._compute_exit_costs(exit_price, rem_qty, config)
            trade.exit_cost += total_cost
            trade.record_final_exit(exit_price, rem_qty, slip_cost, fixed_cost)

        if bool(getattr(config, "pnl_validate_quantity_reconciliation", True)):
            if not trade.validate_quantity_reconciliation():
                trade.corrupted = True
                print(
                    f"  [CORRUPTED] Trade {trade.entry_time}: quantity mismatch "
                    f"(entered={trade.quantity}, "
                    f"partial_exited={sum(pe.get('quantity', 0) for pe in trade.partial_exits)}, "
                    f"remaining={trade.remaining_quantity}, exit_price={trade.exit_price})"
                )

        # ---- Slippage audit: record entry/exit slippage separately ----
        slip_pct, slip_pts = BacktestService._effective_slippage(config)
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
                print(
                    f"  [SLIPPAGE-AUDIT] Mismatch for trade {trade.trade_id}: "
                    f"recorded exit slip={total_exit_slip:.4f} vs expected={expected_exit_slip:.4f}"
                )

        if bool(getattr(config, "slippage_log_detailed", True)):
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

    def run(self, data, config, signals=None, signals_validated=False):
        self.reset()

        # Empty DataFrame guard: refuse to run instead of silently reporting
        # "0 trades" when a resample/range produced no bars.
        if data is None or len(data) == 0:
            status = str(getattr(config, "empty_df_result_status", "insufficient_data")
                         or "insufficient_data")
            raise ValueError(
                f"[{status}] No data to backtest: received an empty DataFrame. "
                f"The date range may be too short for this timeframe."
            )

        # Callers that already generated and validated signals (e.g.
        # TimeframeOptimizer) pass them in so the strategy is not run twice
        # and the same frame is not re-validated.
        if signals is None:
            signals = self.strategy.generate_signals(data, config)
            signals_validated = False
        _partial_summary = signals.attrs.get("_partial_session_summary")
        trades = []
        open_trade = None

        # Column collision guard: reject silently-overwritten columns from
        # different components (e.g. two "signal" columns with different types).
        if bool(getattr(config, "column_collision_check_enabled", True)):
            validate_no_column_collisions(signals, context="backtest")

        self._validate_no_lookahead(signals, config)

        if getattr(config, "pre_backtest_data_validation", True) and not signals_validated:
            validate_signals_dataframe(signals)

        if not signals_validated:
            validate_no_nan(signals, context="backtest", config=config)

        # ---- Index integrity ----
        if bool(getattr(config, "reset_index_before_backtest", True)):
            if not (signals.index.is_monotonic_increasing
                    and (signals.index == range(len(signals))).all()
                    and signals.index.is_unique):
                signals = signals.reset_index(drop=True)

        if bool(getattr(config, "index_integrity_check", True)):
            if not signals.index.is_monotonic_increasing:
                raise ValueError(
                    f"[INDEX] DataFrame index is not monotonically increasing. "
                    f"First 5 indices: {list(signals.index[:5])}. "
                    f"Run with reset_index_before_backtest=True or fix data source."
                )
            if not signals.index.is_unique:
                dup_indices = signals.index[signals.index.duplicated()].unique()
                raise ValueError(
                    f"[INDEX] DataFrame index has {len(dup_indices)} duplicate values: "
                    f"{list(dup_indices[:10])}. Check for duplicate timestamps in source data."
                )

        total_bars = len(signals)
        warmup_bars = int(signals.attrs.get("warmup_bars", 0))
        tradeable_bars = total_bars - warmup_bars
        print(f"  [BARS] total={total_bars}, warmup={warmup_bars}, tradeable={tradeable_bars}")

        if _partial_summary:
            self._print_session_composition(_partial_summary, config, tradeable_bars)

        if warmup_bars > 0 and bool(getattr(config, "warmup_enforcement_enabled", True)):
            min_trade = int(getattr(config, "warmup_min_trade_bars", 100))
            live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
            if tradeable_bars < min_trade:
                msg = (
                    f"[WARMUP] Insufficient trade bars: {tradeable_bars} trade bars "
                    f"(total={total_bars}, warmup={warmup_bars}) < minimum {min_trade}. "
                    f"Extend date range or reduce indicator periods."
                )
                if live_mode:
                    print(f"  {msg}  (Warning only in live mode)")
                else:
                    raise ValueError(msg)
            else:
                print(f"  [WARMUP] {warmup_bars} warm-up bars -> {tradeable_bars} trade bars "
                      f"(min required: {min_trade})")

        confirm_next = bool(getattr(config, "confirm_next_bar", False))
        eod_close = bool(getattr(config, "eod_close", True))
        eod_exit_mode = str(getattr(config, "eod_exit_mode", "bar_close") or "bar_close")
        eod_bars_before_end = int(getattr(config, "eod_exit_bars_before_end", 0) or 0)
        eod_validate_bars = bool(getattr(config, "eod_session_bar_count_validation", True))
        eod_time_obj = _parse_hhmm(getattr(config, "eod_time", "15:20"), "15:20")
        live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
        tol = float(getattr(config, "price_comparison_tolerance", 0.05) or 0.05)
        use_decimal = bool(getattr(config, "use_decimal_for_prices", True))
        log_near_miss = bool(getattr(config, "log_near_miss_exits", True))
        exit_resolution = str(getattr(config, "exit_resolution_order", "most_conservative") or "most_conservative")

        confirmation_entry_mode = str(getattr(config, "confirmation_entry_mode", "next_bar_open") or "next_bar_open")
        confirmation_trigger_pct = float(getattr(config, "confirmation_trigger_pct", 0.05) or 0.05)
        confirmation_timeout = str(getattr(config, "confirmation_timeout", "one_bar") or "one_bar")
        confirmation_parity = bool(getattr(config, "confirmation_live_backtest_parity", True))

        multi_tp_gap_resolution = str(getattr(config, "multi_tp_gap_resolution", "fill_at_first_available") or "fill_at_first_available")
        max_partial_exits_per_bar = int(getattr(config, "max_partial_exits_per_bar", 1) or 1)
        tp_gap_alert_enabled = bool(getattr(config, "tp_gap_alert_enabled", True))
        tp_gap_threshold_pct = float(getattr(config, "tp_gap_threshold_pct", 0.003) or 0.003)

        cooldown_enabled = bool(getattr(config, "cooldown_enabled", False))
        cooldown_bars = int(getattr(config, "cooldown_bars", 0) or 0)
        cooldown_bars_by_tf = getattr(config, "cooldown_bars_by_tf", {}) or {}
        if cooldown_enabled and cooldown_bars_by_tf:
            tf_str = str(getattr(config, "timeframe", ""))
            if tf_str in cooldown_bars_by_tf:
                cooldown_bars = int(cooldown_bars_by_tf[tf_str])

        pending = None
        bars_since_entry = 0
        bars_since_last_trade = 0
        if cooldown_enabled and cooldown_bars > 0:
            bars_since_last_trade = cooldown_bars  # allow first trade without cooldown block

        # ---- Pre-extract columns as numpy arrays for fast access ----
        loop_style = str(getattr(config, "backtest_loop_style", "numpy") or "numpy")
        _close_arr = signals["close"].values.astype(float)
        _high_arr = signals["high"].values.astype(float)
        _low_arr = signals["low"].values.astype(float)
        _open_arr = signals["open"].values.astype(float)
        _dt_arr = list(signals["datetime"])  # preserve Timestamp type incl. timezone
        _root_cols = set(signals.columns)

        _has_signal = "signal" in _root_cols
        _has_entry = "entry_price" in _root_cols
        _has_sl = "stop_loss" in _root_cols
        _has_tgt = "target" in _root_cols
        _has_pat = "pattern" in _root_cols
        _has_reason = "signal_reason" in _root_cols
        _has_warmup = "is_warmup" in _root_cols
        _has_htf = "htf_trend" in _root_cols
        _has_htf2 = "htf2_trend" in _root_cols
        _has_engine = "entry_engine" in _root_cols
        _has_atr_col = "atr" in _root_cols
        _has_regime = {"regime_dir", "regime_valid"}.issubset(_root_cols)

        # MTF veto strength / neutral pass / transition pass (config-tunable;
        # defaults preserve the legacy 0.55 whole-range veto behaviour).
        _mtf_veto_min = float(getattr(config, "mtf_veto_min_strength", 0.55) or 0.55)
        _mtf_neutral_pass = float(getattr(config, "mtf_neutral_pass_strength", 0.0) or 0.0)
        _mtf_transition = bool(getattr(config, "mtf_transition_pass_enabled", False))
        _mtf_transition_gap = float(getattr(config, "mtf_transition_min_gap_atr", 0.20) or 0.20)
        _mtf_transition_adx = float(getattr(config, "mtf_transition_min_adx", 25.0) or 25.0)
        _mtf_transition_size = float(getattr(config, "mtf_transition_size_mult", 0.5) or 0.5)

        if _has_signal:
            _sig_arr = signals["signal"].values.astype(float)
        if _has_entry:
            _entry_arr = signals["entry_price"].values.astype(float)
        if _has_sl:
            _sl_arr = signals["stop_loss"].values.astype(float)
        if _has_tgt:
            _tgt_arr = signals["target"].values.astype(float)
        if _has_pat:
            _pat_arr = signals["pattern"].values
        if _has_reason:
            _reason_arr = signals["signal_reason"].values
        if _has_warmup:
            _warmup_arr = signals["is_warmup"].values.astype(bool)
        if _has_htf:
            _htf_t_arr = signals["htf_trend"].values.astype(int)
            _htf_s_arr = signals["htf_strength"].values.astype(float) if "htf_strength" in _root_cols else np.zeros(len(signals), dtype=float)
        if _has_htf2:
            _htf2_t_arr = signals["htf2_trend"].values.astype(int)
            _htf2_s_arr = signals["htf2_strength"].values.astype(float) if "htf2_strength" in _root_cols else np.zeros(len(signals), dtype=float)
        if _has_engine:
            _engine_arr = signals["entry_engine"].values
        if _has_atr_col:
            _atr_arr = signals["atr"].values.astype(float)
        if _has_regime:
            _regime_dir_arr = pd.to_numeric(
                signals["regime_dir"], errors="coerce").fillna(0).astype(int).values
            _regime_valid_arr = signals["regime_valid"].fillna(False).astype(bool).values
            _regime_adx_arr = (
                signals["regime_adx"].values.astype(float)
                if "regime_adx" in _root_cols else np.zeros(len(signals), dtype=float))
            _regime_gap_arr = (
                np.abs(signals["regime_gap_atr"].values.astype(float))
                if "regime_gap_atr" in _root_cols else np.zeros(len(signals), dtype=float))

        prev_close = None  # replaces prev_row["close"]
        prev_dt = None     # replaces prev_row["datetime"]
        prev_close_actual = None  # for gap detection

        _n = len(signals)
        # ---- EOD exit planning ----
        eod_exit_mask = np.zeros(_n, dtype=bool)
        if eod_close and not live_mode:
            tf_minutes = _timeframe_minutes(config)
            eod_exit_mask = _build_eod_exit_mask(
                _dt_arr, _n, eod_exit_mode, eod_bars_before_end,
                tf_minutes,
                getattr(config, "session_open_time", "09:15"),
                getattr(config, "session_close_time", "15:30"),
                eod_time_obj,
            )
            if eod_validate_bars:
                expected = _expected_bars_per_session(config, tf_minutes)
                if expected is not None:
                    _validate_session_bar_counts(_dt_arr, expected)
        if loop_style == "numpy":
            _iter = range(_n)
        elif loop_style == "itertuples":
            _iter = enumerate(signals.itertuples(index=False))
        else:
            _iter = enumerate(signals.iterrows())

        for _i, _iter_val in enumerate(_iter):
            if loop_style == "numpy":
                i = _iter_val
                close = float(_close_arr[i])
                high = float(_high_arr[i])
                low = float(_low_arr[i])
                open_price = float(_open_arr[i])
                now = _dt_arr[i]
                _sig_val = float(_sig_arr[i]) if _has_signal else 0.0
                _entry_val = float(_entry_arr[i]) if _has_entry else None
                _sl_val = float(_sl_arr[i]) if _has_sl else None
                _tgt_val = float(_tgt_arr[i]) if _has_tgt else None
                _pat_val = str(_pat_arr[i]) if _has_pat else ""
                _reason_val = str(_reason_arr[i]) if _has_reason else ""
                _warmup_val = bool(_warmup_arr[i]) if _has_warmup else False
                _engine_val = str(_engine_arr[i]) if _has_engine else "scalp"
            elif loop_style == "itertuples":
                _i_idx, row = _iter_val
                i = _i_idx
                close = float(row.close)
                high = float(row.high)
                low = float(row.low)
                open_price = float(row.open)
                now = row.datetime
                _sig_val = float(row.signal) if _has_signal else 0.0
                _entry_val = row.entry_price if _has_entry else None
                _sl_val = row.stop_loss if _has_sl else None
                _tgt_val = row.target if _has_tgt else None
                _pat_val = str(row.pattern) if _has_pat else ""
                _reason_val = str(row.signal_reason) if _has_reason else ""
                _warmup_val = bool(row.is_warmup) if _has_warmup else False
                _engine_val = str(row.entry_engine) if _has_engine else "scalp"
            else:
                _i_idx, (_idx, row) = _iter_val
                i = _i_idx
                close = float(row["close"])
                high = float(row["high"])
                low = float(row["low"])
                open_price = float(row["open"])
                now = row["datetime"]
                _sig_val = float(row.get("signal", 0)) if _has_signal else 0.0
                _entry_val = row.get("entry_price") if _has_entry else None
                _sl_val = row.get("stop_loss") if _has_sl else None
                _tgt_val = row.get("target") if _has_tgt else None
                _pat_val = str(row.get("pattern", "")) if _has_pat else ""
                _reason_val = str(row.get("signal_reason", "")) if _has_reason else ""
                _warmup_val = bool(row.get("is_warmup", False)) if _has_warmup else False
                _engine_val = str(row.get("entry_engine", "scalp")) if _has_engine else "scalp"

            # ---- Intraday EOD close (date change) ----
            if eod_close and prev_dt is not None:
                try:
                    prev_date = prev_dt.date() if hasattr(prev_dt, "date") else None
                    cur_date = now.date() if hasattr(now, "date") else None
                except Exception:
                    prev_date = cur_date = None
                if prev_date is not None and cur_date is not None and cur_date != prev_date:
                    if open_trade is not None:
                        self._close_open_trade(open_trade, prev_dt, prev_close, "EOD", config)
                        open_trade = None
                    pending = None

            # Capture previous bar's close (for gap detection)
            if prev_close is not None:
                prev_close_actual = prev_close
            else:
                prev_close_actual = None
            prev_dt = now
            prev_close = close

            # ---- EOD close (session-end based; avoids timestamp fencepost) ----
            if eod_close and open_trade is not None and eod_exit_mask[i]:
                self._close_open_trade(open_trade, now, close, "EOD", config)
                open_trade = None

            # ---- Exit checks for open trade ----
            if open_trade is not None:
                bars_since_entry += 1
                bars_since_last_trade = 0
                if self._check_trade_health(open_trade, now, close, config):
                    open_trade = None
                    continue
                self._update_extreme_prices(open_trade, high, low, config)

                # Intra-bar P&L path divergence alert
                divergence_alert_pct = float(os.getenv("EXEC_PNL_PATH_DIVERGENCE_ALERT_PCT", "50"))
                if divergence_alert_pct > 0 and open_trade.entry_price > 0:
                    if open_trade.trade_type == TradeType.BUY:
                        close_pnl = (close - open_trade.entry_price) * open_trade.quantity
                        mfe_pnl = (open_trade.max_favorable_excursion - open_trade.entry_price) * open_trade.quantity if open_trade.max_favorable_excursion else 0
                        mae_pnl = (open_trade.max_adverse_excursion - open_trade.entry_price) * open_trade.quantity if open_trade.max_adverse_excursion else 0
                        mfe_pts = open_trade.max_favorable_excursion - open_trade.entry_price if open_trade.max_favorable_excursion else 0
                        mae_pts = open_trade.max_adverse_excursion - open_trade.entry_price if open_trade.max_adverse_excursion else 0
                    else:
                        close_pnl = (open_trade.entry_price - close) * open_trade.quantity
                        mfe_pnl = (open_trade.entry_price - open_trade.max_favorable_excursion) * open_trade.quantity if open_trade.max_favorable_excursion else 0
                        mae_pnl = (open_trade.entry_price - open_trade.max_adverse_excursion) * open_trade.quantity if open_trade.max_adverse_excursion else 0
                        mfe_pts = open_trade.entry_price - open_trade.max_favorable_excursion if open_trade.max_favorable_excursion else 0
                        mae_pts = open_trade.entry_price - open_trade.max_adverse_excursion if open_trade.max_adverse_excursion else 0
                    if close_pnl != 0:
                        max_extreme = max(abs(mfe_pnl), abs(mae_pnl))
                        if max_extreme > 0:
                            diverged = abs(max_extreme - abs(close_pnl)) / abs(close_pnl) * 100
                            if diverged >= divergence_alert_pct:
                                print(f"  [PATH-DIVERGE] Bar {now}: {open_trade.trade_type.value} "
                                      f"MFE={mfe_pts:.2f}pts close-P&L={close_pnl:.2f} "
                                      f"MAE={mae_pts:.2f}pts diverged={diverged:.0f}% > {divergence_alert_pct:.0f}%")

                # 1. Breakeven stop management (move SL to entry + buffer)
                self._check_breakeven(open_trade, config, close)

                # 2. Trailing stop loss check (profit-protection)
                if self._check_trailing_stop(open_trade, low, high, now, tol):
                    self._close_open_trade(open_trade, open_trade.exit_time, open_trade.exit_price, open_trade.reason, config)
                    open_trade = None
                    continue

                # 2b. ATR trailing stop (engine-aware: trend trades use trend
                #     settings; scalp trades only when atr_trail_all_engines)
                if open_trade.atr_trail_enabled and _has_atr_col:
                    _atr_i = float(_atr_arr[i])
                    if not _is_nan(_atr_i) and self._check_atr_trail(
                            open_trade, low, high, now, _atr_i, tol):
                        self._close_open_trade(
                            open_trade, open_trade.exit_time,
                            open_trade.exit_price, open_trade.reason, config)
                        open_trade = None
                        continue

                # 3. Trailing target check (profit-taking trail)
                if open_trade.trailing_target_enabled:
                    if open_trade.trade_type == TradeType.BUY:
                        current_profit_pct = (close - open_trade.entry_price) / open_trade.entry_price if open_trade.entry_price > 0 else 0
                        if current_profit_pct >= open_trade.trail_after_profit_pct:
                            trail_distance = open_trade.entry_price * open_trade.trail_distance_pct
                            new_trail = _safe_round(close - trail_distance, use_decimal)
                            if open_trade.trailing_target_price is None or new_trail > open_trade.trailing_target_price:
                                open_trade.trailing_target_price = new_trail
                            if open_trade.trailing_target_price is not None and _crossed_below(low, open_trade.trailing_target_price, tol):
                                self._close_open_trade(open_trade, now, open_trade.trailing_target_price, "Trailing target", config)
                                open_trade = None
                                continue
                    else:
                        current_profit_pct = (open_trade.entry_price - close) / open_trade.entry_price if open_trade.entry_price > 0 else 0
                        if current_profit_pct >= open_trade.trail_after_profit_pct:
                            trail_distance = open_trade.entry_price * open_trade.trail_distance_pct
                            new_trail = _safe_round(close + trail_distance, use_decimal)
                            if open_trade.trailing_target_price is None or new_trail < open_trade.trailing_target_price:
                                open_trade.trailing_target_price = new_trail
                            if open_trade.trailing_target_price is not None and _crossed_above(high, open_trade.trailing_target_price, tol):
                                self._close_open_trade(open_trade, now, open_trade.trailing_target_price, "Trailing target", config)
                                open_trade = None
                                continue

                # 4. Stop loss check (original SL or breakeven SL) — with
                #    same-bar SL+TP resolution if both fire
                effective_sl = open_trade.stop_loss
                if open_trade.breakeven_triggered and open_trade.breakeven_stop_price is not None:
                    if open_trade.trade_type == TradeType.BUY:
                        effective_sl = max(open_trade.stop_loss, open_trade.breakeven_stop_price) if open_trade.stop_loss is not None else open_trade.breakeven_stop_price
                    else:
                        effective_sl = min(open_trade.stop_loss, open_trade.breakeven_stop_price) if open_trade.stop_loss is not None else open_trade.breakeven_stop_price

                if open_trade.trade_type == TradeType.BUY:
                    sl_hit = effective_sl is not None and _crossed_below(low, effective_sl, tol)
                    tp_hit = open_trade.target is not None and _crossed_above(high, open_trade.target, tol)
                    tp_hit_orig = tp_hit
                    if log_near_miss and not sl_hit and effective_sl is not None:
                        if _near_miss(low, effective_sl, tol):
                            print(f"  [NEAR-MISS SL] BUY low={low:.2f} sl={effective_sl:.2f} diff={abs(low - effective_sl):.4f}")
                    if log_near_miss and not tp_hit and open_trade.target is not None:
                        if _near_miss(high, open_trade.target, tol):
                            print(f"  [NEAR-MISS TP] BUY high={high:.2f} tp={open_trade.target:.2f} diff={abs(high - open_trade.target):.4f}")
                    sl_hit, tp_hit = _resolve_same_bar_sl_tp(
                        sl_hit, tp_hit, exit_resolution, close, effective_sl,
                        open_trade.target, high=high, low=low, close=close)
                    if bool(getattr(config, "log_same_bar_sl_tp", True)):
                        _same_bar_sl_tp_warning(sl_hit, tp_hit, high, low, effective_sl, open_trade.target)
                    if exit_resolution == "neutral" and sl_hit and tp_hit_orig:
                        mid_price = round((float(effective_sl) + float(open_trade.target)) / 2, 2)
                        self._close_open_trade(open_trade, now, mid_price, "Target+SL (neutral)", config)
                        open_trade = None
                        continue
                    if exit_resolution == "split" and sl_hit and tp_hit and not open_trade.targets:
                        tp_qty = max(1, open_trade.quantity // 2)
                        tp_costs = self._compute_exit_costs(open_trade.target, tp_qty, config)
                        open_trade.close_partial(open_trade.target, tp_qty, now, "Split-TP",
                                                 tp_costs[1], tp_costs[2])
                        open_trade.target_hit = True
                        open_trade.target_hit_time = now
                        open_trade.target_hit_price = open_trade.target
                        self._close_open_trade(open_trade, now, effective_sl, "Stop loss", config)
                        open_trade = None
                        continue
                    if tp_hit and not open_trade.targets:
                        self._close_open_trade(open_trade, now, open_trade.target, "Target", config)
                        open_trade.target_hit = True
                        open_trade.target_hit_time = now
                        open_trade.target_hit_price = open_trade.target
                        open_trade = None
                        continue
                    if sl_hit:
                        self._close_open_trade(open_trade, now, effective_sl, "Stop loss", config)
                        open_trade = None
                        continue
                else:
                    sl_hit = effective_sl is not None and _crossed_above(high, effective_sl, tol)
                    tp_hit = open_trade.target is not None and _crossed_below(low, open_trade.target, tol)
                    tp_hit_orig = tp_hit
                    if log_near_miss and not sl_hit and effective_sl is not None:
                        if _near_miss(high, effective_sl, tol):
                            print(f"  [NEAR-MISS SL] SELL high={high:.2f} sl={effective_sl:.2f} diff={abs(high - effective_sl):.4f}")
                    if log_near_miss and not tp_hit and open_trade.target is not None:
                        if _near_miss(low, open_trade.target, tol):
                            print(f"  [NEAR-MISS TP] SELL low={low:.2f} tp={open_trade.target:.2f} diff={abs(low - open_trade.target):.4f}")
                    sl_hit, tp_hit = _resolve_same_bar_sl_tp(
                        sl_hit, tp_hit, exit_resolution, close, effective_sl,
                        open_trade.target, high=high, low=low, close=close)
                    if bool(getattr(config, "log_same_bar_sl_tp", True)):
                        _same_bar_sl_tp_warning(sl_hit, tp_hit, high, low, effective_sl, open_trade.target)
                    if exit_resolution == "neutral" and sl_hit and tp_hit_orig:
                        mid_price = round((float(effective_sl) + float(open_trade.target)) / 2, 2)
                        self._close_open_trade(open_trade, now, mid_price, "Target+SL (neutral)", config)
                        open_trade = None
                        continue
                    if exit_resolution == "split" and sl_hit and tp_hit and not open_trade.targets:
                        tp_qty = max(1, open_trade.quantity // 2)
                        tp_costs = self._compute_exit_costs(open_trade.target, tp_qty, config)
                        open_trade.close_partial(open_trade.target, tp_qty, now, "Split-TP",
                                                 tp_costs[1], tp_costs[2])
                        open_trade.target_hit = True
                        open_trade.target_hit_time = now
                        open_trade.target_hit_price = open_trade.target
                        self._close_open_trade(open_trade, now, effective_sl, "Stop loss", config)
                        open_trade = None
                        continue
                    if tp_hit and not open_trade.targets:
                        self._close_open_trade(open_trade, now, open_trade.target, "Target", config)
                        open_trade.target_hit = True
                        open_trade.target_hit_time = now
                        open_trade.target_hit_price = open_trade.target
                        open_trade = None
                        continue
                    if sl_hit:
                        self._close_open_trade(open_trade, now, effective_sl, "Stop loss", config)
                        open_trade = None
                        continue

                # 5. Target / partial exit check
                if open_trade.targets:
                    any_hit = False
                    targets_hit_this_bar = []

                    for tgt in open_trade.targets:
                        if tgt["hit"]:
                            continue
                        hit = False
                        if open_trade.trade_type == TradeType.BUY:
                            if tgt["price"] is not None and _crossed_above(high, tgt["price"], tol):
                                hit = True
                        else:
                            if tgt["price"] is not None and _crossed_below(low, tgt["price"], tol):
                                hit = True
                        if hit:
                            tgt_quantity = tgt.get("quantity", max(1, round(open_trade.quantity * tgt["fraction"])))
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
                        gap_detected = _is_gap_bar(open_price, prev_close_actual, tp_gap_threshold_pct)
                        if gap_detected and tp_gap_alert_enabled:
                            tp_prices = [t["price"] for t in targets_hit_this_bar]
                            opener = open_price
                            close_v = prev_close_actual or 0
                            direction_str = "UP" if open_price > (prev_close_actual or 0) else "DOWN"
                            print(f"  [GAP-ALERT] Gap {direction_str} bar at {now} | "
                                  f"open={opener:.2f} prev_close={close_v:.2f} | "
                                  f"Both TPs ({tp_prices}) hit -> "
                                  f"resolution={multi_tp_gap_resolution}")

                        resolved = _resolve_multi_tp_gap(
                            open_trade.trade_type, targets_hit_this_bar,
                            open_price, close, gap_detected, config,
                        )
                        if resolved is not None:
                            gap_resolved = True
                            for level_label, exit_pr, qty in resolved:
                                if isinstance(level_label, str) and level_label == "GAP_ALL":
                                    actual_qty = min(qty, open_trade.remaining_quantity)
                                    self._close_open_trade(
                                        open_trade, now, exit_pr,
                                        f"Gap-jumped targets: all filled at {exit_pr:.2f}", config,
                                    )
                                    open_trade.target_hit = True
                                    open_trade.target_hit_time = now
                                    open_trade.target_hit_price = exit_pr
                                    self._mark_target_hit(open_trade, "GAP_ALL")
                                    open_trade = None
                                    break
                                else:
                                    actual_qty = min(qty, open_trade.remaining_quantity)
                                    if actual_qty > 0:
                                        self._apply_partial_exit(
                                            open_trade, level_label, now, exit_pr, actual_qty, config,
                                        )
                                        self._mark_target_hit(open_trade, level_label)
                                        if not open_trade.target_hit:
                                            open_trade.target_hit = True
                                            open_trade.target_hit_time = now
                                            open_trade.target_hit_price = exit_pr

                            if open_trade is None:
                                continue

                            next_targets = [t for t in open_trade.targets if not t.get("hit", False)]
                            if next_targets:
                                open_trade.target = next_targets[0]["price"]

                    # Standard sequential exits: for single TP, non-gap multi-TP, or
                    # when gap resolution does not apply.
                    if not gap_resolved and open_trade is not None and any_hit:
                        exits_applied = 0
                        for tgt_hit in targets_hit_this_bar:
                            if max_partial_exits_per_bar > 0 and exits_applied >= max_partial_exits_per_bar:
                                continue
                            actual_qty = min(tgt_hit["quantity"], open_trade.remaining_quantity)
                            if actual_qty > 0:
                                self._apply_partial_exit(
                                    open_trade, tgt_hit["level"], now,
                                    tgt_hit["price"], actual_qty, config,
                                )
                                self._mark_target_hit(open_trade, tgt_hit["level"])
                                if not open_trade.target_hit:
                                    open_trade.target_hit = True
                                    open_trade.target_hit_time = now
                                    open_trade.target_hit_price = tgt_hit["price"]
                                exits_applied += 1

                    if open_trade is not None and any_hit:
                        next_targets = [t for t in open_trade.targets if not t.get("hit", False)]
                        if next_targets:
                            open_trade.target = next_targets[0]["price"]

                        next_targets = [t for t in open_trade.targets if not t.get("hit", False)]
                        if next_targets:
                            open_trade.target = next_targets[0]["price"]

                        if open_trade.trailing_stop_enabled and bool(getattr(config, "trailing_log_on_partial", True)):
                            trail = open_trade.trailing_stop_price
                            rem = open_trade.remaining_quantity
                            if trail is not None:
                                cur = high if open_trade.trade_type == TradeType.BUY else low
                                print(f"  [TRAIL] Partial exit: remaining_qty={rem}, "
                                      f"trailing_SL={trail:.2f}, price_dist={abs(cur - trail):.2f}")
                            else:
                                print(f"  [TRAIL] Partial exit: remaining_qty={rem}, "
                                      f"trailing_SL=not yet activated")

                    if any_hit and all(t["hit"] for t in open_trade.targets) and open_trade.partial_exits:
                        total_qty = sum(pe["quantity"] for pe in open_trade.partial_exits)
                        weighted_price = sum(pe["exit_price"] * pe["quantity"] for pe in open_trade.partial_exits) / total_qty if total_qty else close
                        self._close_open_trade(open_trade, open_trade.partial_exits[-1]["exit_time"], weighted_price, "Partial targets", config)
                        open_trade.target_hit = True
                        open_trade.target_hit_time = open_trade.exit_time
                        open_trade.target_hit_price = weighted_price
                        open_trade = None
                        continue

                # 6. Stagnation exit: close if trade has been open too many bars
                if open_trade is not None:
                    stag_enabled = bool(getattr(config, "stagnation_exit_enabled", False))
                    if stag_enabled:
                        tf_str = getattr(config, "timeframe", None)
                        tf_val = tf_str.value if hasattr(tf_str, "value") else str(tf_str) if tf_str else ""
                        stag_bars_cfg = getattr(config, "stagnation_bars_by_tf", {})
                        max_bars = int(stag_bars_cfg.get(tf_val, getattr(config, "stagnation_bars", 5)))
                        if max_bars > 0 and bars_since_entry >= max_bars:
                            self._close_open_trade(open_trade, now, close, "Stagnation exit", config)
                            open_trade = None
                            continue

                # 7. MTF trend flip exit: close if a higher timeframe trend has
                #    reversed against the open position.
                if open_trade is not None:
                    sig_dir = 1 if open_trade.trade_type == TradeType.BUY else -1
                    flip = False
                    if _has_htf:
                        if _htf_t_arr[i] != 0 and sig_dir != _htf_t_arr[i]:
                            if _htf_s_arr is not None and _htf_s_arr[i] >= _mtf_veto_min:
                                flip = True
                    if not flip and _has_htf2:
                        if _htf2_t_arr[i] != 0 and sig_dir != _htf2_t_arr[i]:
                            if _htf2_s_arr is not None and _htf2_s_arr[i] >= _mtf_veto_min:
                                flip = True
                    if flip:
                        self._close_open_trade(open_trade, now, close, "MTF trend flip", config)
                        open_trade = None
                        continue

                # 7b. Regime flip exit: close a trend-engine trade when the
                #     5-minute regime turns against it. This is the hard exit
                #     that stops the trend trade from giving back its gains.
                if (open_trade is not None and _has_regime
                        and bool(getattr(config, "trend_exit_on_regime_flip", True))):
                    _engine = getattr(open_trade, "entry_engine", "") or "scalp"
                    if _engine == "trend" and _regime_valid_arr[i]:
                        _r_dir = int(_regime_dir_arr[i])
                        _sig_dir = 1 if open_trade.trade_type == TradeType.BUY else -1
                        if _r_dir != 0 and _r_dir != _sig_dir:
                            self._close_open_trade(open_trade, now, close, "Regime flip", config)
                            open_trade = None
                            continue

            else:
                bars_since_last_trade += 1

            # ---- Pending entry confirmation (next bar) ----
            if pending is not None:
                pending["pending_bars"] = int(pending.get("pending_bars", 0)) + 1

                # Cooldown check on confirmation bar
                if cooldown_enabled and cooldown_bars > 0 and bars_since_last_trade < cooldown_bars:
                    sig_time = pending.get("signal_time", "unknown")
                    print(f"  [CONFIRMATION] Signal at {sig_time} expired: "
                          f"cooldown active ({bars_since_last_trade}/{cooldown_bars} bars since last trade)")
                    pending = None
                    continue

                # Re-check MTF alignment at confirmation time (ALL anchors, if strong)
                # Only when confirmation_live_backtest_parity is True (match live behavior)
                if confirmation_parity:
                    skip_pending = False
                    _pending_engine = str(pending.get("engine", "scalp"))
                    if bool(pending.get("transition", False)):
                        # Transition-pass entry: keep it only while the fast
                        # regime still supports the counter-anchor direction.
                        if (_has_regime and _regime_valid_arr[i]
                                and int(_regime_dir_arr[i]) == int(pending["sig"])):
                            pass
                        else:
                            skip_pending = True
                    elif _pending_engine == "trend":
                        # Trend-engine entries carry their own regime gate: drop
                        # the entry if the regime already flipped against it.
                        if (_has_regime and _regime_valid_arr[i]
                                and int(_regime_dir_arr[i]) != 0
                                and int(_regime_dir_arr[i]) != int(pending["sig"])):
                            skip_pending = True
                    else:
                        if _has_htf:
                            if _htf_t_arr[i] != 0 and pending["sig"] != _htf_t_arr[i]:
                                if (_htf_s_arr is not None
                                        and _htf_s_arr[i] >= _mtf_veto_min
                                        and _htf_s_arr[i] >= _mtf_neutral_pass):
                                    skip_pending = True
                        if not skip_pending and _has_htf2:
                            if _htf2_t_arr[i] != 0 and pending["sig"] != _htf2_t_arr[i]:
                                if (_htf2_s_arr is not None
                                        and _htf2_s_arr[i] >= _mtf_veto_min
                                        and _htf2_s_arr[i] >= _mtf_neutral_pass):
                                    skip_pending = True
                    if skip_pending:
                        sig_time = pending.get("signal_time", "unknown")
                        print(f"  [CONFIRMATION] Signal at {sig_time} rejected: MTF trend opposed")
                        pending = None
                        continue

                # Timeout check
                max_bars = 1
                if confirmation_timeout == "two_bars":
                    max_bars = 2
                elif confirmation_timeout == "no_timeout":
                    max_bars = 999999
                if pending["pending_bars"] > max_bars:
                    sig_time = pending.get("signal_time", "unknown")
                    print(f"  [CONFIRMATION] Signal at {sig_time} expired: "
                          f"next bar(s) did not breach trigger level (timeout={confirmation_timeout})")
                    pending = None
                    continue

                # Determine entry price based on confirmation_entry_mode
                confirmed = False
                entry_price = None

                if confirmation_entry_mode == "next_bar_open":
                    entry_price = open_price
                    confirmed = True

                elif confirmation_entry_mode == "next_bar_close":
                    entry_price = close
                    confirmed = True

                elif confirmation_entry_mode == "trigger_breach":
                    trigger_pct = confirmation_trigger_pct / 100.0
                    if pending["sig"] == 1:
                        signal_high = float(pending.get("signal_bar_high", high))
                        trigger = _safe_round(signal_high * (1.0 + trigger_pct), use_decimal)
                        if _crossed_above(open_price, trigger, tol):
                            entry_price = trigger
                            confirmed = True
                        elif _crossed_above(high, trigger, tol):
                            entry_price = trigger
                            confirmed = True
                    else:
                        signal_low = float(pending.get("signal_bar_low", low))
                        trigger = _safe_round(signal_low * (1.0 - trigger_pct), use_decimal)
                        if _crossed_below(open_price, trigger, tol):
                            entry_price = trigger
                            confirmed = True
                        elif _crossed_below(low, trigger, tol):
                            entry_price = trigger
                            confirmed = True

                else:
                    # Legacy fallback: enter when bar crosses trigger price
                    if pending["sig"] == 1:
                        if _crossed_above(high, pending["trigger"], tol):
                            entry_price = pending["trigger"]
                            confirmed = True
                    else:
                        if _crossed_below(low, pending["trigger"], tol):
                            entry_price = pending["trigger"]
                            confirmed = True

                if not confirmed:
                    continue

                direction = TradeType.BUY if pending["sig"] == 1 else TradeType.SELL
                if self._direction_loss_lock_active(trades, direction, now, config):
                    print(f"  [RISK] {direction.value} entry at {now} skipped: "
                          f"same-direction loss lock active")
                    pending = None
                    continue
                sl_pending = pending["sl"]
                tgt_pending = pending["tgt"]
                sl_pending, tgt_pending = self._denan_sl_tp(
                    sl_pending, tgt_pending, entry_price,
                    1 if direction == TradeType.BUY else -1, config)
                if bool(getattr(config, "ride_trend_mode", False)):
                    # Ride mode: no fixed target, the position rides the
                    # ATR trail until trail/SL/MTF-regime flip/EOD.
                    tgt_pending = None
                _pending_engine = str(pending.get("engine", "scalp"))
                _entry_qty = config.quantity
                if pending.get("transition", False) and _mtf_transition_size > 0:
                    _entry_qty = max(1, int(round(config.quantity * _mtf_transition_size)))
                self._trade_counter += 1
                trade_id = Trade.generate_trade_id(self._session_short, self._trade_counter)
                open_trade = Trade(
                    entry_time=now,
                    entry_price=entry_price,
                    quantity=_entry_qty,
                    trade_type=direction,
                    trade_id=trade_id,
                    stop_loss=sl_pending,
                    target=tgt_pending,
                    pattern=pending.get("pattern", ""),
                    reason=pending.get("reason", ""),
                    is_warmup=pending.get("is_warmup", False),
                    entry_engine=_pending_engine,
                )
                self._apply_trade_extras(open_trade, config)
                self._build_partial_levels(open_trade, config)
                e_cost_total, _, _ = self._compute_entry_costs(entry_price, _entry_qty, config)
                open_trade.entry_cost = e_cost_total
                trades.append(open_trade)
                bars_since_entry = 0
                bars_since_last_trade = 0
                pending = None
                continue

            # ---- MTF trend filter: skip signals opposing ANY higher timeframe trend ----
            if open_trade is None and _sig_val in (1.0, -1.0):
                sig_dir = int(_sig_val)
                transition_entry = False
                _is_trend_sig = (_engine_val == "trend")
                skip = False
                if not _is_trend_sig:
                    if _has_htf:
                        if _htf_t_arr[i] != 0 and sig_dir != _htf_t_arr[i]:
                            if (_htf_s_arr is not None
                                    and _htf_s_arr[i] >= _mtf_veto_min
                                    and _htf_s_arr[i] >= _mtf_neutral_pass):
                                skip = True
                    if not skip and _has_htf2:
                        if _htf2_t_arr[i] != 0 and sig_dir != _htf2_t_arr[i]:
                            if (_htf2_s_arr is not None
                                    and _htf2_s_arr[i] >= _mtf_veto_min
                                    and _htf2_s_arr[i] >= _mtf_neutral_pass):
                                skip = True
                    if skip and _mtf_transition and _has_regime:
                        # Transition pass: a strongly-confirmed fast regime can
                        # override a weak counter-anchor (half-size entry).
                        if (_regime_valid_arr[i]
                                and int(_regime_dir_arr[i]) == sig_dir
                                and float(_regime_adx_arr[i]) >= _mtf_transition_adx
                                and float(_regime_gap_arr[i]) >= _mtf_transition_gap):
                            skip = False
                            transition_entry = True
                if skip:
                    if not hasattr(self, '_mtf_skip_count'):
                        self._mtf_skip_count = 0
                    self._mtf_skip_count += 1
                    continue

            # ---- New entry ----
            if open_trade is None and _sig_val in (1.0, -1.0):
                sig = int(_sig_val)
                direction = TradeType.BUY if sig == 1 else TradeType.SELL
                if self._direction_loss_lock_active(trades, direction, now, config):
                    print(f"  [RISK] {direction.value} entry at {now} skipped: "
                          f"same-direction loss lock active")
                    continue
                entry = _entry_val
                sl = _sl_val
                tgt = _tgt_val

                entry = close if _is_nan(entry) else float(entry)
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
                        continue  # invalid SL/TP for BUY
                    if sig == -1 and (sl <= entry or tgt >= entry):
                        continue  # invalid SL/TP for SELL

                if confirm_next:
                    pending = {
                        "sig": sig,
                        "trigger": entry,
                        "sl": sl,
                        "tgt": tgt,
                        "pattern": _pat_val,
                        "reason": _reason_val,
                        "is_warmup": _warmup_val,
                        "engine": _engine_val,
                        "transition": bool(transition_entry),
                        "signal_bar_high": float(high),
                        "signal_bar_low": float(low),
                        "signal_time": str(now),
                        "pending_bars": 0,
                    }
                else:
                    _entry_qty = config.quantity
                    if transition_entry and _mtf_transition_size > 0:
                        _entry_qty = max(1, int(round(config.quantity * _mtf_transition_size)))
                    self._trade_counter += 1
                    trade_id = Trade.generate_trade_id(self._session_short, self._trade_counter)
                    open_trade = Trade(
                        entry_time=now,
                        entry_price=entry,
                        quantity=_entry_qty,
                        trade_type=direction,
                        trade_id=trade_id,
                        stop_loss=sl,
                        target=tgt,
                        pattern=_pat_val,
                        reason=_reason_val,
                        is_warmup=_warmup_val,
                        entry_engine=_engine_val,
                    )
                    self._apply_trade_extras(open_trade, config)
                    self._build_partial_levels(open_trade, config)
                    e_cost_total, _, _ = self._compute_entry_costs(entry, _entry_qty, config)
                    open_trade.entry_cost = e_cost_total
                    trades.append(open_trade)
                    bars_since_entry = 0
                    bars_since_last_trade = 0

        # ---- MTF debug: report how many signals were filtered ----
        if hasattr(self, '_mtf_skip_count') and self._mtf_skip_count > 0:
            tf_str = getattr(config, 'timeframe', '')
            print(f"      [MTF] {tf_str}: filtered {self._mtf_skip_count} signals opposing HTF trend")

        # ---- End-of-data force close ----
        live_mode = bool(getattr(config, "today_only", False) or getattr(config, "live_mode", False))
        if open_trade is not None and config.eod_close and not signals.empty and not live_mode:
            last = signals.iloc[-1]
            self._close_open_trade(open_trade, last["datetime"], float(last["close"]), "EOD", config)

        # ---- Bar count consistency check ----
        if bool(getattr(config, "bar_count_consistency_check", True)):
            bars_processed = len(signals)
            if bars_processed != total_bars:
                print(
                    f"  [BARS] ERROR: bars_processed={bars_processed} != total_bars={total_bars}. "
                    f"Possible data corruption or index mismatch."
                )

        return trades, signals
