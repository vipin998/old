"""Price-comparison / rounding helpers for the backtester
(extracted verbatim from backtester.py)."""
from __future__ import annotations

import logging
import math

import numpy as np

from trading_engine.models import TradeType

_log = logging.getLogger(__name__)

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
        _log.debug(
            "[sltp] same-bar resolution | mode=%s open=%.2f sl=%.2f tp=%.2f "
            "dist_sl=%.4f dist_tp=%.4f",
            res, float(open_price), float(sl_level or 0), float(tp_level or 0),
            dist_sl, dist_tp,
        )
        if dist_sl < dist_tp:
            return True, False
        else:
            return False, True

    _log.debug(
        "[sltp] same-bar resolution fell through | mode=%s -> conservative (SL wins)",
        res,
    )
    return True, False

def _same_bar_sl_tp_warning(sl_hit, tp_hit, high, low, sl_level, tp_level):
    """Log a warning when both SL and TP are breached on the same bar."""
    if sl_hit and tp_hit:
        _log.warning(
            "[sltp] same-bar SL+TP | range=[%.2f-%.2f] sl=%.2f tp=%.2f "
            "-- stops may be too tight for this timeframe's volatility",
            low, high, sl_level, tp_level,
        )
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
        fill = float(price) * (1.0 + pct)
    else:
        fill = float(price) * (1.0 - pct)
    _log.debug("[costs] slippage fill | price=%.2f dir=%s pct=%.4f -> %.2f",
               float(price), d, pct, fill)
    return fill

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

    _log.debug(
        "[sltp] multi-TP resolution | hit=%d gap=%s policy=%s max_per_bar=%d",
        len(targets_hit), gap_detected, resolution, max_per_bar,
    )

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

