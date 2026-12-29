"""Incremental indicator state with confirmed/provisional separation.

This is the single incremental implementation shared by LIVE, HISTORICAL
replay and PAPER. Formulas mirror the batch strategy pipeline:

* EMA      - ``close.ewm(span=..., adjust=False).mean()`` (IndicatorEngine)
* ATR      - true-range ``ewm(alpha=1/period, adjust=False)`` (IndicatorEngine)
* slopes   - ``degrees(arctan(ema.diff()))`` (IndicatorEngine)
* ADX/DI   - Wilder EWM as in ``indicators.regime._compute_adx``
* regime   - thresholds from ``indicators.regime._classify_regime``
* VWAP     - session cumulative typical-price x volume / volume

The confirmed state is updated ONLY from completed candles. ``preview()``
applies a forming bar to a deep copy so early-entry can evaluate provisional
state without contaminating confirmed state or the confirmed-entry path.
Warm-up bars are folded into the same state (continuity) and readiness is
gated explicitly with ``ready_confirmed`` / ``ready_early``.
"""

from __future__ import annotations

import copy
import logging
import math
from collections import deque
from typing import Any, Deque, Dict, Optional

import pandas as pd

from trading_engine.utils.timezone import IST

_inc_log = logging.getLogger(__name__)


def _pct(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(out):
        return 0.0
    return out


class IncrementalIndicatorState:
    """Recursive indicator state for one timeframe."""

    def __init__(self, *, fast: int = 9, slow: int = 15, atr_period: int = 14,
                 min_warmup_bars: int = 30, config=None):
        self.fast = max(1, int(fast))
        self.slow = max(1, int(slow))
        self.atr_period = max(1, int(atr_period))
        self.min_warmup_bars = max(1, int(min_warmup_bars or 30))
        self.config = config
        self._adjust = bool(getattr(config, "ema_adjust_true", False))
        self.bars = 0
        self.ema_fast: Optional[float] = None
        self.ema_slow: Optional[float] = None
        self.prev_ema_fast: Optional[float] = None
        self.prev_ema_slow: Optional[float] = None
        self._ema_fast_num = 0.0
        self._ema_fast_den = 0.0
        self._ema_slow_num = 0.0
        self._ema_slow_den = 0.0
        self.atr: Optional[float] = None
        self.prev_close: Optional[float] = None
        self.slope_fast_deg: Optional[float] = None
        self.slope_slow_deg: Optional[float] = None
        # Candle angle (ATR-normalized, mirrors indicators.dag): invalid bars
        # stay None - never silently zeroed.
        self.candle_body_atr_ratio: Optional[float] = None
        self.candle_angle_deg: Optional[float] = None
        self.prev_candle_angle_deg: Optional[float] = None
        self.candle_angle_outlier: bool = False
        self._atr_recent: Deque[float] = deque(maxlen=max(1, self.atr_period))
        self.session_day = None
        self.vwap_num = 0.0
        self.vwap_den = 0.0
        # regime state (mirrors indicators.regime)
        self._reg_fast_ema: Optional[float] = None
        self._reg_slow_ema: Optional[float] = None
        self._reg_fast_num = 0.0
        self._reg_fast_den = 0.0
        self._reg_slow_num = 0.0
        self._reg_slow_den = 0.0
        self._reg_atr: Optional[float] = None
        self._reg_plus: Optional[float] = None
        self._reg_minus: Optional[float] = None
        self._reg_adx: Optional[float] = None
        self._reg_adx_gap = 0
        self._trade_ranges: Deque[float] = deque(maxlen=200)
        self._closes: Deque[float] = deque(maxlen=200)
        self._highs: Deque[float] = deque(maxlen=50)
        self._lows: Deque[float] = deque(maxlen=50)
        self.last_ts: Optional[pd.Timestamp] = None
        self.last_bar: Optional[dict] = None

    def copy(self) -> "IncrementalIndicatorState":
        return copy.deepcopy(self)

    def _alpha(self, span: int) -> float:
        return 2.0 / (span + 1.0)

    def apply(self, bar: dict) -> None:
        ts = bar.get("datetime")
        ts = ts if isinstance(ts, pd.Timestamp) else pd.Timestamp(ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize(IST)
        else:
            ts = ts.tz_convert(IST)
        close = _pct(bar.get("close"))
        high = _pct(bar.get("high", close))
        low = _pct(bar.get("low", close))
        volume = _pct(bar.get("volume", 0.0))
        if close <= 0:
            return

        if self.session_day is None or ts.date() != self.session_day:
            self.session_day = ts.date()
            self.vwap_num = 0.0
            self.vwap_den = 0.0

        # --- EMA fast/slow (mirrors IndicatorEngine: adjust=False default,
        # adjustable via ema_adjust_true) ---
        a_fast = self._alpha(self.fast)
        a_slow = self._alpha(self.slow)
        if self._adjust:
            w_f = 1.0 - a_fast
            w_s = 1.0 - a_slow
            self._ema_fast_num = close + w_f * self._ema_fast_num
            self._ema_fast_den = 1.0 + w_f * self._ema_fast_den
            self._ema_slow_num = close + w_s * self._ema_slow_num
            self._ema_slow_den = 1.0 + w_s * self._ema_slow_den
            new_fast = self._ema_fast_num / self._ema_fast_den
            new_slow = self._ema_slow_num / self._ema_slow_den
        else:
            if self.ema_fast is None:
                new_fast = close
                new_slow = close
            else:
                new_fast = a_fast * close + (1.0 - a_fast) * self.ema_fast
                new_slow = a_slow * close + (1.0 - a_slow) * self.ema_slow
        if self.ema_fast is None:
            self.ema_fast = new_fast
            self.ema_slow = new_slow
        else:
            self.prev_ema_fast = self.ema_fast
            self.prev_ema_slow = self.ema_slow
            self.ema_fast = new_fast
            self.ema_slow = new_slow
        if self.prev_ema_fast is not None:
            self.slope_fast_deg = math.degrees(math.atan(self.ema_fast - self.prev_ema_fast))
        if self.prev_ema_slow is not None:
            self.slope_slow_deg = math.degrees(math.atan(self.ema_slow - self.prev_ema_slow))

        # --- EMA crossover event lock-in (inclusive boundary, like batch) ---
        if (bool(getattr(self.config, "log_ema_crossovers", True))
                and self.prev_ema_fast is not None and self.prev_ema_slow is not None):
            if new_fast > new_slow and self.prev_ema_fast <= self.prev_ema_slow:
                _inc_log.info("[ema-cross] UP @ %s fast=%.2f slow=%.2f",
                              ts, new_fast, new_slow)
            elif new_fast < new_slow and self.prev_ema_fast >= self.prev_ema_slow:
                _inc_log.info("[ema-cross] DOWN @ %s fast=%.2f slow=%.2f",
                              ts, new_fast, new_slow)

        # --- ATR (true range + ewm alpha=1/period, adjust=False) ---
        # Batch IndicatorEngine builds TR via np.maximum so the first TR is NaN
        # (close.shift(1)); ewm skips the leading NaN, meaning the first finite
        # ATR is the second bar's TR. Mirror that exactly.
        if self.prev_close is None:
            tr = None
        else:
            tr = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))
        if tr is not None:
            self._trade_ranges.append(tr)
            a_atr = 1.0 / self.atr_period
            if self.atr is None:
                self.atr = tr
            else:
                self.atr = a_atr * tr + (1.0 - a_atr) * self.atr

        # --- Candle angle (ATR-normalized; mirrors indicators.dag) ---
        # Invalid bars (bad ATR, zero body, volatility outlier) keep None -
        # never a silent zero.
        _open = _pct(bar.get("open", close))
        self.candle_body_atr_ratio = None
        self.candle_angle_deg = None
        self.candle_angle_outlier = False
        if self.atr is not None and self.atr > 0 and math.isfinite(self.atr):
            _ratio = (close - _open) / self.atr
            self.candle_body_atr_ratio = _ratio
            self._atr_recent.append(self.atr)
            _min_atr = float(getattr(self.config, "candle_angle_min_atr", 0.0) or 0.0)
            _min_body = float(getattr(self.config, "candle_angle_min_body_atr", 0.0) or 0.0)
            _out_mult = float(getattr(self.config, "candle_angle_atr_outlier_mult", 0.0) or 0.0)
            _outlier = False
            if _out_mult > 0 and len(self._atr_recent) > 0:
                _base = sum(self._atr_recent) / len(self._atr_recent)
                _outlier = self.atr > _out_mult * _base
            self.candle_angle_outlier = bool(_outlier)
            _atr_ok = self.atr >= _min_atr
            _body_ok = abs(_ratio) > (_min_body if _min_body > 0 else 0.0)
            if _atr_ok and _body_ok and not _outlier:
                self.candle_angle_deg = math.degrees(math.atan(_ratio))

        # --- Candle-angle formation event lock-in (inclusive boundary) ---
        if bool(getattr(self.config, "log_candle_angle_events", True)):
            _min_deg = float(getattr(self.config, "candle_angle_min_deg", 15.0) or 15.0)
            if (_min_deg > 0 and self.candle_angle_deg is not None
                    and self.prev_candle_angle_deg is not None):
                if (self.candle_angle_deg >= _min_deg
                        and self.prev_candle_angle_deg < _min_deg):
                    _inc_log.info(
                        "[candle-angle] BULL form @ %s angle=%.1f deg body_atr=%.3f",
                        ts, self.candle_angle_deg,
                        self.candle_body_atr_ratio
                        if self.candle_body_atr_ratio is not None else float("nan"),
                    )
                elif (self.candle_angle_deg <= -_min_deg
                        and self.prev_candle_angle_deg > -_min_deg):
                    _inc_log.info(
                        "[candle-angle] BEAR form @ %s angle=%.1f deg body_atr=%.3f",
                        ts, self.candle_angle_deg,
                        self.candle_body_atr_ratio
                        if self.candle_body_atr_ratio is not None else float("nan"),
                    )
        self.prev_candle_angle_deg = self.candle_angle_deg

        # --- VWAP ---
        typical = (high + low + close) / 3.0
        self.vwap_num += typical * volume
        self.vwap_den += volume

        # --- regime features (mirrors indicators.regime._compute_adx) ---
        reg_fast_period = max(1, int(getattr(self.config, "regime_ema_fast", 5) or 5))
        reg_slow_period = max(1, int(getattr(self.config, "regime_ema_slow", 13) or 13))
        adx_period = max(1, int(getattr(self.config, "regime_adx_period", 14) or 14))
        # _classify_regime always uses adjust=False (independent of
        # ema_adjust_true, which only governs the strategy EMA columns).
        af = self._alpha(reg_fast_period)
        as_ = self._alpha(reg_slow_period)
        if self._reg_fast_ema is None:
            reg_fast_new = close
            reg_slow_new = close
        else:
            reg_fast_new = af * close + (1.0 - af) * self._reg_fast_ema
            reg_slow_new = as_ * close + (1.0 - as_) * self._reg_slow_ema
        self._reg_fast_ema = reg_fast_new
        self._reg_slow_ema = reg_slow_new

        if self.prev_close is None:
            up_move = 0.0
            down_move = 0.0
        else:
            prev_high = self._highs[-1] if self._highs else high
            prev_low = self._lows[-1] if self._lows else low
            up = high - prev_high
            down = prev_low - low
            up_move = up if (up > down and up > 0) else 0.0
            down_move = down if (down > up and down > 0) else 0.0
        # pandas DataFrame.max(axis=1) skips NaN so the regime true range on
        # the first bar is high-low (unlike IndicatorEngine ATR above).
        tr_reg = (high - low) if tr is None else tr
        a_adx = 1.0 / adx_period
        if self._reg_atr is None:
            self._reg_atr = tr_reg
            self._reg_plus = up_move
            self._reg_minus = down_move
            # pandas dx at row 0 is NaN (plus_di == minus_di == 0 -> di_sum
            # is 0), and ewm(min_periods=1) ignores leading NaNs: ADX starts at
            # the first finite dx instead of being seeded with 0.
            self._reg_adx = None
            self._reg_adx_gap = 0
        else:
            self._reg_atr = a_adx * tr_reg + (1.0 - a_adx) * self._reg_atr
            self._reg_plus = a_adx * up_move + (1.0 - a_adx) * self._reg_plus
            self._reg_minus = a_adx * down_move + (1.0 - a_adx) * self._reg_minus
            atr_safe = self._reg_atr if self._reg_atr else 0.0
            plus_di = (100.0 * self._reg_plus / atr_safe) if atr_safe > 0 else None
            minus_di = (100.0 * self._reg_minus / atr_safe) if atr_safe > 0 else None
            di_sum = (plus_di + minus_di) if plus_di is not None else 0.0
            if di_sum != 0:
                dx = 100.0 * abs(plus_di - minus_di) / di_sum
                if self._reg_adx is None:
                    self._reg_adx = dx
                    self._reg_adx_gap = 0
                else:
                    step = 1 + self._reg_adx_gap
                    if step == 1:
                        self._reg_adx = a_adx * dx + (1.0 - a_adx) * self._reg_adx
                    else:
                        # pandas ewm(adjust=False, ignore_na=False): NaNs keep
                        # the previous output and the next valid sample is
                        # normalized by the decayed old weight + alpha.
                        w_old = (1.0 - a_adx) ** step
                        self._reg_adx = (
                            w_old * self._reg_adx + a_adx * dx
                        ) / (w_old + a_adx)
                    self._reg_adx_gap = 0
            elif self._reg_adx is not None:
                self._reg_adx_gap += 1

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self.prev_close = close
        self.last_ts = ts
        self.last_bar = dict(bar)
        self.bars += 1

    # ------------------------------------------------------------------
    # derived snapshot
    # ------------------------------------------------------------------
    def snapshot(self, timeframe: str = "1min", *,
                 provisional: bool = False) -> Dict[str, Any]:
        close = self.prev_close if self.prev_close is not None else 0.0
        atr = self.atr if self.atr is not None else 0.0
        ema_fast = self.ema_fast if self.ema_fast is not None else close
        ema_slow = self.ema_slow if self.ema_slow is not None else close
        vwap = (self.vwap_num / self.vwap_den) if self.vwap_den > 0 else close

        # regime classification matching indicators.regime._classify_regime.
        # NaN semantics matter: when atr/di_sum/adx is undefined pandas
        # comparisons are all False -> regime TRANSITION, regime_dir 0 and
        # regime_valid False (never a spurious RANGE from gap=0).
        adx_period = max(1, int(getattr(self.config, "regime_adx_period", 14) or 14))
        atr_safe = self._reg_atr if self._reg_atr else 0.0
        gap_atr: Optional[float] = None
        di_spread: Optional[float] = None
        if atr_safe > 0:
            reg_fast = self._reg_fast_ema if self._reg_fast_ema is not None else close
            reg_slow = self._reg_slow_ema if self._reg_slow_ema is not None else close
            gap_atr = (reg_fast - reg_slow) / atr_safe
            plus_di = 100.0 * (self._reg_plus or 0.0) / atr_safe
            minus_di = 100.0 * (self._reg_minus or 0.0) / atr_safe
            di_sum = plus_di + minus_di
            if di_sum != 0:
                di_spread = (plus_di - minus_di) / di_sum
        adx_value = self._reg_adx
        regime_valid = (
            adx_value is not None
            and gap_atr is not None
            and di_spread is not None
            and atr_safe > 0
            and self.bars > adx_period
        )
        if regime_valid:
            adx_trend = float(getattr(self.config, "regime_adx_trend_min", 22.0) or 22.0)
            adx_chop = float(getattr(self.config, "regime_adx_chop_max", 18.0) or 18.0)
            gap_trend = float(getattr(self.config, "regime_gap_atr_trend", 0.20) or 0.20)
            gap_chop = float(getattr(self.config, "regime_gap_atr_chop", 0.15) or 0.15)
            di_min = float(getattr(self.config, "regime_di_spread_min", 0.05) or 0.05)
            if adx_value >= adx_trend and gap_atr >= gap_trend and di_spread >= di_min:
                regime, regime_dir = "TREND_UP", 1
            elif adx_value >= adx_trend and gap_atr <= -gap_trend and di_spread <= -di_min:
                regime, regime_dir = "TREND_DOWN", -1
            elif adx_value < adx_chop and abs(gap_atr) < gap_chop:
                regime, regime_dir = "RANGE", 0
            else:
                regime = "TRANSITION"
                regime_dir = 1 if gap_atr >= gap_trend else (-1 if gap_atr <= -gap_trend else 0)
        else:
            regime, regime_dir = "TRANSITION", 0

        # momentum / breakout / early score
        lookback = min(10, len(self._closes) - 1)
        momentum = close - self._closes[-1 - lookback] if lookback > 0 else 0.0
        prior_high = max(list(self._highs)[:-1]) if len(self._highs) > 1 else close
        prior_low = min(list(self._lows)[:-1]) if len(self._lows) > 1 else close
        if close > prior_high:
            breakout_dir = 1
        elif close < prior_low:
            breakout_dir = -1
        else:
            breakout_dir = 0
        ema_gap_atr = (ema_fast - ema_slow) / atr if atr > 0 else 0.0
        slope_norm = (self.slope_fast_deg or 0.0) / 45.0
        vwap_side = 1 if close > vwap else (-1 if close < vwap else 0)
        momentum_norm = momentum / atr if atr > 0 else 0.0
        raw_score = (
            0.35 * max(-1.0, min(1.0, ema_gap_atr))
            + 0.20 * max(-1.0, min(1.0, slope_norm))
            + 0.20 * max(-1.0, min(1.0, momentum_norm))
            + 0.15 * vwap_side
            + 0.10 * breakout_dir
        )
        direction_bias = 1 if raw_score > 0.15 else (-1 if raw_score < -0.15 else 0)
        early_min_bars = max(1, min(self.min_warmup_bars,
                                    max(3, self.min_warmup_bars // 3)))
        ready_confirmed = self.bars >= self.min_warmup_bars
        ready_early = self.bars >= early_min_bars

        return {
            "datetime": self.last_ts,
            "timeframe": str(timeframe),
            "provisional": bool(provisional),
            "confirmed": not bool(provisional),
            "bars": self.bars,
            "close": close,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "atr": atr,
            "ema_fast_slope_deg": self.slope_fast_deg,
            "ema_fast_slope_norm": slope_norm,
            "ema_gap_atr": ema_gap_atr,
            "candle_angle_atr_deg": self.candle_angle_deg,
            "candle_body_atr_ratio": self.candle_body_atr_ratio,
            "candle_angle_outlier": self.candle_angle_outlier,
            "vwap": vwap,
            "vwap_side": vwap_side,
            "momentum": momentum,
            "breakout_dir": breakout_dir,
            "prior_high": prior_high,
            "prior_low": prior_low,
            "regime": regime,
            "regime_dir": regime_dir,
            "regime_valid": bool(regime_valid),
            "early_score": max(-1.0, min(1.0, raw_score)),
            "direction_bias": direction_bias,
            "ready_confirmed": bool(ready_confirmed),
            "ready_early": bool(ready_early),
            "ready": bool(ready_confirmed),
            "min_warmup_bars": self.min_warmup_bars,
        }


def _atr_period_for_tf(config, tf_str: str) -> int:
    """Mirror ``indicators.dag._resolve_atr_period`` for one timeframe.

    The batch pipeline resolves ATR length as
    ``round(atr_time_window_minutes / tf_minutes)`` when
    ``atr_use_time_window`` is on (default 60 -> 1min:60, 2min:30, 3min:20,
    5min:12), honours ``atr_period_override``, and falls back to the fixed
    ``atr_period`` otherwise. The incremental state must use the same value
    per timeframe or confirmed/provisional ATR would diverge from the batch
    engine.
    """
    override = getattr(config, "atr_period_override", None)
    if override is not None:
        try:
            return max(1, int(override))
        except (TypeError, ValueError):
            pass
    if not bool(getattr(config, "atr_use_time_window", True)):
        return max(1, int(getattr(config, "atr_period", 14) or 14))
    tw_minutes = int(getattr(config, "atr_time_window_minutes", 60) or 60)
    try:
        tf_min = int(str(tf_str).replace("min", ""))
    except ValueError:
        tf_min = 0
    if tf_min <= 0:
        return max(1, int(getattr(config, "atr_period", 14) or 14))
    return max(1, int(round(tw_minutes / tf_min)))


class IncrementalIndicatorEngine:
    """One timeframe: committed confirmed state + non-mutating preview."""

    def __init__(self, timeframe: str = "1min", *, fast: int = 9, slow: int = 15,
                 atr_period: int = 14, min_warmup_bars: int = 30, config=None):
        self.timeframe = str(timeframe)
        self._kwargs = dict(
            fast=fast, slow=slow, atr_period=atr_period,
            min_warmup_bars=min_warmup_bars, config=config,
        )
        self.confirmed = IncrementalIndicatorState(**self._kwargs)
        self.preview_updates = 0

    def update(self, bar: dict) -> Dict[str, Any]:
        """Commit a COMPLETED candle to the confirmed state."""
        self.confirmed.apply(bar)
        return self.confirmed.snapshot(self.timeframe, provisional=False)

    def seed(self, bars) -> int:
        count = 0
        for bar in bars or []:
            try:
                self.confirmed.apply(bar)
                count += 1
            except Exception:
                continue
        return count

    def preview(self, forming_bar: Optional[dict]) -> Dict[str, Any]:
        """Evaluate a forming/provisional candle without mutating confirmed state."""
        if forming_bar is None:
            return self.confirmed.snapshot(self.timeframe, provisional=True)
        clone = self.confirmed.copy()
        clone.apply(forming_bar)
        self.preview_updates += 1
        return clone.snapshot(self.timeframe, provisional=True)


class IncrementalIndicatorSet:
    """Per-timeframe incremental indicator engines."""

    def __init__(self, timeframes=(1, 2, 3, 5), *, min_warmup_bars: int = 30,
                 config=None):
        timeframes = tuple(int(t) for t in timeframes)
        self.timeframes = timeframes
        fast = int(getattr(config, "ema_fast_period", 9) or 9)
        slow = int(getattr(config, "ema_slow_period", 15) or 15)
        self.engines: Dict[str, IncrementalIndicatorEngine] = {
            f"{tf}min": IncrementalIndicatorEngine(
                f"{tf}min", fast=fast, slow=slow,
                atr_period=_atr_period_for_tf(config, f"{tf}min"),
                min_warmup_bars=min_warmup_bars, config=config,
            )
            for tf in timeframes
        }

    def update(self, tf: str, bar: dict) -> Dict[str, Any]:
        key = tf if tf.endswith("min") else f"{tf}min"
        engine = self.engines.get(key)
        if engine is None:
            return {}
        return engine.update(bar)

    def seed(self, tf: str, bars) -> int:
        key = tf if tf.endswith("min") else f"{tf}min"
        engine = self.engines.get(key)
        return engine.seed(bars) if engine is not None else 0

    def preview(self, tf: str, forming_bar: Optional[dict]) -> Dict[str, Any]:
        key = tf if tf.endswith("min") else f"{tf}min"
        engine = self.engines.get(key)
        return engine.preview(forming_bar) if engine is not None else {}

    def confirmed_snapshot(self, tf: str) -> Dict[str, Any]:
        key = tf if tf.endswith("min") else f"{tf}min"
        engine = self.engines.get(key)
        return engine.confirmed.snapshot(key, provisional=False) if engine is not None else {}
