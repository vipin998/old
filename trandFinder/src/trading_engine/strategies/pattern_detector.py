"""PatternDetector: candle-pattern detection + pattern-clearing filters.

Detects the six core patterns (Pin Bar / Engulfing / Big Body, bull and
bear), then clears patterns that are too extended from the fast EMA or below
the ATR floor - those bars are exhaustion/noise candidates, not entries.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)


class PatternDetector:
    """Candle-pattern detection and pattern-position/ATR-floor clearing."""

    @staticmethod
    def detect(df, config):
        """Add bullish_pattern/bearish_pattern columns (in place) and return df."""
        _min_atr = float(getattr(config, "min_atr_filter", 0.0) or 0.0)
        if _min_atr > 0:
            _atr_ok = df["atr"] >= _min_atr
        else:
            _atr_ok = pd.Series(True, index=df.index)

        _mult = float(getattr(config, "big_body_multiplier", 1.5) or 1.5)

        body = (df["close"] - df["open"]).abs()
        upper = df["high"] - df[["open", "close"]].max(axis=1)
        lower = df[["open", "close"]].min(axis=1) - df["low"]
        avg = body.rolling(10, min_periods=1).mean()

        bull = df["close"] > df["open"]
        bear = df["close"] < df["open"]
        pbull = bull.shift(1).fillna(False)
        pbear = bear.shift(1).fillna(False)

        bull_pin = bull & (lower >= body * 2) & (upper <= body * 0.75)
        bear_pin = bear & (upper >= body * 2) & (lower <= body * 0.75)
        bull_eng = bull & pbear & (df["open"] <= df["close"].shift(1)) & (df["close"] >= df["open"].shift(1))
        bear_eng = bear & pbull & (df["open"] >= df["close"].shift(1)) & (df["close"] <= df["open"].shift(1))
        bull_big = bull & (body >= avg * _mult)
        bear_big = bear & (body >= avg * _mult)

        df["bullish_pattern"] = np.select([bull_pin, bull_eng, bull_big], ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"], default="")
        df["bearish_pattern"] = np.select([bear_pin, bear_eng, bear_big], ["Bearish Pin Bar", "Bearish Engulfing", "Bearish Big Body"], default="")

        _n_bull = int((df["bullish_pattern"] != "").sum())
        _n_bear = int((df["bearish_pattern"] != "").sum())

        # Pattern position filter: clear patterns when price is too extended from EMA.
        # Patterns at extreme distances from EMAs are often exhaustion/false signals.
        _pat_pos_atr = float(getattr(config, "pattern_position_atr_mult", 2.0) or 2.0)
        _n_pos_cleared = 0
        if _pat_pos_atr > 0:
            _max_dist = df["atr"] * _pat_pos_atr
            _bull_extended = (df["close"] - df["ema_fast"]) > _max_dist
            df.loc[_bull_extended, "bullish_pattern"] = ""
            _bear_extended = (df["ema_fast"] - df["close"]) > _max_dist
            df.loc[_bear_extended, "bearish_pattern"] = ""
            _n_pos_cleared = int((_bull_extended | _bear_extended).sum())

        # Apply ATR floor filter: clear patterns where ATR is below threshold
        _n_atr_cleared = 0
        if _min_atr > 0:
            df.loc[~_atr_ok, "bullish_pattern"] = ""
            df.loc[~_atr_ok, "bearish_pattern"] = ""
            _n_atr_cleared = int((~_atr_ok).sum())

        _log.debug("[patterns] detected bull=%d bear=%d | position-cleared=%d "
                   "atr-floor-cleared=%d (atr_floor=%.2f pos_mult=%.2f big_body=%.2f)",
                   _n_bull, _n_bear, _n_pos_cleared, _n_atr_cleared,
                   _min_atr, _pat_pos_atr, _mult)
        return df
