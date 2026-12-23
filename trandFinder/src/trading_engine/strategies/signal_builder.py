"""SignalBuilder: turn entry masks into signal rows.

Initializes the signal columns, writes BUY/SELL rows from the final entry
masks, labels alternative entry methods and the trend engine, builds the
composite DIRECTION:ENGINE:TRIGGER reason, then applies the pattern
blocklist, the opening-bell suppression and the signal cooldown.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .signal_suppressor import SignalSuppressor

_log = logging.getLogger(__name__)


class SignalBuilder:
    """Signal assembly, labeling and first-pass suppression."""

    @staticmethod
    def apply(ctx):
        df = ctx.df
        config = ctx.config
        long_entry = ctx.long_entry
        short_entry = ctx.short_entry
        em = ctx.entry_methods
        _log.debug("[signalbuilder] start | long=%d short=%d",
                   int(long_entry.sum()), int(short_entry.sum()))

        df["signal"] = 0
        df["entry_price"] = np.nan
        df["entry_trigger"] = np.nan
        df["stop_loss"] = np.nan
        df["target"] = np.nan
        df["pattern"] = ""
        df["signal_reason"] = ""
        df["entry_engine"] = ""

        # Multiple take-profit support
        multi_tp = getattr(config, "multiple_take_profit", {})
        if multi_tp and multi_tp.get("enabled", False):
            levels = multi_tp.get("levels", [])
            for i, level in enumerate(levels):
                df[f"target_level_{i+1}"] = np.nan
                df[f"target_level_{i+1}_pct"] = level.get("percentage", 0)
        else:
            df["target_level_1"] = np.nan
            df["target_level_1_pct"] = 100

        df.loc[long_entry, "signal"] = 1
        df.loc[long_entry, "entry_price"] = df.loc[long_entry, "close"]
        df.loc[long_entry, "entry_trigger"] = df.loc[long_entry, "high"]
        df.loc[long_entry, "pattern"] = df.loc[long_entry, "bullish_pattern"]

        df.loc[short_entry, "signal"] = -1
        df.loc[short_entry, "entry_price"] = df.loc[short_entry, "close"]
        df.loc[short_entry, "entry_trigger"] = df.loc[short_entry, "low"]
        df.loc[short_entry, "pattern"] = df.loc[short_entry, "bearish_pattern"]

        # Override pattern names for alternative entry methods (keep original if candle pattern exists)
        # Use separate masks for long and short to avoid mismatching patterns with signal direction
        _no_candle_long = (df["bullish_pattern"] == "") & (df["signal"] == 1)
        _no_candle_short = (df["bearish_pattern"] == "") & (df["signal"] == -1)
        _overrides = (
            ("xlong", "xshort", "EMA Crossover"),
            ("plong", "pshort", "Pullback"),
            ("blong", "bshort", "Breakout"),
            ("slong", "sshort", "Strong Trend"),
        )
        for _lkey, _skey, _name in _overrides:
            if em[_lkey].any():
                df.loc[em[_lkey] & _no_candle_long, "pattern"] = _name
            if em[_skey].any():
                df.loc[em[_skey] & _no_candle_short, "pattern"] = _name

        # Default engine label: every entry so far is a scalp-type entry.
        df.loc[df["signal"] != 0, "entry_engine"] = "scalp"

        # Trend-engine entries: label with their specific entry type and mark
        # the engine so the backtester applies trend trailing / regime exits.
        if ctx.trend_long.any() or ctx.trend_short.any():
            _trend_rows = (df["signal"] != 0) & (ctx.trend_long | ctx.trend_short)
            df.loc[_trend_rows, "pattern"] = ctx.trend_kind[_trend_rows]
            df.loc[_trend_rows, "entry_engine"] = "trend"

        if _log.isEnabledFor(logging.DEBUG):
            _alt_names = {"EMA Crossover", "Pullback", "Breakout", "Strong Trend"}
            _sig = df["signal"] != 0
            _trend = ctx.trend_long | ctx.trend_short
            _alt_n = int((_sig & ~_trend & df["pattern"].isin(_alt_names)).sum())
            _candle_n = int((_sig & ~_trend & ~df["pattern"].isin(_alt_names)).sum())
            _log.debug("[signalbuilder] labels | signals=%d candle=%d alt=%d trend=%d",
                       int(_sig.sum()), _candle_n, _alt_n, int(_trend.sum()))

        # Composite signal reason: DIRECTION:ENGINE:TRIGGER so every buy/sell
        # is auditable (e.g. "BUY:scalp:Bullish Engulfing",
        # "SELL:trend:Trend Resumption"). Suppression blocks below reset it
        # to "" when the signal is dropped.
        _sig_reason_rows = df["signal"] != 0
        if _sig_reason_rows.any():
            df.loc[_sig_reason_rows, "signal_reason"] = (
                df.loc[_sig_reason_rows, "signal"].map({1: "BUY", -1: "SELL"})
                + ":"
                + df.loc[_sig_reason_rows, "entry_engine"].astype(str)
                + ":"
                + df.loc[_sig_reason_rows, "pattern"].astype(str)
            )

        # Explicit pattern blocklist. Applied after every entry method has been
        # labelled, so it can suppress candle patterns and alternative entries
        # alike. Direction masks must also be cleared to stop the SL/TP block
        # below from re-populating a suppressed signal.
        _blocked = [
            str(p).strip().lower()
            for p in (getattr(config, "blocked_patterns", None) or [])
            if str(p).strip()
        ]
        if _blocked:
            _blocked_mask = (
                df["pattern"].astype(str).str.strip().str.lower().isin(_blocked)
                & (df["signal"] != 0)
            )
            if _blocked_mask.any():
                long_entry = long_entry & ~_blocked_mask
                short_entry = short_entry & ~_blocked_mask
                SignalSuppressor.suppress(df, _blocked_mask, "blocklist")

        # Skip trading during first ~15 min of the session (9:15-9:30)
        # to avoid opening-bell noise and erratic price action. The window
        # end is env-overridable (LIVE_OPENING_BELL_END).
        if "datetime" in df.columns and not df.empty:
            from .trace_diagnostics import TraceDiagnostics
            _ob_end = TraceDiagnostics.opening_bell_end()
            _early = (df["signal"] != 0) & (df["datetime"].dt.time < _ob_end)
            if _early.any():
                SignalSuppressor.suppress(df, _early, "opening-bell")

        # Signal cooldown: blank out signals that fire too soon after a
        # previous signal in the same direction.
        cooldown_enabled = bool(getattr(config, "cooldown_enabled", False))
        cooldown_bars = int(getattr(config, "min_bars_between_trades", 0) or 0)
        if cooldown_enabled:
            cooldown_bars = int(getattr(config, "cooldown_bars", 2) or 2)
            cooldown_by_tf = getattr(config, "cooldown_bars_by_tf", {})
            if cooldown_by_tf:
                tf_value = getattr(config, "timeframe", None)
                if tf_value:
                    tf_str = tf_value.value if hasattr(tf_value, "value") else str(tf_value)
                    if tf_str in cooldown_by_tf:
                        cooldown_bars = int(cooldown_by_tf[tf_str])
        if cooldown_bars > 0:
            signal_mask = df["signal"] != 0
            signal_indices = df.index[signal_mask].tolist()
            last_idx = {}
            _cooled = []
            for idx in signal_indices:
                sig_dir = df.loc[idx, "signal"]
                last = last_idx.get(sig_dir, -cooldown_bars - 1)
                if idx - last <= cooldown_bars:
                    _cooled.append(idx)
                else:
                    last_idx[sig_dir] = idx
            if _cooled:
                _cooled_mask = pd.Series(False, index=df.index)
                _cooled_mask.loc[_cooled] = True
                SignalSuppressor.suppress(df, _cooled_mask, "cooldown")

        ctx.long_entry = long_entry
        ctx.short_entry = short_entry
        _log.debug("[signalbuilder] assembled | signals=%d long=%d short=%d",
                   int((df["signal"] != 0).sum()),
                   int((df["signal"] == 1).sum()),
                   int((df["signal"] == -1).sum()))
        return ctx
