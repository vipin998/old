"""ReversalEarlyGate: early reversal entries for the legacy signal path.

Late-entry fix (docs/Download reversal.md, §4–§7).  The legacy confirmation
stack (trend filters, volume filter, market-state gate, regime router) can
hold a valid reversal candidate out for tens of minutes - the Dec 29 trace
entered the 2min SELL at 11:02 although the bearish EMA crossover and strong
candles printed at 10:14-10:24.

This gate re-instates ONE early entry per fresh EMA-crossover event when the
completed-bar evidence is strong and every hard safety gate still passes:

* a bearish/bullish EMA crossover opened the event (completed bars only),
* the event is still fresh (age <= ``reversal_max_cross_age_bars``),
* the bar carries strong candle evidence (engulfing / big body, or an
  explicit body/close-location check against ``reversal_body_atr_min``),
* the fast EMA slope is already turning in the entry direction
  (``reversal_min_slope_atr``),
* price is not over-extended beyond ``reversal_max_extension_atr`` ATR
  from the fast EMA,
* hard gates hold: no chop veto, no warm-up/forming/partial bar, valid
  OHLC/ATR, inside the session entry window, direction allowed, pattern
  not blocklisted.

Hard vetoes (chop veto, session window, warm-up, forming, ATR/OHLC validity,
cooldown, loss locks, risk rules) are NOT bypassed.  Quality filters (trend
slope/alignment, volume, market state, regime router) are bypassed for the
single re-instated bar per event only.  An expired event can never be
revived by a later confirmed regime flip (late-entry protection); the normal
confirmed path remains available for independent setups.

Everything is disabled unless ``reversal_early_enabled=True`` (live env knob
``LIVE_EARLY_ENTRIES``).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from trading_engine.utils.guards import get_boolean, get_nonnegative_float

_log = logging.getLogger(__name__)

_BEAR_CANDLES = ("bearish engulfing", "bearish big body")
_BULL_CANDLES = ("bullish engulfing", "bullish big body")


class ReversalEarlyGate:
    """Adds at most one early reversal entry per crossover event."""

    @staticmethod
    def _crossover_mask(fast: pd.Series, slow: pd.Series, bearish: bool) -> pd.Series:
        cross = (
            (fast < slow)
            & (fast.shift(1) >= slow.shift(1))
        ) if bearish else (
            (fast > slow)
            & (fast.shift(1) <= slow.shift(1))
        )
        return cross.fillna(False).astype(bool)

    @staticmethod
    def _event_state(df: pd.DataFrame, direction: str) -> tuple[pd.Series, pd.Series]:
        """Return (event_id, event_age) series for one direction.

        event_id is ``<dir>:<bar_end_index>`` of the crossover bar that opened
        the event; event_age counts completed bars since that cross.
        """
        fast = pd.to_numeric(df["ema_fast"], errors="coerce")
        slow = pd.to_numeric(df["ema_slow"], errors="coerce")
        cross = ReversalEarlyGate._crossover_mask(
            fast, slow, bearish=(direction == "SHORT")
        )
        idx = pd.Series(df.index, index=df.index, dtype="int64")
        start = idx.where(cross).ffill()
        age = idx - start
        event_id = start.map(
            lambda i: f"{direction}:{i}" if pd.notna(i) else ""
        )
        return event_id, age

    @staticmethod
    def _evidence(df: pd.DataFrame, direction: str, config) -> pd.Series:
        """Strong candle + turning slope + acceptable extension (same bar)."""
        atr = pd.to_numeric(df["atr"], errors="coerce")
        close = pd.to_numeric(df["close"], errors="coerce")
        ema_fast = pd.to_numeric(df["ema_fast"], errors="coerce")
        ema_slow = pd.to_numeric(df["ema_slow"], errors="coerce")
        body_atr_min = get_nonnegative_float(
            config, "reversal_body_atr_min", 0.5
        )
        slope_atr_min = get_nonnegative_float(
            config, "reversal_min_slope_atr", 0.05
        )
        max_ext = get_nonnegative_float(
            config, "reversal_max_extension_atr", 2.5
        )
        valid_atr = (atr > 0).fillna(False)

        if direction == "SHORT":
            label = df["bearish_pattern"].fillna("").astype(str).str.strip().str.lower()
            label_candle = label.isin(_BEAR_CANDLES)
            body = (df["open"] - close).clip(lower=0.0)
            close_loc = ((close - df["low"]) / (df["high"] - df["low"])
                         .where((df["high"] - df["low"]) > 0))
            raw_candle = (
                (close < df["open"])
                & (body / atr.where(valid_atr) >= body_atr_min)
                & (close_loc.fillna(1.0) <= 0.25)
            )
            slope_ok = (
                (ema_fast.diff() / atr.where(valid_atr) < -slope_atr_min)
                & (ema_slow.diff() <= 0)
            )
            not_extended = (ema_fast - close) / atr.where(valid_atr) <= max_ext
        else:
            label = df["bullish_pattern"].fillna("").astype(str).str.strip().str.lower()
            label_candle = label.isin(_BULL_CANDLES)
            body = (close - df["open"]).clip(lower=0.0)
            close_loc = ((df["high"] - close) / (df["high"] - df["low"])
                         .where((df["high"] - df["low"]) > 0))
            raw_candle = (
                (close > df["open"])
                & (body / atr.where(valid_atr) >= body_atr_min)
                & (close_loc.fillna(1.0) <= 0.25)
            )
            slope_ok = (
                (ema_fast.diff() / atr.where(valid_atr) > slope_atr_min)
                & (ema_slow.diff() >= 0)
            )
            not_extended = (close - ema_fast) / atr.where(valid_atr) <= max_ext

        return (
            (label_candle | raw_candle.fillna(False).astype(bool))
            & slope_ok.fillna(False).astype(bool)
            & not_extended.fillna(True).astype(bool)
        ).fillna(False).astype(bool)

    @staticmethod
    def _hard_gate_ok(df: pd.DataFrame, ctx, direction: str) -> pd.Series:
        """Hard safety gates only - quality filters are deliberately absent."""
        config = ctx.config
        index = df.index
        ok = pd.Series(True, index=index, dtype=bool)

        if get_boolean(config, "reversal_respect_chop_veto", True) and \
                "chop_veto" in df.columns:
            ok &= ~df["chop_veto"].fillna(False).astype(bool)
        if "is_warmup" in df.columns:
            ok &= ~df["is_warmup"].fillna(False).astype(bool)
        if "is_forming" in df.columns:
            ok &= ~df["is_forming"].fillna(False).astype(bool)
        if "is_partial_session" in df.columns:
            ok &= ~df["is_partial_session"].fillna(False).astype(bool)
        if "ohlc_valid" in df.columns:
            ok &= df["ohlc_valid"].fillna(True).astype(bool)
        if "atr" in df.columns:
            ok &= pd.to_numeric(df["atr"], errors="coerce").fillna(
                np.nan).notna()
            ok &= pd.to_numeric(df["atr"], errors="coerce") > 0

        # Session entry window (same contract as EntryGates): use the
        # gate locals when EntryGates ran, else the config values.
        win_start = str(
            getattr(ctx, "win_start", "")
            or getattr(config, "session_entry_start", "")
            or ""
        ).strip()
        win_end = str(
            getattr(ctx, "win_end", "")
            or getattr(config, "session_entry_end", "")
            or ""
        ).strip()
        if (win_start or win_end) and "datetime" in df.columns:
            try:
                times = pd.to_datetime(df["datetime"]).dt.time
                if win_start:
                    ok &= pd.Series(
                        times >= pd.Timestamp(win_start).time(), index=index
                    )
                if win_end:
                    ok &= pd.Series(
                        times < pd.Timestamp(win_end).time(), index=index
                    )
            except Exception:
                pass

        if direction == "SHORT":
            ok &= bool(getattr(config, "allow_short", True))
        else:
            ok &= bool(getattr(config, "allow_long", True))

        blocked = {
            str(p).strip().lower()
            for p in (getattr(config, "blocked_patterns", None) or [])
            if str(p).strip()
        }
        if blocked:
            pat_col = "bearish_pattern" if direction == "SHORT" else "bullish_pattern"
            pat = df[pat_col].fillna("").astype(str).str.strip().str.lower()
            ok &= ~pat.isin(blocked)
        return ok.fillna(False).astype(bool)

    @staticmethod
    def apply(ctx):
        """Re-instate at most one reversal-early entry per crossover event."""
        df = ctx.df
        config = ctx.config
        index = df.index

        if not get_boolean(config, "reversal_early_enabled", False):
            return ctx

        if "ema_fast" not in df.columns or "ema_slow" not in df.columns:
            _log.warning("[reversal] skipped: EMA columns missing")
            return ctx

        max_age = int(getattr(config, "reversal_max_cross_age_bars", 5) or 5)
        added_long = pd.Series(False, index=index, dtype=bool)
        added_short = pd.Series(False, index=index, dtype=bool)

        for direction, added in (("LONG", added_long), ("SHORT", added_short)):
            event_id, age = ReversalEarlyGate._event_state(df, direction)
            alive = (age >= 0) & (age <= max_age) & (event_id != "")
            evidence = ReversalEarlyGate._evidence(df, direction, config)
            gates = ReversalEarlyGate._hard_gate_ok(df, ctx, direction)
            candidate = alive & evidence & gates
            if not bool(candidate.any()):
                continue
            if get_boolean(config, "reversal_one_entry_per_event", True):
                candidate = candidate & (
                    candidate.groupby(event_id).cumsum() == 1
                )
            added.loc[candidate] = True

        if bool(added_long.any()):
            ctx.long_entry = ctx.long_entry | added_long
        if bool(added_short.any()):
            ctx.short_entry = ctx.short_entry | added_short

        df["reversal_early_entry"] = (
            added_long | added_short
        ).reindex(index).fillna(False).astype(bool)
        if ctx.funnel is not None:
            ctx.funnel.snap("reversal_early", ctx.long_entry, ctx.short_entry)

        _log.info(
            "[reversal] tf=%s early entries | long=%d short=%d",
            ctx.tf_name, int(added_long.sum()), int(added_short.sum()),
        )
        return ctx


__all__ = ["ReversalEarlyGate"]
