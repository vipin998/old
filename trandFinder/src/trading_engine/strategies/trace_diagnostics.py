"""TraceDiagnostics: per-bar block reasons with value diagnostics.

Used by the opt-in pattern trace (``TRADING_ENGINE_TRACE_PATTERNS=1``):
for every candidate pattern bar the trace prints either a SIGNAL or a
``blocked (<reason>)`` line. ``fail_stage`` walks the funnel masks to name
the exact filter that killed a bar, and ``stage_diag`` attaches the actual
values (slopes, EMAs, volume, chop ratio, ...) to that reason.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from trading_engine.utils.timezone import OPENING_BELL_END

_log = logging.getLogger(__name__)

_opening_bell_override_logged = False


class TraceDiagnostics:
    """Per-bar block reasons and value diagnostics for the pattern trace."""

    @staticmethod
    def opening_bell_end():
        """End of the opening-bell suppression window (env-overridable).

        Default 09:30 (skip the first ~15 min of the session to avoid
        opening-auction noise). Set LIVE_OPENING_BELL_END=09:15 to allow
        entries on the first candles when the market gaps-and-goes - test it
        against a backtest before running it live.
        """
        global _opening_bell_override_logged
        _raw = os.getenv("LIVE_OPENING_BELL_END", "").strip()
        if _raw:
            try:
                _parsed = pd.Timestamp(_raw).time()
                if not _opening_bell_override_logged and _log.isEnabledFor(logging.DEBUG):
                    _log.debug("[trace] opening-bell end overridden: %s", _parsed)
                    _opening_bell_override_logged = True
                return _parsed
            except ValueError:
                _log.warning("[trace] invalid LIVE_OPENING_BELL_END=%r - using default 09:30", _raw)
        return OPENING_BELL_END

    @staticmethod
    def block_reason(df, idx, label, config):
        """Best-effort post-hoc reason a pattern bar did not become a signal."""
        if bool(df.loc[idx, "is_warmup"]):
            return "warmup"
        if "is_forming" in df.columns and bool(df.loc[idx, "is_forming"]):
            return "forming-bar"
        if pd.Timestamp(df.loc[idx, "datetime"]).time() < TraceDiagnostics.opening_bell_end():
            return "opening-bell"
        blocked = [
            str(p).strip().lower()
            for p in (getattr(config, "blocked_patterns", None) or [])
            if str(p).strip()
        ]
        if str(label).strip().lower() in blocked:
            return "blocked-pattern"
        if "Bullish" in str(label) and not bool(getattr(config, "allow_long", True)):
            return "longs-disabled"
        if "Bearish" in str(label) and not bool(getattr(config, "allow_short", True)):
            return "shorts-disabled"
        if "chop_veto" in df.columns and bool(df.loc[idx, "chop_veto"]):
            return "chop-veto"
        return "entry-filter"

    @staticmethod
    def fail_stage(df, idx, label, stages, ctx=None):
        """Name the first funnel stage that failed for a blocked candidate bar.

        ``stages`` holds the positional boolean masks snapshotted at every
        funnel stage and ``ctx`` the thresholds/derived series needed to
        explain the values. Returns ``(reason, diag)`` where ``diag`` is a
        human-readable " | key=value ..." suffix (or "").
        """
        try:
            pos = df.index.get_loc(idx)
        except KeyError:
            return "entry-filter", ""
        direction = 0 if str(label).startswith("Bullish") else 1
        for stage, masks in stages.items():
            arr = masks[direction]
            if pos >= len(arr):
                return "entry-filter", ""  # masks predate a re-index; give up safely
            if not bool(arr[pos]):
                diag = TraceDiagnostics.stage_diag(stage, pos, df, ctx or {}, direction)
                return f"entry-filter:{stage}", f" | {diag}" if diag else ""
        if "is_partial_session" in df.columns and bool(df.loc[idx, "is_partial_session"]):
            return "entry-filter:partial-session", ""
        return "entry-filter:cooldown-or-suppression", ""

    @staticmethod
    def stage_diag(stage, pos, df, ctx, direction):
        """Values at the bar for the failing funnel stage (trace mode only)."""

        def _v(col):
            if col not in df.columns:
                return float("nan")
            val = df[col].iloc[pos]
            try:
                return float(val)
            except (TypeError, ValueError):
                return val

        def _f(x):
            try:
                f = float(x)
                return "nan" if f != f else f"{f:.2f}"
            except (TypeError, ValueError):
                return str(x)

        _need = lambda need: f"need {'>=' if direction == 0 else '<='} {_f(need if direction == 0 else -need)}"

        if stage == "slope":
            _sf = ctx.get("slope_f_col", "ema_fast_slope_deg")
            _ss = ctx.get("slope_s_col", "ema_slow_slope_deg")
            return (f"slope_f={_f(_v(_sf))} "
                    f"slope_s={_f(_v(_ss))} {_need(float(ctx.get('min_slope') or 0))}")
        if stage == "align":
            return f"ema_f={_f(_v('ema_fast'))} ema_s={_f(_v('ema_slow'))}"
        if stage == "sideways":
            gap = abs(_v('ema_fast') - _v('ema_slow'))
            min_gap = ctx.get("side_min_gap")
            return f"gap={_f(gap)} min_gap={_f(min_gap[pos] if min_gap is not None else float('nan'))}"
        if stage == "strength":
            need = float(ctx.get("min_slope") or 0) * float(ctx.get("trend_strength") or 1)
            return f"slope_f={_f(_v('ema_fast_slope_deg'))} {_need(need)}"
        if stage == "absmin":
            return f"slope_f={_f(_v('ema_fast_slope_deg'))} {_need(float(ctx.get('abs_min_slope') or 0))}"
        if stage == "accel":
            avg = ctx.get("accel_avg")
            avg_at = avg[pos] if avg is not None and pos < len(avg) else float("nan")
            return f"slope_f={_f(_v('ema_fast_slope_deg'))} prev_avg={_f(avg_at)}"
        if stage == "htf":
            return f"htf={_v('htf_trend')} htf2={_v('htf2_trend')}"
        if stage == "price":
            return f"close={_f(_v('close'))} ema_f={_f(_v('ema_fast'))} ema_s={_f(_v('ema_slow'))}"
        if stage == "trendbars":
            up = ctx.get("trend_count_up")
            dn = ctx.get("trend_count_dn")
            n = int(ctx.get("min_trend_bars") or 0)
            up_at = int(up[pos]) if up is not None and pos < len(up) else "?"
            dn_at = int(dn[pos]) if dn is not None and pos < len(dn) else "?"
            return f"up_bars={up_at}/{n} dn_bars={dn_at}/{n}"
        if stage == "volume":
            sma = ctx.get("vol_sma")
            sma_at = sma[pos] if sma is not None and pos < len(sma) else float("nan")
            q = _v('volume_quality')
            q = q if isinstance(q, float) and q == q else 1.0  # NaN -> 1.0 (matches the filter's fillna)
            try:
                vol_f = f"{float(_v('volume')):.0f}"
            except (TypeError, ValueError):
                vol_f = "nan"
            return (f"vol={vol_f} sma={_f(sma_at)} mult={ctx.get('vol_mult')} "
                    f"q={_f(q)} relax={_f(ctx.get('vol_relax', 1.0))} min_vol={ctx.get('vol_min')}")
        if stage == "atrnan":
            return f"atr={_f(_v('atr'))}"
        if stage == "range":
            mr = ctx.get("min_range")
            mr_at = mr[pos] if mr is not None and pos < len(mr) else float("nan")
            return f"range={_f(_v('high') - _v('low'))} min={_f(mr_at)}"
        if stage == "session":
            t = df["datetime"].iloc[pos] if "datetime" in df.columns else float("nan")
            return f"time={pd.Timestamp(t).time()} win=[{ctx.get('win_start') or '-'},{ctx.get('win_end') or '-'})"
        if stage == "chop":
            ratio = ctx.get("chop_ratio")
            ratio_at = ratio[pos] if ratio is not None and pos < len(ratio) else float("nan")
            return f"ratio={_f(ratio_at)} max={_f(ctx.get('chop_max'))}"
        return ""
