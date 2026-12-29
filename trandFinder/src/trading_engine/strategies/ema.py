"""EMA 9/15 slope-and-pattern strategy (orchestrator).

The heavy lifting lives in focused pipeline classes, one job per file:

- ``IndicatorEngine``   - EMA/ATR/slopes (classic EWM or DAG, opt-in cache)
- ``WarmupPlanner``     - warmup/ATR-period/min-bars + partial sessions
- ``PatternDetector``   - candle patterns + position/ATR-floor clearing
- ``TrendFilters``      - the directional filter chain (up/down masks)
- ``EntryAssembler``    - alternative entries + regime/trend engine
- ``EntryGates``        - volume/range/direction/ATR/bias/session/chop gates
- ``SignalBuilder``     - signal assembly, labeling, blocklist/cooldown
- ``ExitPlanner``       - SL/TP, target widening/scaling, validation
- ``SignalSuppressor``  - blank signal columns for suppressed rows
- ``Funnel`` / ``TraceDiagnostics`` - diagnostics and the per-bar trace

``generate_signals`` walks that pipeline through a shared ``SweepContext``.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from trading_engine.utils.guards import (
    get_boolean,
    get_nonnegative_float,
    get_positive_float,
    get_positive_int,
    mark_readonly,
    resolve_config_value,
)

from .candidate_extraction import RawCandidateExtractor
from .entry_assembler import EntryAssembler
from .entry_gates import EntryGates
from .exit_planner import ExitPlanner
from .funnel import Funnel
from .indicator_engine import IndicatorEngine
from .pattern_detector import PatternDetector
from .reversal_early import ReversalEarlyGate
from .signal_builder import SignalBuilder
from .signal_decision_engine import SignalDecisionEngine
from .signal_suppressor import SignalSuppressor
from .sweep_context import SweepContext
from .trace_diagnostics import TraceDiagnostics
from .trend_filters import TrendFilters
from .warmup_planner import WarmupPlanner

_strategy_log = logging.getLogger(__name__)

# Trace/diagnostic helpers live in trace_diagnostics.TraceDiagnostics; the
# aliases keep the trace-loop call sites unchanged.
_opening_bell_end = TraceDiagnostics.opening_bell_end
_pattern_block_reason = TraceDiagnostics.block_reason
_trace_fail_stage = TraceDiagnostics.fail_stage
_stage_diag = TraceDiagnostics.stage_diag


def _pattern_trace_enabled() -> bool:
    """Opt-in per-bar pattern-decision trace (TRADING_ENGINE_TRACE_PATTERNS=1).

    Off by default: a full sweep can hold thousands of candidate bars, so the
    trace is deliberately explicit.
    """
    return (
        os.getenv("TRADING_ENGINE_TRACE_PATTERNS", "").strip().lower()
        in ("1", "true", "yes", "on")
    )


class EMAStrategy:
    # Warmup / ATR-period / partial-session planning lives in
    # warmup_planner.WarmupPlanner; the staticmethod names are kept so
    # existing callers (optimizer preflight, tests) are unaffected.
    _compute_warmup_bars = staticmethod(WarmupPlanner.compute_warmup_bars)
    _resolve_atr_period = staticmethod(WarmupPlanner.resolve_atr_period)
    min_bars_required = staticmethod(WarmupPlanner.min_bars_required)
    _apply_partial_session_handling = staticmethod(WarmupPlanner.apply_partial_session_handling)

    def generate_signals(self, data, config):
        if data.empty:
            raise ValueError("Market data is empty")

        tf_name = getattr(getattr(config, "timeframe", None), "value", "?")
        _strategy_log.debug("[strategy] generate_signals | tf=%s bars=%d fast=%s slow=%s",
                            tf_name, len(data),
                            getattr(config, "ema_fast_period", "?"),
                            getattr(config, "ema_slow_period", "?"))
        mark_readonly(data, config)
        df = data.copy()
        if df["datetime"].is_monotonic_increasing:
            df = df.reset_index(drop=True)
        else:
            df = df.sort_values("datetime").reset_index(drop=True)
        df = self._apply_partial_session_handling(df, config)
        if df.empty:
            raise ValueError("Market data is empty after partial-session trim")

        partial_summary = df.attrs.get("_partial_session_summary", {})
        handling = str(partial_summary.get("handling") or
                       getattr(config, "partial_session_handling", "trim") or "trim")

        fast = int(config.ema_fast_period or 9)
        slow = int(config.ema_slow_period or 15)
        atr_period = self._resolve_atr_period(config)

        max_period = max(fast, slow, atr_period)
        warmup_mult = resolve_config_value(
            config, "nan_guard_min_warmup_mult", 2, get_positive_int,
            int(getattr(config, "nan_guard_min_warmup_mult", 2) or 2),
        )
        min_required = EMAStrategy.min_bars_required(config)
        if len(df) < min_required:
            raise ValueError(
                f"[NAN-GUARD] Insufficient data: {len(df)} bars < "
                f"{min_required} required (max indicator period {max_period} × "
                f"{warmup_mult} warmup multiplier). Increase date range or "
                f"reduce indicator periods.")

        min_slope = resolve_config_value(
            config, "min_slope_degrees", 30.0, get_nonnegative_float,
            float(config.min_slope_degrees or 30),
        )
        # Per-timeframe slope multiplier: sub-5min TFs need steeper slopes to filter noise
        _tf_val = getattr(config, "timeframe", None)
        if _tf_val and not bool(getattr(config, "legacy_entry_mode", False)):
            _tf_str = _tf_val.value if hasattr(_tf_val, "value") else str(_tf_val)
            _slope_mult = {"1min": 1.3, "2min": 1.2, "3min": 1.15, "5min": 1.1}.get(_tf_str, 1.0)
            min_slope *= _slope_mult
        rr = resolve_config_value(
            config, "risk_reward_ratio", 2.0, get_positive_float,
            float(config.risk_reward_ratio or 2),
        )
        big_body_mult = resolve_config_value(
            config, "big_body_multiplier", 1.5, get_positive_float,
            float(config.big_body_multiplier or 1.5),
        )

        use_dag = bool(getattr(config, "indicator_dag_mode", False))
        df = IndicatorEngine.compute(df, config, tf_name, fast, slow, atr_period)

        warmup_bars = self._compute_warmup_bars(config, fast, slow, atr_period)
        df["is_warmup"] = pd.Series(False, index=df.index)
        if warmup_bars > 0:
            df.loc[df.index < warmup_bars, "is_warmup"] = True

        # Warm-up extension for a partial first day: when the range starts
        # mid-session, EMA/ATR are seeded on partial-day data. Extend the warm-up
        # window through the end of the first day so no signal fires until a
        # full day's worth of session data is available. Only in "include" mode;
        # "warn_only" keeps the range untouched.
        if (handling == "include"
                and partial_summary.get("partial_first_day")
                and warmup_bars > 0
                and "datetime" in df.columns):
            first_date = partial_summary.get("first_date")
            try:
                _dates = pd.to_datetime(df["datetime"]).dt.date
                _first_day_last = int(df.index[_dates == first_date].max())
            except Exception:
                _first_day_last = -1
            if _first_day_last >= 0:
                extended = max(warmup_bars, _first_day_last + 1)
                df.loc[df.index < extended, "is_warmup"] = True
                if extended > warmup_bars:
                    warmup_bars = extended
                    print(f"  [PARTIAL-SESSION] Warm-up extended to {warmup_bars} bars "
                          f"(partial first day {first_date})")

        # Post-EMA NaN check: verify no NaN beyond the warm-up window
        if bool(getattr(config, "ema_nan_check_post", True)):
            _post_warmup = ~df["is_warmup"]
            for _col in ["ema_fast", "ema_slow", "ema_fast_slope_deg", "ema_slow_slope_deg"]:
                if _col not in df.columns:
                    continue
                _nan_beyond = int((_post_warmup & df[_col].isna()).sum())
                if _nan_beyond > 0:
                    raise ValueError(
                        f"[EMA-CHECK] '{_col}' has {_nan_beyond} NaN values beyond the warm-up "
                        f"window ({warmup_bars} bars). This indicates a seed-NaN propagation "
                        f"failure — the first EMA value was NaN and corrupted the entire series. "
                        f"Ensure ema_seed_first_valid=True and check source data quality."
                    )

        # ---- Shared sweep context: everything the pipeline classes need ----
        ctx = SweepContext(
            df=df, config=config, tf_name=tf_name,
            fast=fast, slow=slow, atr_period=atr_period,
            warmup_bars=warmup_bars, handling=handling,
            partial_summary=partial_summary,
            min_slope=min_slope, rr=rr, big_body_mult=big_body_mult,
            use_dag=use_dag,
        )

        # ---- Pipeline ----
        ctx.df = PatternDetector.detect(ctx.df, config)
        # Raw per-method candidates are extracted BEFORE TrendFilters'
        # restrictive chain (Phase 2.1; additive, never touches legacy masks).
        ctx = RawCandidateExtractor.extract(ctx)
        ctx.funnel = Funnel(
            _strategy_log.isEnabledFor(logging.DEBUG),
            _pattern_trace_enabled() and _strategy_log.isEnabledFor(logging.DEBUG),
        )
        ctx.funnel.snap("pattern", ctx.df["bullish_pattern"] != "",
                        ctx.df["bearish_pattern"] != "")
        ctx = TrendFilters.apply(ctx)
        ctx = EntryAssembler.apply(ctx)
        ctx = EntryGates.apply(ctx)
        # Early reversal entries (opt-in, hard gates intact): re-instate at
        # most one entry per fresh EMA-crossover event with strong candle
        # evidence, so a confirmed reversal is not held out until the slow
        # regime/market-state confirmation flips (late-entry fix).
        if get_boolean(config, "reversal_early_enabled", False):
            ctx = ReversalEarlyGate.apply(ctx)
        _decision_engine_on = get_boolean(
            config, "signal_decision_engine_enabled", False
        )
        if _decision_engine_on:
            ctx = SignalDecisionEngine.evaluate(ctx)

        _funnel_line = ctx.funnel.line()
        if _funnel_line is not None:
            _strategy_log.debug(
                "[strategy] funnel | %s | %s", _funnel_line[0], _funnel_line[1],
            )

        # Per-bar diagnostics context (trace mode only): thresholds and the
        # derived series needed to explain a blocked bar's actual values.
        _trace_ctx = None
        _trace_stages = ctx.funnel.trace_masks
        if _trace_stages is not None:
            df = ctx.df
            _trace_ctx = {
                "min_slope": ctx.slope_thresh,
                "slope_f_col": ctx.slope_f_col,
                "slope_s_col": ctx.slope_s_col,
                "trend_strength": ctx.trend_strength,
                "abs_min_slope": ctx.abs_min_slope,
                "slope_accel_bars": ctx.slope_accel_bars,
                "min_trend_bars": ctx.min_trend_bars,
                "warmup_bars": ctx.warmup_bars,
                "win_start": ctx.win_start,
                "win_end": ctx.win_end,
                "chop_max": ctx.chop_max,
            }
            if ctx.slope_accel_bars > 0:
                _trace_ctx["accel_avg"] = (
                    df[ctx.slope_f_col]
                    .rolling(ctx.slope_accel_bars, min_periods=ctx.slope_accel_bars)
                    .mean().shift(1).to_numpy()
                )
            if ctx.min_trend_bars > 0:
                _trace_ctx["trend_count_up"] = (
                    (df[ctx.slope_f_col] > 0)
                    .rolling(ctx.min_trend_bars, min_periods=ctx.min_trend_bars)
                    .sum().to_numpy()
                )
                _trace_ctx["trend_count_dn"] = (
                    (df[ctx.slope_f_col] < 0)
                    .rolling(ctx.min_trend_bars, min_periods=ctx.min_trend_bars)
                    .sum().to_numpy()
                )
            _trace_ctx["side_min_gap"] = (
                df["close"].rolling(10, min_periods=1).std().fillna(0).to_numpy() * 0.05
            )
            if ctx.vol_ctx:
                _trace_ctx["vol_sma"] = ctx.vol_ctx["sma"]
                _trace_ctx["vol_mult"] = ctx.vol_ctx["mult"]
                _trace_ctx["vol_min"] = ctx.vol_ctx["min_vol"]
                _trace_ctx["vol_relax"] = ctx.vol_ctx["relax"]
            if ctx.min_range_atr > 0:
                _trace_ctx["min_range"] = (df["atr"] * ctx.min_range_atr).to_numpy()
            if ctx.chop_max > 0 and "close" in df.columns:
                _cw = max(2, int(getattr(ctx.config, "live_chop_veto_window", 60) or 60))
                _c_sum = df["close"].diff().abs().rolling(
                    _cw, min_periods=_cw).sum()
                if "high" in df.columns and "low" in df.columns:
                    _c_rng = (
                        df["high"].rolling(_cw, min_periods=_cw).max()
                        - df["low"].rolling(_cw, min_periods=_cw).min()
                    )
                else:
                    _c_rng = (
                        df["close"].rolling(_cw, min_periods=_cw).max()
                        - df["close"].rolling(_cw, min_periods=_cw).min()
                    )
                _trace_ctx["chop_ratio"] = (
                    _c_sum / _c_rng.replace(0, np.nan)).to_numpy()

        # Per-bar pattern-decision trace (opt-in): capture the candidate bars
        # here because the assembly and suppression blocks below clear the
        # pattern columns.
        _pattern_candidates = None
        if _pattern_trace_enabled() and _strategy_log.isEnabledFor(logging.DEBUG):
            _pattern_candidates = {}
            for _i in ctx.df.index:
                _b = str(ctx.df.loc[_i, "bullish_pattern"] or "")
                _s = str(ctx.df.loc[_i, "bearish_pattern"] or "")
                if _b:
                    _pattern_candidates[_i] = _b
                elif _s:
                    _pattern_candidates[_i] = _s

        ctx = SignalBuilder.apply(ctx)
        ctx = ExitPlanner.apply(ctx)
        df = ctx.df

        if warmup_bars > 0:
            warmup_mask = df["is_warmup"]
            warmup_signal_count = int((warmup_mask & (df["signal"] != 0)).sum())
            if warmup_signal_count > 0:
                SignalSuppressor.suppress(df, warmup_mask, "warmup", clear_levels=True)
                print(f"  [WARMUP] Suppressed {warmup_signal_count} signal(s) in first {warmup_bars} warm-up bars")

            df.attrs["warmup_bars"] = warmup_bars

        if bool(getattr(config, "live_only_closed_bars", True)) and "is_forming" in df.columns:
            forming_mask = df["is_forming"]
            forming_signal_count = int((forming_mask & (df["signal"] != 0)).sum())
            if forming_signal_count > 0:
                SignalSuppressor.suppress(df, forming_mask, "forming-bar", clear_levels=True)
                print(f"  [LIVE] Suppressed {forming_signal_count} signal(s) on forming bar(s)")

        # Suppress signals on partial sessions (include mode). Session-context
        # indicators (VWAP, session VAH/VAL, ORB range) are undefined on partial
        # days; any signal that fired there is dropped so partial-day data can't
        # corrupt results.
        if handling == "include" and "is_partial_session" in df.columns:
            partial_mask = df["is_partial_session"].astype(bool)
            partial_signal_count = int((partial_mask & (df["signal"] != 0)).sum())
            if partial_signal_count > 0:
                SignalSuppressor.suppress(df, partial_mask, "partial-session", clear_levels=True)
                print(f"  [PARTIAL-SESSION] Suppressed {partial_signal_count} signal(s) "
                      f"on partial-session bars")

        if not bool(getattr(config, "partial_session_marker_column", True)) \
                and "is_partial_session" in df.columns:
            df = df.drop(columns=["is_partial_session"])

        if _strategy_log.isEnabledFor(logging.DEBUG):
            _sig_df = df.loc[df["signal"] != 0]
            if not _sig_df.empty:
                _strategy_log.debug(
                    "[strategy] entries | total=%d scalp=%d trend=%d | %s",
                    len(_sig_df),
                    int((_sig_df["entry_engine"] == "scalp").sum()),
                    int((_sig_df["entry_engine"] == "trend").sum()),
                    _sig_df["pattern"].value_counts().to_dict(),
                )

        _strategy_log.debug(
            "[strategy] signals done | buys=%d sells=%d warmup_suppressed handled",
            int((df["signal"] == 1).sum()),
            int((df["signal"] == -1).sum()),
        )

        # Decision-engine shadow finalization: attach final legacy_signal
        # (after all suppressions) and write candidate audit / shadow compare
        # only when an output directory is configured.  Never mutates
        # df["signal"].
        if _decision_engine_on:
            ctx = SignalDecisionEngine.finalize(ctx)

        # Per-bar pattern decisions: every candidate candle pattern and its
        # outcome (SIGNAL with entry/SL/TP, or blocked with the reason).
        if _pattern_candidates:
            for _i, _label in _pattern_candidates.items():
                _sig = int(df.loc[_i, "signal"])
                _ts = df.loc[_i, "datetime"]
                if _sig != 0:
                    _sl = df.loc[_i, "stop_loss"]
                    _tp = df.loc[_i, "target"]
                    _sl_atr = float("nan")
                    try:
                        _atr_v = float(df.loc[_i, "atr"])
                        _ep_v = float(df.loc[_i, "entry_price"])
                        _sl_v = float(_sl)
                        if _atr_v == _atr_v and _sl_v == _sl_v and _atr_v != 0:
                            _sl_atr = abs(_ep_v - _sl_v) / _atr_v
                    except (TypeError, ValueError):
                        pass
                    _strategy_log.debug(
                        "[strategy] pattern: %s %s %s -> SIGNAL %s "
                        "entry=%.2f sl=%.2f tp=%s atr=%.2f sl_atr=%.2f slope_f=%.1f slope_s=%.1f",
                        tf_name, _ts, _label,
                        "BUY" if _sig == 1 else "SELL",
                        float(df.loc[_i, "entry_price"]),
                        float(_sl) if pd.notna(_sl) else float("nan"),
                        "%.2f" % _tp if pd.notna(_tp) else "-",
                        float(df.loc[_i, "atr"]) if pd.notna(df.loc[_i, "atr"]) else float("nan"),
                        _sl_atr,
                        float(df.loc[_i, "ema_fast_slope_deg"])
                        if pd.notna(df.loc[_i, "ema_fast_slope_deg"]) else float("nan"),
                        float(df.loc[_i, "ema_slow_slope_deg"])
                        if pd.notna(df.loc[_i, "ema_slow_slope_deg"]) else float("nan"),
                    )
                else:
                    _reason = _pattern_block_reason(df, _i, _label, config)
                    _diag = ""
                    if _reason == "entry-filter" and _trace_stages is not None:
                        _reason, _diag = _trace_fail_stage(
                            df, _i, _label, _trace_stages, _trace_ctx)
                    elif _reason == "warmup" and _trace_ctx is not None:
                        _diag = f" | warmup_bars={_trace_ctx.get('warmup_bars')}"
                    elif _reason == "opening-bell" and "datetime" in df.columns:
                        _diag = f" | time={pd.Timestamp(df.loc[_i, 'datetime']).time()}"
                    _strategy_log.debug(
                        "[strategy] pattern: %s %s %s -> blocked (%s)%s",
                        tf_name, _ts, _label,
                        _reason,
                        _diag,
                    )
        return df
