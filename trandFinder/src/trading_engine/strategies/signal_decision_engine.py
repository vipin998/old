"""SignalDecisionEngine: per-candidate stage classification + arbitration.

Phase 3 (shadow first) component.  It evaluates raw per-method candidates
produced before TrendFilters (``RawCandidateExtractor``), classifies each one
with completed-bar evidence only, applies pattern-quality eligibility
(``PatternEligibilityEvaluator``, disabled by default), and arbitrates at most
one directional candidate per bar with a deterministic method priority.

Design invariants (implementation plan §3 / improvment2.md §1–§4):

* ``signal_stage`` is an independent per-bar quality classification
  (``EARLY`` / ``CONFIRMED`` / ``STRONG`` / ``REJECTED`` / ``NO_SIGNAL``; and
  ``NOT_SELECTED`` for non-selected arbitration losers).  It is never written
  into ``EarlyEntryState``, whose lifecycle stays event-driven.
* Hard vetoes (chop, session/lunch, forming/partial bar, risk, invalid
  OHLC/ATR, cooldown, disabled direction) always force
  ``signal_executable=False`` — including ``EARLY``.
* EARLY execution additionally requires the separately approved
  ``early_entries_enabled`` policy (which requires
  ``section18_early_entry=True`` in schema validation).
* Diagnostic dataframe columns are written only when
  ``signal_decision_engine_enabled=True``; the legacy ``signal`` column is
  never touched here.  Shadow comparison/audit is written from ``finalize``
  after the legacy path has produced final signals, only when an output
  directory is configured.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from trading_engine.monitoring.candidate_audit import (
    CandidateAuditWriter,
    make_candidate_id,
)
from trading_engine.monitoring.shadow import ShadowModeComparator
from trading_engine.strategies.pattern_eligibility import PatternEligibilityEvaluator
from trading_engine.utils.guards import (
    get_boolean,
    get_nonnegative_float,
    get_positive_float,
)

_log = logging.getLogger(__name__)

STAGE_EARLY = "EARLY"
STAGE_CONFIRMED = "CONFIRMED"
STAGE_STRONG = "STRONG"
STAGE_REJECTED = "REJECTED"
STAGE_NO_SIGNAL = "NO_SIGNAL"
STAGE_NOT_SELECTED = "NOT_SELECTED"

DIAGNOSTIC_COLUMNS = (
    "candidate_direction",
    "signal_stage",
    "signal_executable",
    "signal_block_reason",
    "entry_method",
    "feature_available_at",
    "legacy_signal",
    "proposed_signal",
)

_METHOD_MASK_KEYS = (
    ("EMA_CROSSOVER", "xlong", "xshort"),
    ("PULLBACK", "plong", "pshort"),
    ("BREAKOUT", "blong", "bshort"),
    ("PATTERN_FREE", "slong", "sshort"),
)

_STAGE_RANK = {
    STAGE_STRONG: 5,
    STAGE_CONFIRMED: 4,
    STAGE_EARLY: 3,
    STAGE_REJECTED: 2,
    STAGE_NOT_SELECTED: 1,
    STAGE_NO_SIGNAL: 0,
}


@dataclass
class EntryCandidate:
    """Per-candidate contract from improvment2.md §4 (+ bar_end/evidence)."""

    candidate_id: str
    direction: int
    method: str
    stage: str = STAGE_NO_SIGNAL
    eligible: bool = False
    rejection_reasons: List[str] = field(default_factory=list)
    bar_end: Any = None
    index: Any = None
    raw_pattern: str = ""
    pattern_eligible: bool = True
    execution_alignment: str = ""
    htf_alignment: str = ""
    regime_alignment: str = ""
    chop_veto: bool = False
    market_state: str = ""
    early_entry_state: str = ""
    hard_gate_passed: bool = False
    signal_executable: bool = False
    legacy_signal: int = 0
    proposed_signal: int = 0
    signal_block_reason: str = ""
    feature_available_at: Any = None
    selected: bool = False
    evaluated_stage: str = STAGE_NO_SIGNAL

    def to_audit_record(self, instrument: str = "", timeframe: str = "") -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "instrument": instrument,
            "timeframe": timeframe,
            "bar_end": self.bar_end,
            "entry_method": self.method,
            "candidate_direction": self.direction,
            "raw_pattern": self.raw_pattern,
            "pattern_eligible": bool(self.pattern_eligible),
            "execution_alignment": self.execution_alignment,
            "htf_alignment": self.htf_alignment,
            "regime_alignment": self.regime_alignment,
            "chop_veto": bool(self.chop_veto),
            "market_state": self.market_state,
            "early_entry_state": self.early_entry_state,
            "signal_stage": self.stage,
            "hard_gate_passed": bool(self.hard_gate_passed),
            "signal_executable": bool(self.signal_executable),
            "legacy_signal": int(self.legacy_signal or 0),
            "proposed_signal": int(self.proposed_signal or 0),
            "signal_block_reason": self.signal_block_reason,
            "feature_available_at": (
                self.feature_available_at
                if self.feature_available_at is not None else self.bar_end
            ),
        }


def _series_bool(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col].fillna(False).astype(bool)
    return pd.Series(False, index=df.index, dtype=bool)


def _numeric(df: pd.DataFrame, col: str) -> Optional[pd.Series]:
    if col not in df.columns:
        return None
    return pd.to_numeric(df[col], errors="coerce")


def _as_mask(value, index) -> pd.Series:
    if value is None:
        return pd.Series(False, index=index, dtype=bool)
    if isinstance(value, pd.Series):
        s = value.reindex(index).fillna(False).astype(bool)
        return s
    try:
        return pd.Series(value, index=index, dtype=bool).fillna(False)
    except Exception:
        return pd.Series(False, index=index, dtype=bool)


def _finite_float(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or np.isinf(v):
        return None
    return v


class SignalDecisionEngine:
    """Per-candidate staging, eligibility and deterministic arbitration."""

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _symbol(config) -> str:
        return str(getattr(config, "symbol", "") or "")

    @staticmethod
    def _tf_name(ctx, config) -> str:
        tf = getattr(ctx, "tf_name", None)
        if tf and str(tf) != "?":
            return str(tf)
        cfg_tf = getattr(config, "timeframe", None)
        if hasattr(cfg_tf, "value"):
            return str(cfg_tf.value)
        return str(cfg_tf or "")

    @staticmethod
    def _cooldown_bars(config) -> int:
        cooldown_enabled = bool(getattr(config, "cooldown_enabled", False))
        cooldown_bars = int(getattr(config, "min_bars_between_trades", 0) or 0)
        if cooldown_enabled:
            cooldown_bars = int(getattr(config, "cooldown_bars", 2) or 2)
            by_tf = getattr(config, "cooldown_bars_by_tf", {}) or {}
            if by_tf:
                tf_val = getattr(config, "timeframe", None)
                if tf_val:
                    tf_str = tf_val.value if hasattr(tf_val, "value") else str(tf_val)
                    if tf_str in by_tf:
                        cooldown_bars = int(by_tf[tf_str])
        return max(0, cooldown_bars)

    @staticmethod
    def _hardt_veto_masks(ctx) -> Dict[str, pd.Series]:
        """Bar-level hard veto masks (chop/session/forming/risk/gates)."""
        df = ctx.df
        config = ctx.config
        index = df.index
        vetoes: Dict[str, pd.Series] = {}

        def _put(code: str, mask):
            m = _as_mask(mask, index)
            if m.any():
                vetoes[code] = m

        # OHLC validity / ATR validity.
        if "ohlc_valid" in df.columns:
            ohlc_valid = _series_bool(df, "ohlc_valid")
        else:
            o = _numeric(df, "open")
            h = _numeric(df, "high")
            l = _numeric(df, "low")
            c = _numeric(df, "close")
            if all(x is not None for x in (o, h, l, c)):
                finite = (
                    np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
                )
                ohlc_valid = (
                    finite
                    & (h >= pd.concat([o, c], axis=1).max(axis=1))
                    & (l <= pd.concat([o, c], axis=1).min(axis=1))
                    & (h >= l)
                ).fillna(False).astype(bool)
            else:
                ohlc_valid = pd.Series(True, index=index, dtype=bool)
        _put("INVALID_OHLC", ~ohlc_valid)

        atr = _numeric(df, "atr")
        if atr is not None:
            atr_ok = (np.isfinite(atr) & (atr > 0)).fillna(False).astype(bool)
            _put("ATR_INVALID", ~atr_ok)

        # Forming / partial / warmup bars.
        _put("FORMING_BAR", _series_bool(df, "is_forming"))
        _put("PARTIAL_SESSION", _series_bool(df, "is_partial_session"))
        _put("WARMUP", _series_bool(df, "is_warmup"))

        # Chop veto (EntryAssembler regime chop condition + EntryGates rolling
        # chop column, or recomputed if the caller supplied ctx.chop_max).
        chop_mask = pd.Series(False, index=index, dtype=bool)
        if isinstance(getattr(ctx, "veto_conditions", None), dict):
            if "CHOP_VETO" in ctx.veto_conditions:
                chop_mask = chop_mask | _as_mask(
                    ctx.veto_conditions.get("CHOP_VETO"), index
                )
        if "chop_veto" in df.columns:
            chop_mask = chop_mask | _series_bool(df, "chop_veto")
        if not chop_mask.any():
            chop_max = float(getattr(ctx, "chop_max", 0.0) or 0.0)
            if chop_max <= 0:
                try:
                    chop_max = get_nonnegative_float(
                        config, "live_chop_veto_max_chop", 0.0
                    )
                except ValueError:
                    chop_max = 0.0
            if chop_max > 0 and "close" in df.columns:
                win = max(2, int(getattr(config, "live_chop_veto_window", 60) or 60))
                roll_sum = df["close"].diff().abs().rolling(
                    win, min_periods=win
                ).sum()
                if "high" in df.columns and "low" in df.columns:
                    roll_rng = (
                        df["high"].rolling(win, min_periods=win).max()
                        - df["low"].rolling(win, min_periods=win).min()
                    )
                else:
                    roll_rng = (
                        df["close"].rolling(win, min_periods=win).max()
                        - df["close"].rolling(win, min_periods=win).min()
                    )
                roll_chop = roll_sum / roll_rng.replace(0, np.nan)
                chop_mask = (roll_chop > chop_max).fillna(False).astype(bool)
        _put("CHOP_VETO", chop_mask)

        # Regime / restriction conditions recorded by EntryAssembler.
        if isinstance(getattr(ctx, "veto_conditions", None), dict):
            cond = ctx.veto_conditions
            _put("REGIME_REQUIRE_VALID", cond.get("REGIME_REQUIRE_VALID"))
            _put("REGIME_ROUTER_LONG", cond.get("REGIME_ROUTER_LONG"))
            _put("REGIME_ROUTER_SHORT", cond.get("REGIME_ROUTER_SHORT"))
            _put("SCALP_ONLY_RANGE", cond.get("SCALP_ONLY_RANGE"))
            _put("LUNCH_BLOCK", cond.get("LUNCH_BLOCK"))

        # Session entry window + opening bell.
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
                gate = pd.Series(True, index=index, dtype=bool)
                if win_start:
                    gate &= pd.Series(
                        times >= pd.Timestamp(win_start).time(), index=index
                    )
                if win_end:
                    gate &= pd.Series(
                        times < pd.Timestamp(win_end).time(), index=index
                    )
                _put("SESSION_WINDOW", ~gate.fillna(False))
            except Exception:
                pass
        if "datetime" in df.columns and len(df):
            try:
                from trading_engine.strategies.trace_diagnostics import TraceDiagnostics
                ob_end = TraceDiagnostics.opening_bell_end()
                times = pd.to_datetime(df["datetime"]).dt.time
                _put("OPENING_BELL", pd.Series(
                    [t < ob_end for t in times], index=index, dtype=bool
                ))
            except Exception:
                pass

        # Generic risk veto columns if a caller provides them.
        for col in ("risk_blocked", "risk_veto", "risk_rejected"):
            if col in df.columns:
                _put("RISK_VETO", _series_bool(df, col))
        if "risk_ok" in df.columns:
            _put("RISK_VETO", ~_series_bool(df, "risk_ok"))

        return vetoes

    @staticmethod
    def _build_candidates(ctx, config) -> List[EntryCandidate]:
        df = ctx.df
        index = df.index
        symbol = SignalDecisionEngine._symbol(config)
        tf = SignalDecisionEngine._tf_name(ctx, config)

        ema_fast = _numeric(df, "ema_fast")
        ema_slow = _numeric(df, "ema_slow")
        bull_trend = (
            (ema_fast > ema_slow).fillna(False).astype(bool)
            if ema_fast is not None and ema_slow is not None
            else pd.Series(True, index=index, dtype=bool)
        )
        bear_trend = (
            (ema_fast < ema_slow).fillna(False).astype(bool)
            if ema_fast is not None and ema_slow is not None
            else pd.Series(True, index=index, dtype=bool)
        )

        if "bullish_pattern_raw" in df.columns:
            bull_label = df["bullish_pattern_raw"].fillna("").astype(str)
        elif "bullish_pattern" in df.columns:
            bull_label = df["bullish_pattern"].fillna("").astype(str)
        else:
            bull_label = pd.Series("", index=index)
        if "bearish_pattern_raw" in df.columns:
            bear_label = df["bearish_pattern_raw"].fillna("").astype(str)
        elif "bearish_pattern" in df.columns:
            bear_label = df["bearish_pattern"].fillna("").astype(str)
        else:
            bear_label = pd.Series("", index=index)

        pattern_long = getattr(ctx, "raw_pattern_long", None)
        pattern_short = getattr(ctx, "raw_pattern_short", None)
        if pattern_long is None or not isinstance(pattern_long, pd.Series):
            pattern_long = bull_trend & (bull_label != "")
        if pattern_short is None or not isinstance(pattern_short, pd.Series):
            pattern_short = bear_trend & (bear_label != "")
        pattern_long = _as_mask(pattern_long, index)
        pattern_short = _as_mask(pattern_short, index)

        method_masks: Dict[str, Tuple[pd.Series, pd.Series]] = {
            "CANDLE_PATTERN": (pattern_long, pattern_short),
        }
        raw_methods = getattr(ctx, "raw_methods", None) or {}
        for method, lkey, skey in _METHOD_MASK_KEYS:
            lmask = _as_mask(raw_methods.get(lkey), index)
            smask = _as_mask(raw_methods.get(skey), index)
            method_masks[method] = (lmask, smask)

        # Trend-engine candidates (available after the assembler computed the
        # regime engine; otherwise the raw extractor's NOT_EVALUATED status is
        # preserved).
        trend_long = getattr(ctx, "trend_long", None)
        trend_short = getattr(ctx, "trend_short", None)
        if isinstance(trend_long, pd.Series) or isinstance(trend_short, pd.Series):
            method_masks["TREND_ENGINE"] = (
                _as_mask(trend_long, index), _as_mask(trend_short, index)
            )
        elif raw_methods.get("tlong") is not None or raw_methods.get("tshort") is not None:
            method_masks["TREND_ENGINE"] = (
                _as_mask(raw_methods.get("tlong"), index),
                _as_mask(raw_methods.get("tshort"), index),
            )

        # Fallback for callers that bypassed the raw extractor: legacy entry
        # masks still produce observable CANDLE_PATTERN candidates.
        any_raw = any(
            bool(l.any() or s.any()) for l, s in method_masks.values()
        )
        if not any_raw:
            long_entry = getattr(ctx, "long_entry", None)
            short_entry = getattr(ctx, "short_entry", None)
            if isinstance(long_entry, pd.Series) or isinstance(short_entry, pd.Series):
                method_masks["CANDLE_PATTERN"] = (
                    _as_mask(long_entry, index), _as_mask(short_entry, index)
                )

        allow_long = bool(getattr(config, "allow_long", True))
        allow_short = bool(getattr(config, "allow_short", True))
        if not allow_long:
            method_masks = {
                m: (pd.Series(False, index=index, dtype=bool), s)
                for m, (l, s) in method_masks.items()
            }
        if not allow_short:
            method_masks = {
                m: (l, pd.Series(False, index=index, dtype=bool))
                for m, (l, s) in method_masks.items()
            }

        candidates: List[EntryCandidate] = []
        seen_ids: set = set()
        for method, (long_mask, short_mask) in method_masks.items():
            for direction, mask in ((1, long_mask), (-1, short_mask)):
                if mask is None or not bool(mask.any()):
                    continue
                for idx in index[mask]:
                    bar_end = None
                    if "datetime" in df.columns:
                        try:
                            bar_end = df.at[idx, "datetime"]
                        except Exception:
                            bar_end = None
                    if bar_end is None:
                        bar_end = idx
                    raw_pat = str(
                        bull_label.at[idx] if direction > 0 else bear_label.at[idx]
                    )
                    if raw_pat == "None":
                        raw_pat = ""
                    cid = make_candidate_id(symbol, tf, bar_end, direction, method)
                    if cid in seen_ids:
                        cid = make_candidate_id(
                            symbol, tf, bar_end, direction, method,
                            disambiguator=str(idx),
                        )
                    seen_ids.add(cid)
                    candidates.append(EntryCandidate(
                        candidate_id=cid,
                        direction=direction,
                        method=method,
                        bar_end=bar_end,
                        index=idx,
                        raw_pattern=raw_pat,
                        feature_available_at=bar_end,
                    ))
        return candidates

    @staticmethod
    def _context_values(ctx) -> Dict[str, Any]:
        df = ctx.df
        htf = _numeric(df, "htf_trend")
        htf2 = _numeric(df, "htf2_trend")
        regime_dir = _numeric(df, "regime_dir")
        regime_valid = _series_bool(df, "regime_valid")
        exec_adx = _numeric(df, "exec_adx")
        if exec_adx is None:
            exec_adx = _numeric(df, "regime_adx")
        market_state = (
            df["market_state"].fillna("").astype(str)
            if "market_state" in df.columns
            else pd.Series("", index=df.index, dtype=object)
        )
        ema_fast = _numeric(df, "ema_fast")
        ema_slow = _numeric(df, "ema_slow")
        return {
            "htf": htf,
            "htf2": htf2,
            "regime_dir": regime_dir,
            "regime_valid": regime_valid,
            "exec_adx": exec_adx,
            "market_state": market_state,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
        }

    @staticmethod
    def _alignment(value: Any, direction: int, valid: bool = True) -> str:
        if not valid:
            return "MISSING"
        v = _finite_float(value)
        if v is None:
            return "MISSING"
        if int(v) == int(direction):
            return "ALIGNED"
        if int(v) == -int(direction):
            return "OPPOSITE"
        return "NEUTRAL"

    @staticmethod
    def _evaluate_candidate(
        cand: EntryCandidate,
        ctx,
        context: Dict[str, Any],
        hard_vetoes: Dict[str, pd.Series],
        config,
    ) -> None:
        idx = cand.index
        direction = int(cand.direction)
        df = ctx.df
        reasons: List[str] = []
        hard_codes: List[str] = []
        for code, mask in hard_vetoes.items():
            if code == "REGIME_ROUTER_LONG" and direction <= 0:
                continue
            if code == "REGIME_ROUTER_SHORT" and direction >= 0:
                continue
            try:
                if idx in mask.index and bool(mask.loc[idx]):
                    hard_codes.append(code)
            except Exception:
                continue
        # Normalize directional regime-router codes to their shared reason.
        hard_codes = [
            "REGIME_ROUTER" if c in ("REGIME_ROUTER_LONG", "REGIME_ROUTER_SHORT")
            else c for c in hard_codes
        ]

        # Execution alignment (raw EMA direction).
        ema_fast = context["ema_fast"]
        ema_slow = context["ema_slow"]
        if ema_fast is not None and ema_slow is not None:
            ef = _finite_float(ema_fast.at[idx])
            es = _finite_float(ema_slow.at[idx])
            if ef is None or es is None:
                exec_align = "MISSING"
            elif (direction > 0 and ef > es) or (direction < 0 and ef < es):
                exec_align = "ALIGNED"
            else:
                exec_align = "MISALIGNED"
        else:
            exec_align = "MISSING"

        # HTF / regime alignment.
        htf = context["htf"]
        htf2 = context["htf2"]
        rd = context["regime_dir"]
        rv = context["regime_valid"]
        regime_ok = bool(rv.at[idx]) if idx in rv.index else False
        if idx in rv.index and regime_ok:
            htf_align = (
                SignalDecisionEngine._alignment(htf.at[idx], direction)
                if htf is not None else "MISSING"
            )
            htf2_align = (
                SignalDecisionEngine._alignment(htf2.at[idx], direction)
                if htf2 is not None else "MISSING"
            )
            regime_align = (
                SignalDecisionEngine._alignment(rd.at[idx], direction, True)
                if rd is not None else "MISSING"
            )
        else:
            htf_align = (
                SignalDecisionEngine._alignment(htf.at[idx], direction)
                if htf is not None else "MISSING"
            )
            htf2_align = (
                SignalDecisionEngine._alignment(htf2.at[idx], direction)
                if htf2 is not None else "MISSING"
            )
            regime_align = "MISSING"

        market_state = str(context["market_state"].at[idx]) if idx in context["market_state"].index else ""
        adx = (
            _finite_float(context["exec_adx"].at[idx])
            if context["exec_adx"] is not None and idx in context["exec_adx"].index
            else None
        )
        chop_veto = bool(
            hard_vetoes.get("CHOP_VETO") is not None
            and idx in hard_vetoes["CHOP_VETO"].index
            and bool(hard_vetoes["CHOP_VETO"].loc[idx])
        )

        cand.execution_alignment = exec_align
        cand.htf_alignment = htf_align
        cand.regime_alignment = regime_align
        cand.chop_veto = chop_veto
        cand.market_state = market_state
        cand.hard_gate_passed = not hard_codes

        # Direction enablement / blocklist are candidate-specific hard gates.
        if direction > 0 and not bool(getattr(config, "allow_long", True)):
            hard_codes.append("DIRECTION_DISABLED")
        if direction < 0 and not bool(getattr(config, "allow_short", True)):
            hard_codes.append("DIRECTION_DISABLED")
        blocked = [
            str(p).strip().lower()
            for p in (getattr(config, "blocked_patterns", None) or [])
            if str(p).strip()
        ]
        if blocked and str(cand.raw_pattern).strip().lower() in blocked:
            hard_codes.append("BLOCKED_PATTERN")
        # Five-state market-state gate (mirrors EntryGates).
        state_gate = getattr(config, "market_state_gate", None) or {}
        if state_gate.get("enabled", False):
            if market_state == "TRANSITION":
                hard_codes.append("MARKET_STATE_TRANSITION")
            elif market_state == "SIDEWAYS" and str(cand.method).upper() in (
                "PATTERN_FREE", "TREND_ENGINE"
            ):
                hard_codes.append("MARKET_STATE_SIDEWAYS")
        hard_reasons = list(dict.fromkeys(hard_codes))
        cand.hard_gate_passed = not hard_reasons

        strict_htf = get_boolean(config, "strict_htf_conflict_veto", True)
        early_min = get_nonnegative_float(config, "stage_early_adx_min", 15.0)
        confirmed_min = get_nonnegative_float(
            config, "stage_confirmed_adx_min", 22.0
        )
        strong_min = get_nonnegative_float(config, "stage_strong_adx_min", 25.0)
        early_policy = (
            get_boolean(config, "early_entries_enabled", False)
            and get_boolean(config, "section18_early_entry", True)
        )

        # Quality/pattern eligibility reasons from the evaluator.
        quality_reasons = [
            r for r in (cand.rejection_reasons or []) if r not in hard_reasons
        ]
        context_reasons: List[str] = []
        if exec_align == "MISALIGNED":
            context_reasons.append("EXECUTION_MISALIGNMENT")
        if strict_htf and htf_align == "OPPOSITE":
            context_reasons.append("HTF_CONFLICT")
        if strict_htf and regime_align == "OPPOSITE":
            context_reasons.append("REGIME_CONFLICT")
        if adx is None:
            context_reasons.append("ADX_MISSING")
        elif adx < early_min:
            context_reasons.append("ADX_BELOW_MIN")

        rejected_reasons = list(dict.fromkeys(
            quality_reasons + context_reasons + hard_reasons
        ))
        if quality_reasons or context_reasons:
            stage = STAGE_REJECTED
        else:
            # Evidence-based stage classification.  Hard vetoes do NOT hide
            # the quality stage (e.g. ADX-17 chop-vetoed bar is EARLY but not
            # executable); they only force executable=False below.
            regime_confirm = regime_align == "ALIGNED" and regime_ok and (
                market_state not in ("TRANSITION", "SIDEWAYS")
            )
            htf_confirm = htf_align == "ALIGNED"
            htf2_confirm = htf2_align == "ALIGNED"
            if (
                adx is not None
                and adx >= confirmed_min
                and htf_confirm
                and regime_confirm
            ):
                if adx >= strong_min and htf2_confirm:
                    stage = STAGE_STRONG
                else:
                    stage = STAGE_CONFIRMED
            elif adx is not None and adx >= early_min:
                stage = STAGE_EARLY
            else:
                stage = STAGE_REJECTED
                rejected_reasons.append(
                    "ADX_MISSING" if adx is None else "ADX_BELOW_MIN"
                )
            # CONFIRMED requires the chop veto to be satisfied (§3.1); an
            # active chop veto caps the quality stage at EARLY while the hard
            # veto below still forces signal_executable=False.
            if chop_veto and stage in (STAGE_CONFIRMED, STAGE_STRONG):
                stage = STAGE_EARLY

        cand.stage = stage
        cand.evaluated_stage = stage
        cand.rejection_reasons = list(dict.fromkeys(
            list(cand.rejection_reasons or []) + rejected_reasons
        ))

        executable = False
        block_reason = ""
        if hard_reasons:
            block_reason = "|".join(hard_reasons)
            executable = False
        elif stage == STAGE_REJECTED:
            block_reason = "|".join(
                dict.fromkeys(quality_reasons + context_reasons)
            ) or "REJECTED"
            executable = False
        elif stage in (STAGE_CONFIRMED, STAGE_STRONG):
            executable = True
        elif stage == STAGE_EARLY:
            if early_policy:
                executable = True
            else:
                block_reason = "EARLY_ENTRY_DISABLED"
                executable = False
        else:
            executable = False

        if block_reason:
            codes = [c for c in block_reason.split("|") if c]
            cand.rejection_reasons = list(dict.fromkeys(
                list(cand.rejection_reasons) + codes
            ))
        cand.signal_executable = bool(executable)
        cand.eligible = bool(
            stage in (STAGE_EARLY, STAGE_CONFIRMED, STAGE_STRONG)
            and cand.hard_gate_passed
            and not quality_reasons
        )
        cand.signal_block_reason = block_reason
        cand.proposed_signal = (
            int(direction) if (executable and stage != STAGE_REJECTED) else 0
        )

    # ------------------------------------------------------------------
    # arbitration
    # ------------------------------------------------------------------
    @staticmethod
    def arbitrate(
        candidates: Sequence[EntryCandidate],
        priority: Optional[Sequence[str]] = None,
    ) -> List[EntryCandidate]:
        """Select at most one candidate per bar; mark losers NOT_SELECTED."""
        priority_list = [str(p).upper() for p in (priority or [])]
        rank = {m: i for i, m in enumerate(priority_list)}

        def _priority(c: EntryCandidate) -> int:
            return rank.get(str(c.method).upper(), len(rank) + 1)

        by_bar: Dict[Any, List[EntryCandidate]] = {}
        for cand in candidates or []:
            key = cand.index if cand.index is not None else cand.bar_end
            by_bar.setdefault(key, []).append(cand)

        selected: List[EntryCandidate] = []
        for key, group in by_bar.items():
            eligible = [
                c for c in group
                if c.eligible and c.stage in (
                    STAGE_EARLY, STAGE_CONFIRMED, STAGE_STRONG
                )
            ]
            # Prefer executable candidates when at least one exists; a
            # non-executable EARLY observation (early policy disabled) must
            # not shadow an executable CONFIRMED/STRONG candidate on the same
            # bar.  When none is executable, the deterministic priority pick
            # is still preserved for observability.
            if eligible:
                executable = [c for c in eligible if c.signal_executable]
                pool = executable if executable else eligible
            else:
                pool = []
            pool = sorted(
                pool, key=lambda c: (_priority(c), str(c.candidate_id))
            )
            if not pool:
                for c in group:
                    c.selected = False
                continue
            winner = pool[0]
            winner.selected = True
            selected.append(winner)
            for c in group:
                if c is winner:
                    continue
                c.selected = False
                if c.eligible and c.stage in (
                    STAGE_EARLY, STAGE_CONFIRMED, STAGE_STRONG
                ):
                    c.evaluated_stage = c.stage
                    c.stage = STAGE_NOT_SELECTED
                    if "NOT_SELECTED" not in c.rejection_reasons:
                        c.rejection_reasons.append("NOT_SELECTED")
                    c.signal_executable = False
                    c.proposed_signal = 0
                    c.signal_block_reason = "NOT_SELECTED"
        return selected

    # ------------------------------------------------------------------
    # main evaluate
    # ------------------------------------------------------------------
    @staticmethod
    def evaluate(ctx):
        """Evaluate all raw candidates, classify stages, arbitrate, write
        diagnostic columns (when the flag is enabled) and snap the funnel."""
        df = ctx.df
        config = ctx.config
        index = df.index
        enabled = get_boolean(config, "signal_decision_engine_enabled", False)

        # Clear stale decision state on ctx.
        ctx.decision_candidates = []
        ctx.decision_summary = {}

        candidates = SignalDecisionEngine._build_candidates(ctx, config)
        if not candidates:
            if enabled:
                SignalDecisionEngine._write_diagnostics(
                    ctx, [],
                    pd.Series(0, index=index, dtype=int),
                    pd.Series(STAGE_NO_SIGNAL, index=index, dtype=object),
                    exec_col=pd.Series(False, index=index, dtype=bool),
                    block_col=pd.Series("", index=index, dtype=object),
                    method_col=pd.Series("", index=index, dtype=object),
                    feature_col=(
                        df["datetime"].copy() if "datetime" in df.columns
                        else pd.Series(None, index=index, dtype=object)
                    ),
                    legacy_col=pd.Series(0, index=index, dtype=int),
                    proposed_col=pd.Series(0, index=index, dtype=int),
                )
            ctx.decision_summary = {
                "candidate_count": 0, "selected": 0, "executable": 0,
                "proposed_signals": 0, "stage_counts": {},
            }
            return ctx

        # Pattern-quality eligibility (master flag; default off -> no-op).
        candidates = PatternEligibilityEvaluator.evaluate(ctx, candidates)

        context = SignalDecisionEngine._context_values(ctx)
        hard_vetoes = SignalDecisionEngine._hardt_veto_masks(ctx)
        for cand in candidates:
            SignalDecisionEngine._evaluate_candidate(
                cand, ctx, context, hard_vetoes, config
            )

        priority = getattr(config, "candidate_method_priority", None) or [
            "CANDLE_PATTERN", "TREND_ENGINE", "BREAKOUT",
            "PULLBACK", "EMA_CROSSOVER", "PATTERN_FREE",
        ]
        selected = SignalDecisionEngine.arbitrate(candidates, priority)

        # Cooldown hard veto across selected executable candidates.
        cooldown_bars = SignalDecisionEngine._cooldown_bars(config)
        if cooldown_bars > 0 and selected:
            positions: Dict[Any, int] = {}
            for pos, idx_val in enumerate(index):
                positions[idx_val] = pos
            last_by_dir: Dict[int, int] = {}
            for cand in sorted(
                selected,
                key=lambda c: positions.get(c.index, 0),
            ):
                if not cand.signal_executable or cand.proposed_signal == 0:
                    continue
                pos = positions.get(cand.index)
                if pos is None:
                    continue
                last = last_by_dir.get(cand.direction)
                if last is not None and (pos - last) <= cooldown_bars:
                    cand.stage = STAGE_REJECTED
                    cand.evaluated_stage = STAGE_REJECTED
                    cand.eligible = False
                    cand.hard_gate_passed = False
                    cand.selected = False
                    cand.signal_executable = False
                    cand.proposed_signal = 0
                    cand.signal_block_reason = "COOLDOWN"
                    if "COOLDOWN" not in cand.rejection_reasons:
                        cand.rejection_reasons.append("COOLDOWN")
                else:
                    last_by_dir[cand.direction] = pos
            selected = [c for c in selected if c.selected]

        # Per-bar representative (selected if any, else best classified).
        priority_list = [str(p).upper() for p in priority]
        rank = {m: i for i, m in enumerate(priority_list)}

        def _method_rank(c: EntryCandidate) -> int:
            return rank.get(str(c.method).upper(), len(rank) + 1)

        by_bar: Dict[Any, List[EntryCandidate]] = {}
        for cand in candidates:
            by_bar.setdefault(cand.index, []).append(cand)

        cand_dir = pd.Series(0, index=index, dtype=int)
        stage_col = pd.Series(STAGE_NO_SIGNAL, index=index, dtype=object)
        exec_col = pd.Series(False, index=index, dtype=bool)
        block_col = pd.Series("", index=index, dtype=object)
        method_col = pd.Series("", index=index, dtype=object)
        feature_col = pd.Series(None, index=index, dtype=object)
        proposed_col = pd.Series(0, index=index, dtype=int)
        legacy_col = pd.Series(0, index=index, dtype=int)

        for idx, group in by_bar.items():
            if idx not in index:
                continue
            chosen = None
            winners = [c for c in group if c.selected]
            if winners:
                chosen = sorted(
                    winners, key=lambda c: (_method_rank(c), c.candidate_id)
                )[0]
            else:
                chosen = sorted(
                    group,
                    key=lambda c: (
                        -_STAGE_RANK.get(c.evaluated_stage or c.stage, 0),
                        _method_rank(c), c.candidate_id,
                    ),
                )[0]
            cand_dir.at[idx] = int(chosen.direction)
            stage_col.at[idx] = (
                chosen.evaluated_stage if chosen.stage == STAGE_NOT_SELECTED
                else chosen.stage
            )
            exec_col.at[idx] = bool(chosen.signal_executable)
            block_col.at[idx] = str(chosen.signal_block_reason or "")
            method_col.at[idx] = str(chosen.method or "")
            feature_col.at[idx] = (
                chosen.feature_available_at
                if chosen.feature_available_at is not None else chosen.bar_end
            )
            proposed_col.at[idx] = int(chosen.proposed_signal or 0)

        if enabled:
            SignalDecisionEngine._write_diagnostics(
                ctx, candidates, cand_dir, stage_col,
                exec_col=exec_col, block_col=block_col, method_col=method_col,
                feature_col=feature_col, legacy_col=legacy_col,
                proposed_col=proposed_col,
            )

        # Funnel snaps for stage transitions.
        funnel = getattr(ctx, "funnel", None)
        if funnel is not None:
            for stage_name, code in (
                ("stage_early", STAGE_EARLY),
                ("stage_confirmed", STAGE_CONFIRMED),
                ("stage_strong", STAGE_STRONG),
                ("stage_rejected", STAGE_REJECTED),
            ):
                long_mask = (
                    (cand_dir == 1) & (stage_col == code)
                ).reindex(index).fillna(False).astype(bool)
                short_mask = (
                    (cand_dir == -1) & (stage_col == code)
                ).reindex(index).fillna(False).astype(bool)
                try:
                    funnel.snap(stage_name, long_mask, short_mask)
                except Exception:
                    pass

        stage_counts = {
            str(k): int(v) for k, v in stage_col.value_counts().items()
        }
        ctx.decision_candidates = candidates
        ctx.decision_summary = {
            "candidate_count": len(candidates),
            "selected": len(selected),
            "executable": int(exec_col.sum()),
            "proposed_signals": int((proposed_col != 0).sum()),
            "stage_counts": stage_counts,
            "status": dict(getattr(ctx, "raw_status", {}) or {}),
        }
        _log.debug(
            "[decisionengine] tf=%s candidates=%d selected=%d executable=%d "
            "stages=%s",
            ctx.tf_name, len(candidates), len(selected),
            int(exec_col.sum()), stage_counts,
        )
        return ctx

    @staticmethod
    def _write_diagnostics(
        ctx,
        candidates: Iterable[EntryCandidate],
        cand_dir: pd.Series,
        stage_col: pd.Series,
        exec_col: Optional[pd.Series] = None,
        block_col: Optional[pd.Series] = None,
        method_col: Optional[pd.Series] = None,
        feature_col: Optional[pd.Series] = None,
        legacy_col: Optional[pd.Series] = None,
        proposed_col: Optional[pd.Series] = None,
    ) -> None:
        df = ctx.df
        index = df.index
        cand_list = list(candidates or [])
        if exec_col is None:
            exec_col = pd.Series(False, index=index, dtype=bool)
        if block_col is None:
            block_col = pd.Series("", index=index, dtype=object)
        if method_col is None:
            method_col = pd.Series("", index=index, dtype=object)
        if feature_col is None:
            if "datetime" in df.columns:
                feature_col = df["datetime"].copy()
            else:
                feature_col = pd.Series(None, index=index, dtype=object)
        if legacy_col is None:
            legacy_col = pd.Series(0, index=index, dtype=int)
        if proposed_col is None:
            proposed_col = pd.Series(0, index=index, dtype=int)

        df["candidate_direction"] = cand_dir.reindex(index).fillna(0).astype(int).to_numpy()
        df["signal_stage"] = stage_col.reindex(index).fillna(STAGE_NO_SIGNAL).astype(str).to_numpy()
        df["signal_executable"] = exec_col.reindex(index).fillna(False).astype(bool).to_numpy()
        df["signal_block_reason"] = block_col.reindex(index).fillna("").astype(str).to_numpy()
        df["entry_method"] = method_col.reindex(index).fillna("").astype(str).to_numpy()
        df["feature_available_at"] = feature_col.reindex(index).to_numpy()
        df["legacy_signal"] = legacy_col.reindex(index).fillna(0).astype(int).to_numpy()
        df["proposed_signal"] = proposed_col.reindex(index).fillna(0).astype(int).to_numpy()
        ctx._decision_diag = {
            "candidate_direction": df["candidate_direction"],
            "signal_stage": df["signal_stage"],
            "signal_executable": df["signal_executable"],
            "signal_block_reason": df["signal_block_reason"],
            "entry_method": df["entry_method"],
            "feature_available_at": df["feature_available_at"],
            "legacy_signal": df["legacy_signal"],
            "proposed_signal": df["proposed_signal"],
        }

    # ------------------------------------------------------------------
    # finalize / audit / shadow
    # ------------------------------------------------------------------
    @staticmethod
    def _output_dir(config) -> str:
        for attr in ("shadow_output_dir", "candidate_audit_output_dir", "shadow_dir"):
            val = getattr(config, attr, None)
            if val:
                return str(val)
        return str(os.getenv("TRADING_ENGINE_SHADOW_OUTPUT_DIR", "") or "").strip()

    @staticmethod
    def write_candidate_audit(ctx, output_dir: str) -> List[Dict[str, Any]]:
        df = ctx.df
        config = ctx.config
        symbol = SignalDecisionEngine._symbol(config)
        tf = SignalDecisionEngine._tf_name(ctx, config)
        records: List[Dict[str, Any]] = []
        for cand in getattr(ctx, "decision_candidates", []) or []:
            try:
                if "signal" in df.columns and cand.index in df.index:
                    cand.legacy_signal = int(df.at[cand.index, "signal"] or 0)
            except Exception:
                pass
            records.append(cand.to_audit_record(instrument=symbol, timeframe=tf))
        writer = CandidateAuditWriter(output_dir)
        writer.write_many(records)
        return records

    @staticmethod
    def finalize(ctx):
        """Attach final legacy_signal + write audit/shadow when configured."""
        df = ctx.df
        enabled = get_boolean(ctx.config, "signal_decision_engine_enabled", False)
        if not enabled:
            return ctx
        legacy = (
            df["signal"].fillna(0).astype(int)
            if "signal" in df.columns
            else pd.Series(0, index=df.index, dtype=int)
        )
        if "legacy_signal" in df.columns:
            df["legacy_signal"] = legacy.to_numpy()
        else:
            df["legacy_signal"] = legacy.to_numpy()
        for cand in getattr(ctx, "decision_candidates", []) or []:
            try:
                if cand.index in legacy.index:
                    cand.legacy_signal = int(legacy.at[cand.index])
            except Exception:
                pass

        out_dir = SignalDecisionEngine._output_dir(ctx.config)
        if out_dir:
            records = SignalDecisionEngine.write_candidate_audit(ctx, out_dir)
            # Candidate signals: selected executable candidates only.
            proposed: List[Dict[str, Any]] = []
            for cand in getattr(ctx, "decision_candidates", []) or []:
                if not (cand.selected and cand.signal_executable
                        and int(cand.proposed_signal or 0) != 0):
                    continue
                price = None
                ts = cand.bar_end
                try:
                    if cand.index in df.index:
                        if "close" in df.columns:
                            price = float(df.at[cand.index, "close"])
                        if "datetime" in df.columns:
                            ts = df.at[cand.index, "datetime"]
                except Exception:
                    pass
                proposed.append({
                    "signal_id": cand.candidate_id,
                    "direction": "LONG" if cand.direction > 0 else "SHORT",
                    "timeframe": SignalDecisionEngine._tf_name(ctx, ctx.config),
                    "timestamp": ts,
                    "price": price,
                    "state": cand.stage,
                })
            legacy_rows: List[Dict[str, Any]] = []
            if "signal" in df.columns:
                sig_idx = df.index[df["signal"].fillna(0) != 0]
                for idx in sig_idx:
                    sig_val = int(df.at[idx, "signal"])
                    ts = df.at[idx, "datetime"] if "datetime" in df.columns else idx
                    price = None
                    if "entry_price" in df.columns:
                        try:
                            price = float(df.at[idx, "entry_price"])
                        except Exception:
                            price = None
                    legacy_rows.append({
                        "signal_id": "LEGACY-" + str(idx),
                        "direction": "LONG" if sig_val > 0 else "SHORT",
                        "timeframe": SignalDecisionEngine._tf_name(ctx, ctx.config),
                        "timestamp": ts,
                        "price": price,
                        "state": "LEGACY",
                    })
            try:
                comparator = ShadowModeComparator(out_dir)
                summary = comparator.compare(
                    legacy_rows, proposed, window=str(ctx.tf_name),
                )
                ctx.decision_summary = dict(getattr(ctx, "decision_summary", {}) or {})
                ctx.decision_summary["shadow_summary"] = summary.to_dict()
            except Exception as exc:
                _log.debug("[decisionengine] shadow compare failed (%s)", exc)
        return ctx


__all__ = [
    "DIAGNOSTIC_COLUMNS",
    "EntryCandidate",
    "STAGE_CONFIRMED",
    "STAGE_EARLY",
    "STAGE_NO_SIGNAL",
    "STAGE_NOT_SELECTED",
    "STAGE_REJECTED",
    "STAGE_STRONG",
    "SignalDecisionEngine",
]
