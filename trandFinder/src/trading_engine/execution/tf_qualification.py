"""Qualified-timeframe separation (change plan §5, flag ``qualified_tf_v2``).

``TimeframeOptimizer.best`` may pick a timeframe with ZERO closed trades
(the legacy ``best_available_tf`` research answer).  Execution must instead
use a *qualified* timeframe: one whose evidence window meets the minimum
closed-trade floor and whose risk-adjusted metrics pass independent checks.
When no timeframe qualifies, ``qualified_tf`` is ``None`` and the gate
returns ``WAIT`` - a zero-trade or negative-only sample can never
auto-authorize an entry.

Walk-forward rule: qualification only ever reads trades whose exit time is
at or before the evaluation cutoff (never future candles relative to the
replay timestamp).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from trading_engine.models.task_status import is_rankable_status

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TfQualification:
    """Research ``best_available_tf`` kept alongside the execution answer.

    ``qualified_tf`` is None when no timeframe has enough evidence (plan §5:
    rank only eligible timeframes for execution; if none qualify, WAIT).
    ``reasons`` maps every evaluated timeframe to (eligibility, reason) for
    observability.
    """

    best_available_tf: Optional[str]
    qualified_tf: Optional[str]
    reasons: Tuple[Tuple[str, str, str], ...] = ()  # (tf, eligibility, reason)

    @property
    def blocked(self) -> bool:
        return self.qualified_tf is None


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _closed_trades_for(trades_by_tf: Optional[Dict[str, pd.DataFrame]],
                       tf: str) -> int:
    if not trades_by_tf:
        return -1
    frame = trades_by_tf.get(tf)
    if frame is None or frame.empty or "exit_time" not in frame.columns:
        return -1
    exit_str = frame["exit_time"].astype(str).fillna("")
    closed = frame["exit_time"].notna() & (exit_str != "") & (
        exit_str.str.lower() != "nan"
    )
    return int(closed.sum())


def qualify_timeframes(
    summary_df: pd.DataFrame,
    *,
    trades_by_tf: Optional[Dict[str, pd.DataFrame]] = None,
    min_closed_trades: int = 20,
    min_profit_factor: float = 1.0,
    min_expectancy: float = 0.0,
    max_loss_streak: int = 5,
    cutoff: Optional[str] = None,
) -> TfQualification:
    """Independent per-timeframe qualification over the research summary.

    Evidence order (plan §5): closed count -> PF -> expectancy -> drawdown;
    zero closed trades are UNDEFINED metrics, not proof of inferiority.
    Deterministic tie-break, documented here and logged:

      1. closed trades (desc)
      2. net expectancy (desc)
      3. profit factor (desc)
      4. max drawdown (asc)
      5. timeframe name (asc, deterministic)
    """
    if summary_df is None or summary_df.empty:
        return TfQualification(best_available_tf=None, qualified_tf=None)

    df = summary_df.copy()
    if "timeframe" not in df.columns:
        return TfQualification(best_available_tf=None, qualified_tf=None)

    reasons: List[Tuple[str, str, str]] = []
    eligible: List[Dict[str, Any]] = []

    # Failed/insufficient timeframes are not eligible for research ranking
    # or execution. Record them explicitly instead of treating their
    # zero-filled metrics as performance.
    df_ok = df
    if "status" in df.columns:
        ok_mask = df["status"].map(
            lambda v: pd.notna(v) and is_rankable_status(v)
        ).astype(bool)
        for _, row in df[~ok_mask].iterrows():
            tf = str(row.get("timeframe", "") or "")
            if tf:
                reasons.append((tf, "TASK_FAILED",
                                str(row.get("error_code", "") or row.get("status", ""))))
        df_ok = df[ok_mask]
    if df_ok.empty:
        return TfQualification(
            best_available_tf=None,
            qualified_tf=None,
            reasons=tuple(reasons),
        )

    # Research answer: the legacy best pick (first row of the caller's
    # pre-sorted summary) survives as best_available_tf even when it fails
    # qualification - it is a REPORTING result only.
    best_available = str(df_ok.iloc[0].get("timeframe", "") or "") or None

    for _, row in df_ok.iterrows():
        tf = str(row.get("timeframe", "") or "")
        if not tf:
            continue
        closed = row.get("closed_trades")
        if closed is None or (isinstance(closed, float) and math.isnan(closed)):
            closed = _closed_trades_for(trades_by_tf, tf)
        closed_n = int(_num(closed)) if closed is not None and closed != -1 else None

        if cutoff and trades_by_tf:
            closed_n = _closed_trades_until(trades_by_tf, tf, cutoff, closed_n)

        if closed_n is None:
            reasons.append((tf, "UNKNOWN", "NO_CLOSED_COUNT_AVAILABLE"))
            continue
        if closed_n <= 0:
            reasons.append((tf, "INSUFFICIENT", "ZERO_CLOSED_TRADES"))
            continue
        if closed_n < int(min_closed_trades):
            reasons.append((
                tf, "INSUFFICIENT",
                f"CLOSED_{closed_n}_LT_{int(min_closed_trades)}",
            ))
            continue

        pf = _num(row.get("pf_20", row.get("profit_factor")))
        expectancy = _num(row.get("expectancy_20", row.get("expectancy")))
        loss_streak = int(_num(row.get("loss_streak")))
        max_dd = _num(row.get("max_dd", row.get("max_drawdown")))

        bad: List[str] = []
        if pf < float(min_profit_factor):
            bad.append("PF_BELOW_MINIMUM")
        if expectancy <= float(min_expectancy):
            bad.append("EXPECTANCY_NOT_POSITIVE")
        if loss_streak >= int(max_loss_streak):
            bad.append("LOSS_STREAK_HIGH")
        if bad:
            reasons.append((tf, "OBSERVE", "|".join(bad)))
            continue

        eligible.append({
            "timeframe": tf,
            "closed": closed_n,
            "expectancy": expectancy,
            "pf": pf,
            "max_dd": max_dd,
        })
        reasons.append((tf, "ELIGIBLE", f"CLOSED_{closed_n}"))

    if not eligible:
        _log.debug(
            "[tf-qualify] no eligible timeframe | best_available=%s reasons=%s",
            best_available, reasons,
        )
        return TfQualification(
            best_available_tf=best_available,
            qualified_tf=None,
            reasons=tuple(reasons),
        )

    def _rank(item: Dict[str, Any]):
        return (
            -int(item["closed"]),
            -float(item["expectancy"]),
            -float(item["pf"]),
            float(item["max_dd"]),
            str(item["timeframe"]),
        )

    winner = sorted(eligible, key=_rank)[0]
    qualified_tf = str(winner["timeframe"])
    _log.debug(
        "[tf-qualify] qualified=%s closed=%d expectancy=%.4f pf=%.4f dd=%.4f",
        qualified_tf, winner["closed"], winner["expectancy"],
        winner["pf"], winner["max_dd"],
    )
    return TfQualification(
        best_available_tf=best_available,
        qualified_tf=qualified_tf,
        reasons=tuple(reasons),
    )


def _closed_trades_until(
    trades_by_tf: Optional[Dict[str, pd.DataFrame]],
    tf: str,
    cutoff: str,
    fallback: Optional[int],
) -> Optional[int]:
    """Closed trades with exit_time <= cutoff (walk-forward, no look-ahead).

    Falls back to the caller's count when the frames are unavailable or the
    cutoff is unparseable (the caller remains responsible for the cutoff's
    correctness on that path).
    """
    if not trades_by_tf or cutoff is None:
        return fallback
    try:
        cutoff_ts = pd.Timestamp(cutoff)
    except (TypeError, ValueError):
        return fallback
    frame = trades_by_tf.get(tf)
    if frame is None or frame.empty or "exit_time" not in frame.columns:
        return fallback
    exit_ts = pd.to_datetime(frame["exit_time"], errors="coerce")
    exit_str = frame["exit_time"].astype(str).fillna("")
    closed = (
        frame["exit_time"].notna()
        & (exit_str != "")
        & (exit_str.str.lower() != "nan")
        & (exit_ts <= cutoff_ts)
    )
    return int(closed.sum())


__all__ = ["TfQualification", "qualify_timeframes"]
