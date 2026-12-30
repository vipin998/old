"""
stability_engine.py

Drop-in stability engine for your live preset scanner.
Educational tool only. Test in paper/small size before live use.

Main features:
- closed-trade-only evaluation
- rolling PF / expectancy / win-rate
- drawdown and loss-streak tracking
- confidence penalty for low sample size
- profit concentration penalty
- ACTIVE / WARNING / OBSERVE / OFF status
- smoothed score saved across scans
"""

import logging
import math
import os
import pandas as pd
from dataclasses import dataclass, asdict
from datetime import datetime

from trading_engine.storage.session import (
    write_csv_with_metadata, read_csv_with_metadata, get_session_id,
)

_stability_log = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """Env-overridable stability constant (integer, >= 0).

    Read once at module import; changing the variable requires a process
    restart. Invalid values fall back to the default with a warning.
    """
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return int(default)
    try:
        return max(0, int(float(raw)))
    except ValueError:
        _stability_log.warning(
            "[stability] invalid env %s=%r - using default %d",
            name, raw, int(default),
        )
        return int(default)

# =========================
# LIVE STABILITY ENGINE CONFIG
# =========================

# Previous / archived values (superseded by live config below):
# STABILITY_MIN_TRADES_OBSERVE = 5    -> now 8
# STABILITY_MIN_TRADES_ACTIVATE = 10  -> now 15
# STABILITY_IDEAL_TRADES = 50         -> now 40
# ROLLING_SHORT = 20                  -> now 10
# ROLLING_MEDIUM = 50                 -> now 30
# ROLLING_LONG = 100                  -> now 60
# PF_ACTIVATE = 1.00                  -> now 1.10
# PF_STRONG = 1.50                    -> now 1.40
# PF_WARNING_LOW = 0.80               -> now 0.85
# PF_CAP = 5.0                        -> now 4.0
# MAX_ALLOWED_LOSS_STREAK = 10        -> now 6
# MAX_PROFIT_CONCENTRATION = 0.70     -> now 0.60
# MAX_DD_MULTIPLIER = 3.0             -> now 2.0
# SCORE_SWITCH_GAP = 1.15             -> now 1.12
# SCORE_SMOOTH_ALPHA = 0.30           -> now 0.45
# DAILY_MAX_LOSS_LIMIT = -20000       -> now -10000

# -------------------------
# 📊 TRADE COUNT THRESHOLDS (env-overridable; relaxGate.md §4)
# -------------------------
# e.g. STABILITY_MIN_TRADES_FOR_METRICS=1 / STABILITY_MIN_TRADES_ACTIVATE=1
# activates presets after a single closed trade; STABILITY_ROLLING_SHORT=3
# lowers the window-minimum wait. Read once at import - restart to apply.
STABILITY_MIN_TRADES_OBSERVE = _env_int("STABILITY_MIN_TRADES_OBSERVE", 1)   # intraday: observe after 1 closed trade
STABILITY_MIN_TRADES_ACTIVATE = _env_int("STABILITY_MIN_TRADES_ACTIVATE", 1) # intraday: activate after 3 closed trades.
                                      # NOTE: coupled to STABILITY_MIN_TRADES_FOR_METRICS -
                                      # both are 3 today. Raising this above
                                      # STABILITY_MIN_TRADES_FOR_METRICS re-arms the
                                      # 'sample_under_activation_minimum' branch below.
STABILITY_IDEAL_TRADES = _env_int("STABILITY_IDEAL_TRADES", 15)              # intraday: 15 trades is a solid sample

# -------------------------
# 🔄 ROLLING WINDOWS (SCALED FOR INTRADAY; env-overridable)
# -------------------------
ROLLING_SHORT = _env_int("STABILITY_ROLLING_SHORT", 3)     # ~2/3 of short-term trades
ROLLING_MEDIUM = _env_int("STABILITY_ROLLING_MEDIUM", 10)  # medium-term view
ROLLING_LONG = _env_int("STABILITY_ROLLING_LONG", 15)      # same-session structure

# -------------------------
# 💰 PROFIT FACTOR THRESHOLDS (MORE STRICT)
# -------------------------
PF_ACTIVATE = 1.10     # restored production value (was 0.5 for testing)
PF_STRONG = 1.40        # slightly relaxed for intraday
PF_WARNING_LOW = 0.85  # restored production value (was 0.4 for testing)
PF_CAP = 4.0            # cap extreme PF (avoid overfit distortion)
EXPECTANCY_ACTIVATE = 0.0  # require non-negative expectancy (was -1e6 for testing)

# -------------------------
# ⚠️ RISK LIMITS (TIGHTER)
# -------------------------
MAX_ALLOWED_LOSS_STREAK = _env_int("STABILITY_MAX_ALLOWED_LOSS_STREAK", 5)        # intraday must stop early
MAX_PROFIT_CONCENTRATION = 0.60    # avoid 1-2 big trades dominating
MAX_DD_MULTIPLIER = 2.0            # lower risk tolerance

# -------------------------
# 🎯 SCORING (LESS FLIP-FLOP, BUT RESPONSIVE)
# -------------------------
SCORE_SWITCH_GAP = 1.12    # smaller gap → faster switching
SCORE_SMOOTH_ALPHA = 0.50  # equal weight to current scan & history (faster activation)

# -------------------------
# 🛑 DAILY RISK CONTROL
# -------------------------
DAILY_MAX_LOSS_LIMIT = -20000   # intraday discipline (halve your current)

# -------------------------
# 🛡️ INSUFFICIENT DATA & WINDOW ADAPTABILITY
# -------------------------
STABILITY_MIN_TRADES_FOR_METRICS = _env_int("STABILITY_MIN_TRADES_FOR_METRICS", 1)      # minimum closed trades before any window metric calculation
STABILITY_WINDOW_ADAPT = True              # adapt window sizes to available trades
STABILITY_NAN_SCORE_DEFAULT = 0.0          # fallback when score computation yields NaN
STABILITY_INSUFFICIENT_DATA_STATUS = "OBSERVE"   # status assigned when trade count is insufficient

# Verdict floors, decoupled from the (relaxed) computation thresholds above.
# The intraday relaxation (STABILITY_MIN_TRADES_FOR_METRICS 3->1, ROLLING_SHORT
# 5->3) speeds up metric *computation*, but the stability verdicts keep the
# pre-relaxation floors so tiny samples are never judged:
#   - below STABILITY_MIN_TRADES_INSUFFICIENT closes the sample is still
#     insufficient -> OBSERVE/'insufficient_data';
#   - below STABILITY_MIN_TRADES_SHORT_WINDOW closes the short rolling
#     window is not full -> OBSERVE/'window_not_full' (pf_20/wr_20/
#     expectancy_20 stay placeholder 0.0 at 3-4 closes instead of OFFing
#     a profitable preset with 'pf20_below_1').
STABILITY_MIN_TRADES_INSUFFICIENT = 3
STABILITY_MIN_TRADES_SHORT_WINDOW = 5

# =========================
# PRESET SCORE (IMMUTABLE RESULT OBJECT)
# =========================

@dataclass(frozen=True)
class PresetScore:
    preset: str
    label: str
    raw_score: float
    status: str
    status_reason: str
    closed_trades: int
    pf_20: float
    pf_50: float
    wr_20: float
    expectancy_20: float
    expectancy_50: float
    payoff_20: float
    max_dd: float
    current_dd: float
    loss_streak: int
    longest_loss_streak: int
    confidence: float
    profit_concentration: float
    total_closed_pnl: float

    @property
    def avg_pnl(self) -> float:
        return float(self.total_closed_pnl) / max(int(self.closed_trades), 1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["avg_pnl"] = self.avg_pnl
        return d

    def __repr__(self) -> str:
        return (f"PresetScore(preset={self.preset!r}, label={self.label!r}, "
                f"status={self.status!r}, raw={self.raw_score:.2f}, "
                f"trades={self.closed_trades}, pf20={self.pf_20:.2f}, "
                f"streak={self.loss_streak})")


# =========================
# PRESET EVALUATION (FRESH-STATE PER CALL)
# =========================

class PresetEvaluation:
    def __init__(self):
        pass

    def evaluate(
        self,
        engine: 'StabilityEngineMixin',
        closed_df: pd.DataFrame,
        preset_key: str,
        preset_label: str,
    ) -> PresetScore:
        metrics = engine._compute_stability_metrics(closed_df)
        status, reason = engine._preset_health_status(metrics)
        return engine._build_preset_score(metrics, status, reason, preset_key, preset_label)


def rank_comparison_df(df):
    """Canonical preset ranking - the single source of truth for winner order.

    Used by the stability engine AND the live execution-state winner paths so
    the displayed winner and the ledger winner can never disagree. Sort keys:
    status priority, positive closed pnl, smoothed score, confidence, pf_20,
    expectancy_20, total closed pnl, avg pnl - all descending.
    """
    out = df.copy()
    status_priority = {"ACTIVE": 3, "WARNING": 2, "OBSERVE": 1, "INSUFFICIENT_DATA": 1, "OFF": 0, "": 0}
    if "status" in out.columns:
        out["_status_priority"] = out["status"].map(lambda x: status_priority.get(str(x), 0))
    else:
        out["_status_priority"] = 3
    # Use total_closed_pnl (realized) for the positive-PnL flag since it
    # reflects actual closed trade performance, not unrealized positions.
    pnl_col = "total_closed_pnl" if "total_closed_pnl" in out.columns else "total_pnl"
    out["_positive_closed_pnl"] = out[pnl_col].apply(lambda x: x > 0 if pd.notna(x) else False)
    keys = ["_status_priority", "_positive_closed_pnl", "smoothed_score", "confidence",
            "pf_20", "expectancy_20", pnl_col, "avg_pnl"]
    keys = [k for k in keys if k in out.columns]
    return (out.sort_values(keys, ascending=False)
            .drop(columns=["_status_priority", "_positive_closed_pnl"], errors="ignore")
            .reset_index(drop=True))


class StabilityEngineMixin:
    def reset(self):
        pass

    def _safe_float(self, v, default=0.0):
        try:
            if v is None:
                return default
            x = float(v)
            if math.isnan(x):
                return default
            if math.isinf(x):
                return PF_CAP
            return x
        except Exception:
            return default

    def _closed_trades_df(self, trades_by_tf, timeframe=None):
        """
        Collect only CLOSED trades.
        Do not rank presets using unrealized/open PnL.
        """
        frames = []
        for tf_name, tdf in trades_by_tf.items():
            if timeframe is not None and str(tf_name) != str(timeframe):
                continue
            if tdf is None or tdf.empty:
                continue
            if "exit_time" not in tdf.columns or "pnl" not in tdf.columns:
                continue

            temp = tdf.copy()
            exit_str = temp["exit_time"].astype(str).fillna("")
            closed_mask = (
                temp["exit_time"].notna()
                & (exit_str != "")
                & (exit_str.str.lower() != "nan")
            )
            temp = temp[closed_mask].copy()
            if temp.empty:
                continue
            temp["timeframe"] = str(tf_name)
            temp["pnl"] = pd.to_numeric(temp["pnl"], errors="coerce").fillna(0.0)
            frames.append(temp)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _max_drawdown_from_pnl(self, pnl_series):
        if pnl_series is None or len(pnl_series) == 0:
            return 0.0
        equity = pd.Series(pnl_series).cumsum()
        peak = equity.cummax()
        dd = equity - peak
        return float(abs(dd.min())) if not dd.empty else 0.0

    def _current_drawdown_from_pnl(self, pnl_series):
        if pnl_series is None or len(pnl_series) == 0:
            return 0.0
        equity = pd.Series(pnl_series).cumsum()
        peak = equity.cummax()
        current_dd = equity.iloc[-1] - peak.iloc[-1]
        return float(abs(current_dd))

    def _loss_streak(self, pnl_series):
        streak = 0
        for x in reversed(list(pnl_series)):
            if x <= 0:
                streak += 1
            else:
                break
        return streak

    def _longest_loss_streak(self, pnl_series):
        longest = 0
        current = 0
        for x in pnl_series:
            if x <= 0:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        return longest

    def _profit_factor_from_pnl(self, pnl_series):
        if pnl_series is None or len(pnl_series) == 0:
            return 0.0
        pnl = pd.Series(pnl_series).astype(float)
        gp = float(pnl[pnl > 0].sum())
        gl = float(-pnl[pnl <= 0].sum())
        if gl > 0:
            return min(float(gp / gl), PF_CAP)
        if gp > 0:
            return PF_CAP
        return 0.0

    def _win_rate_from_pnl(self, pnl_series):
        if pnl_series is None or len(pnl_series) == 0:
            return 0.0
        pnl = pd.Series(pnl_series).astype(float)
        return float((pnl > 0).sum() / len(pnl) * 100.0)

    def _expectancy_from_pnl(self, pnl_series):
        if pnl_series is None or len(pnl_series) == 0:
            return 0.0
        return float(pd.Series(pnl_series).astype(float).mean())

    def _payoff_ratio_from_pnl(self, pnl_series):
        if pnl_series is None or len(pnl_series) == 0:
            return 0.0
        pnl = pd.Series(pnl_series).astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        if wins.empty or losses.empty:
            return 0.0
        avg_win = float(wins.mean())
        avg_loss = float(abs(losses.mean()))
        if avg_loss <= 0:
            return 0.0
        return float(avg_win / avg_loss)

    def _profit_concentration(self, pnl_series):
        """
        If one trade contributes too much of gross profit, the result may be lucky/fragile.
        """
        if pnl_series is None or len(pnl_series) == 0:
            return 1.0
        pnl = pd.Series(pnl_series).astype(float)
        wins = pnl[pnl > 0]
        if wins.empty:
            return 1.0
        gross_profit = float(wins.sum())
        if gross_profit <= 0:
            return 1.0
        return float(wins.max() / gross_profit)

    def _confidence_from_trades(self, trades):
        try:
            trades = int(trades)
        except Exception:
            trades = 0
        return float(min(1.0, max(0.0, trades / STABILITY_IDEAL_TRADES)))

    def _rolling_slice(self, pnl_series, n):
        pnl = list(pnl_series)
        if len(pnl) <= n:
            return pnl
        return pnl[-n:]

    def _compute_stability_metrics(self, closed_df):
        if closed_df is None or closed_df.empty or "pnl" not in closed_df.columns:
            return {
                "closed_trades": 0,
                "pf_20": 0.0, "pf_50": 0.0, "pf_100": 0.0,
                "wr_20": 0.0, "wr_50": 0.0,
                "expectancy_20": 0.0, "expectancy_50": 0.0, "expectancy_100": 0.0,
                "payoff_20": 0.0, "payoff_50": 0.0,
                "max_dd": 0.0, "current_dd": 0.0,
                "loss_streak": 0, "longest_loss_streak": 0,
                "confidence": 0.0,
                "profit_concentration": 1.0,
                "total_closed_pnl": 0.0,
                "_has_short": False, "_has_medium": False, "_has_long": False,
                "_insufficient_data": True,
                "_win_count": 0,
            }

        df = closed_df.copy()
        if "exit_time" in df.columns:
            df["_exit_sort"] = pd.to_datetime(df["exit_time"], errors="coerce")
            df = df.sort_values("_exit_sort").drop(columns=["_exit_sort"])

        pnl_all = pd.to_numeric(df["pnl"], errors="coerce").fillna(0.0).tolist()
        closed_trades = len(pnl_all)

        zero_windows = {
            "pf_20": 0.0, "pf_50": 0.0, "pf_100": 0.0,
            "wr_20": 0.0, "wr_50": 0.0,
            "expectancy_20": 0.0, "expectancy_50": 0.0, "expectancy_100": 0.0,
            "payoff_20": 0.0, "payoff_50": 0.0,
        }

        if closed_trades < STABILITY_MIN_TRADES_FOR_METRICS:
            return {
                "closed_trades": int(closed_trades),
                **zero_windows,
                "max_dd": self._max_drawdown_from_pnl(pnl_all),
                "current_dd": self._current_drawdown_from_pnl(pnl_all),
                "loss_streak": self._loss_streak(pnl_all),
                "longest_loss_streak": self._longest_loss_streak(pnl_all),
                "confidence": float(min(1.0, max(0.0, closed_trades / STABILITY_MIN_TRADES_FOR_METRICS))),
                "profit_concentration": self._profit_concentration(pnl_all),
                "total_closed_pnl": float(sum(pnl_all)),
                "_has_short": False, "_has_medium": False, "_has_long": False,
                "_insufficient_data": True,
                "_win_count": int(sum(1 for x in pnl_all if x > 0)),
            }

        if STABILITY_WINDOW_ADAPT:
            # Window adapt: the short window only counts as "full" at
            # STABILITY_MIN_TRADES_SHORT_WINDOW closes (pre-relaxation floor),
            # not at ROLLING_SHORT - see the verdict-floors comment above.
            has_short = closed_trades >= STABILITY_MIN_TRADES_SHORT_WINDOW
            has_medium = closed_trades >= ROLLING_MEDIUM
            has_long = closed_trades >= ROLLING_LONG
        else:
            has_short = True
            has_medium = True
            has_long = True

        pnl_20 = self._rolling_slice(pnl_all, ROLLING_SHORT) if has_short else pnl_all[-ROLLING_SHORT:] if closed_trades >= 1 else []
        pnl_50 = self._rolling_slice(pnl_all, ROLLING_MEDIUM) if has_medium else []
        pnl_100 = self._rolling_slice(pnl_all, ROLLING_LONG) if has_long else []

        return {
            "closed_trades": int(closed_trades),
            "pf_20": self._profit_factor_from_pnl(pnl_20) if has_short else 0.0,
            "pf_50": self._profit_factor_from_pnl(pnl_50),
            "pf_100": self._profit_factor_from_pnl(pnl_100),
            "wr_20": self._win_rate_from_pnl(pnl_20) if has_short else 0.0,
            "wr_50": self._win_rate_from_pnl(pnl_50),
            "expectancy_20": self._expectancy_from_pnl(pnl_20) if has_short else 0.0,
            "expectancy_50": self._expectancy_from_pnl(pnl_50),
            "expectancy_100": self._expectancy_from_pnl(pnl_100),
            "payoff_20": self._payoff_ratio_from_pnl(pnl_20) if has_short else 0.0,
            "payoff_50": self._payoff_ratio_from_pnl(pnl_50),
            "max_dd": self._max_drawdown_from_pnl(pnl_all),
            "current_dd": self._current_drawdown_from_pnl(pnl_all),
            "loss_streak": self._loss_streak(pnl_all),
            "longest_loss_streak": self._longest_loss_streak(pnl_all),
            "confidence": self._confidence_from_trades(closed_trades),
            "profit_concentration": self._profit_concentration(pnl_all),
            "total_closed_pnl": float(sum(pnl_all)),
            "_has_short": has_short, "_has_medium": has_medium, "_has_long": has_long,
            # Metrics are being computed (trades >= STABILITY_MIN_TRADES_FOR_METRICS),
            # but the stability verdicts keep the higher pre-relaxation floor:
            # below STABILITY_MIN_TRADES_INSUFFICIENT closes the sample still
            # reads as insufficient (OBSERVE/'insufficient_data').
            "_insufficient_data": closed_trades < STABILITY_MIN_TRADES_INSUFFICIENT,
            "_win_count": int(sum(1 for x in pnl_all if x > 0)),
        }

    def _preset_health_status(self, m, total_pnl=None,
                              open_unrealized_pnl=0.0, open_positions=0,
                              history_metrics=None):
        trades = int(m.get("closed_trades", 0))
        # The negative-pnl guard below is strictly realized: whenever any
        # closed trade exists, prefer total_closed_pnl over the passed-in
        # total_pnl which may contain open-position unrealized PnL. This
        # keeps open profits/losses out of the OFF decision (a breakeven
        # close + profitable opens still reads as breakeven, and a positive
        # realized day + losing opens must not be turned OFF).
        if total_pnl is None or trades > 0:
            total_pnl = float(m.get("total_closed_pnl", 0))

        # Negative realized PnL must turn a preset OFF even when the sample is
        # still below STABILITY_MIN_TRADES_INSUFFICIENT. Previously the
        # "insufficient_data" early-return shadowed this check, so losing
        # presets stayed OBSERVE forever.
        if total_pnl <= 0 and trades >= STABILITY_MIN_TRADES_OBSERVE:
            return "OFF", "negative_total_pnl"

        if m.get("_insufficient_data", False):
            # Trending-day promotion: winners that ride a trend stay open for
            # a long time, so closed_trades can stay below the metrics minimum
            # for hours. A preset already holding open positions in profit is
            # NOT data-starved:
            #   - historical edge (closed trades from the full simulated
            #     window: warmup days + today) + today's open profit
            #     -> ACTIVE at reduced size (0.5x). The history window proves
            #     the edge with REALIZED trades; today's open profit proves
            #     the edge is firing right now.
            #   - today's open profit alone -> WARNING (0.25x).
            # Scoring still uses closed trades only.
            if open_positions > 0 and open_unrealized_pnl > 0:
                if history_metrics and not history_metrics.get("_insufficient_data", True):
                    h_trades = int(history_metrics.get("closed_trades", 0))
                    h_pf20 = float(history_metrics.get("pf_20", 0.0))
                    h_exp20 = float(history_metrics.get("expectancy_20", 0.0))
                    h_streak = int(history_metrics.get("loss_streak", 0))
                    if (h_trades >= STABILITY_MIN_TRADES_ACTIVATE
                            and h_pf20 >= PF_ACTIVATE
                            and h_exp20 > EXPECTANCY_ACTIVATE
                            and h_streak < MAX_ALLOWED_LOSS_STREAK):
                        return "ACTIVE", "historical_edge_with_open_profit"
                return "WARNING", "open_position_in_profit_insufficient_closed"
            return STABILITY_INSUFFICIENT_DATA_STATUS, "insufficient_data"

        # Unreachable while STABILITY_MIN_TRADES_INSUFFICIENT >= 1: the
        # insufficient-data return above already swallows closed_trades == 0.
        if trades == 0:
            return STABILITY_INSUFFICIENT_DATA_STATUS, "zero_trades"
        pf20 = float(m.get("pf_20", 0.0))
        exp20 = float(m.get("expectancy_20", 0.0))
        exp50 = float(m.get("expectancy_50", 0.0))
        current_dd = float(m.get("current_dd", 0.0))
        max_dd = float(m.get("max_dd", 0.0))
        loss_streak = int(m.get("loss_streak", 0))
        concentration = float(m.get("profit_concentration", 1.0))
        reasons = []

        # Robust profitable system override: if total_pnl > 0 with controlled risk,
        # promote to ACTIVE regardless of standard PF or trade-count thresholds.
        if total_pnl > 0:
            dd_ok = current_dd <= max_dd * 0.6 if max_dd > 0 else True
            if (dd_ok and max_dd < total_pnl * 0.8 and loss_streak < 3
                    and pf20 > PF_WARNING_LOW and trades >= STABILITY_MIN_TRADES_OBSERVE
                    and exp20 > EXPECTANCY_ACTIVATE):
                return "ACTIVE", "robust_total_pnl"

        if trades < STABILITY_MIN_TRADES_OBSERVE:
            return "OBSERVE", "not_enough_trades"

        # STABILITY_WINDOW_ADAPT zeroes the rolling-window metrics until
        # STABILITY_MIN_TRADES_SHORT_WINDOW closes exist: at 3-4 closed
        # trades pf_20/wr_20/
        # expectancy_20 are placeholder 0.0, not real ratios. Judging them
        # would OFF profitable presets (e.g. "+15 PnL -> OFF pf20_below_1"
        # with a 67% win rate). Risk signals computed from the full series
        # (loss streak, drawdown) still apply; otherwise wait for more
        # closes instead of fabricating OFF reasons from zeros.
        if not m.get("_has_short", True):
            if loss_streak >= MAX_ALLOWED_LOSS_STREAK:
                return "OFF", "loss_streak_high"
            if max_dd > 0 and current_dd > MAX_DD_MULTIPLIER * max_dd:
                return "OFF", "drawdown_abnormal"
            return STABILITY_INSUFFICIENT_DATA_STATUS, "window_not_full"

        if pf20 < PF_WARNING_LOW:
            reasons.append("pf20_below_1")
        if exp20 < EXPECTANCY_ACTIVATE:
            reasons.append("expectancy20_negative")
        if loss_streak >= MAX_ALLOWED_LOSS_STREAK:
            reasons.append("loss_streak_high")
        if max_dd > 0 and current_dd > MAX_DD_MULTIPLIER * max_dd:
            reasons.append("drawdown_abnormal")
        if concentration > MAX_PROFIT_CONCENTRATION and trades < STABILITY_IDEAL_TRADES:
            if total_pnl > 0 and pf20 >= PF_ACTIVATE and exp20 > 0:
                return "OBSERVE", "profit_concentration_high_but_profitable"
            reasons.append("profit_concentration_high")

        if reasons:
            return "OFF", ",".join(reasons)

        # Unreachable while STABILITY_MIN_TRADES_ACTIVATE <=
        # STABILITY_MIN_TRADES_FOR_METRICS (both 3 today) - re-arms if the
        # activation minimum is raised above the metrics minimum.
        if trades < STABILITY_MIN_TRADES_ACTIVATE:
            return "OBSERVE", "sample_under_activation_minimum"
        if PF_WARNING_LOW <= pf20 < PF_ACTIVATE:
            return "WARNING", "pf20_between_1_and_1_2"
        if exp20 > 0 and exp50 < 0:
            return "WARNING", "short_term_good_but_medium_term_weak"

        if trades >= STABILITY_MIN_TRADES_ACTIVATE and pf20 >= PF_ACTIVATE and exp20 > EXPECTANCY_ACTIVATE and loss_streak < MAX_ALLOWED_LOSS_STREAK:
            return "ACTIVE", "edge_confirmed"

        return "WARNING", "mixed_conditions"

    def _score_from_metrics(self, m):
        closed_trades = int(m.get("closed_trades", 0))
        if closed_trades == 0:
            return 0.0

        pf20 = min(float(m.get("pf_20", 0.0)), PF_CAP)
        pf50 = min(float(m.get("pf_50", 0.0)), PF_CAP)
        exp20 = float(m.get("expectancy_20", 0.0))
        exp50 = float(m.get("expectancy_50", 0.0))
        wr20 = float(m.get("wr_20", 0.0))
        payoff20 = float(m.get("payoff_20", 0.0))
        confidence = float(m.get("confidence", 0.0))
        max_dd = float(m.get("max_dd", 0.0))
        current_dd = float(m.get("current_dd", 0.0))
        loss_streak = int(m.get("loss_streak", 0))
        concentration = float(m.get("profit_concentration", 1.0))
        win_count = int(m.get("_win_count", 0))
        total_closed_pnl = float(m.get("total_closed_pnl", 0.0))
        has_medium = bool(m.get("_has_medium", False))

        exp_score = math.tanh((exp20 + exp50) / 100.0) * 20.0

        pf20_weight = 18.0
        pf50_weight = 12.0
        if not has_medium and pf20_weight > 0:
            pf20_weight += pf50_weight
            pf50_weight = 0.0
        pf_score = (pf20 * pf20_weight) + (pf50 * pf50_weight)

        wr_score = (wr20 / 100.0) * 10.0
        payoff_score = min(payoff20, 5.0) * 5.0
        confidence_score = confidence * 25.0

        # PnL magnitude bonus: reward presets that actually generate meaningful
        # profit, not just good ratios. Uses tanh for diminishing returns so
        # the first $1k matters more than the next $10k.
        pnl_bonus = max(0.0, math.tanh(max(total_closed_pnl, 0) / 2000.0) * 15.0)

        dd_penalty = 0.0
        if max_dd > 0:
            dd_penalty = min(25.0, (current_dd / max_dd) * 15.0)
        streak_penalty = min(20.0, loss_streak * 2.5)

        concentration_penalty = 0.0
        # A single winner trivially owns 100% of gross profit
        # (concentration = 1.0); penalizing that manufactures negative scores
        # for ACTIVE presets with tiny samples (e.g. one closed win -> score
        # -11). Only apply the concentration penalty when at least 2 winning
        # trades make the statistic meaningful, and never while the sample
        # is still insufficient for stability evaluation.
        if (concentration > MAX_PROFIT_CONCENTRATION
                and win_count >= 2
                and not m.get("_insufficient_data", False)):
            concentration_penalty = 20.0 * concentration

        raw_score = pf_score + exp_score + wr_score + payoff_score + confidence_score + pnl_bonus - dd_penalty - streak_penalty - concentration_penalty

        if math.isnan(raw_score):
            print(
                f"[stability] Score computation produced NaN for preset with metrics: "
                f"pf20={pf20}, pf50={pf50}, exp20={exp20}, exp50={exp50}, "
                f"wr20={wr20}, payoff20={payoff20}, confidence={confidence}, "
                f"closed_trades={closed_trades}. Using default {STABILITY_NAN_SCORE_DEFAULT}."
            )
            raw_score = STABILITY_NAN_SCORE_DEFAULT

        return float(round(raw_score, 4))

    def _load_stability_state(self, base_dir):
        # Clock-aware: DATA_MODE=HISTORICAL names the state file after the
        # replay date (parity with the live day's file). LIVE is unchanged
        # (_today() == wall-clock today).
        today = self._today().strftime('%Y%m%d')
        path = os.path.join(base_dir, f"preset_stability_state_{today}.csv")
        if not os.path.isfile(path):
            return {}, path
        try:
            stored_session = read_csv_with_metadata(path)
            current_session = get_session_id()
            if stored_session and stored_session != current_session:
                # The counters (smoothed_score / active_scans / off_scans) are
                # day-scoped scalars, safe to carry across engine restarts.
                # Keep them - otherwise every restart wipes the day's
                # stability memory and the smoothing restarts from scratch.
                _stability_log.debug(
                    "[stability] state file from session %s, current %s - "
                    "carrying counters across restart", stored_session, current_session)
            skip_rows = 1 if stored_session else 0
            df = pd.read_csv(path, skiprows=skip_rows)
            state = {}
            for _, r in df.iterrows():
                key = str(r.get("preset", ""))
                if not key:
                    continue
                state[key] = {
                    "smoothed_score": self._safe_float(r.get("smoothed_score", 0.0)),
                    "last_status": str(r.get("status", "")),
                    "status_reason": str(r.get("status_reason", "")),
                    "active_scans": int(self._safe_float(r.get("active_scans", 0))),
                    "off_scans": int(self._safe_float(r.get("off_scans", 0))),
                }
            return state, path
        except Exception:
            return {}, path

    def _save_stability_state(self, path, rows):
        try:
            df = pd.DataFrame(rows)
            write_csv_with_metadata(path, df, add_metadata=True)
        except Exception as e:
            print(f"[stability] Could not save state: {e}")

    def evaluate_preset(
        self,
        closed_df: pd.DataFrame,
        preset_key: str,
        preset_label: str = "",
    ) -> PresetScore:
        # NOTE: this path calls _preset_health_status without open-position /
        # history-window args, so the trending-day promotion (Route 3,
        # 'historical_edge_with_open_profit') never fires here. Live sweeps
        # go through _apply_stability_engine_to_results, which passes the
        # full argument set - do not route live ranking through this method.
        evaluation = PresetEvaluation()
        if closed_df is None or closed_df.empty:
            metrics = self._compute_stability_metrics(closed_df)
            status, reason = self._preset_health_status(metrics)
            return self._build_preset_score(metrics, status, reason, preset_key, preset_label, force_raw_zero=True)
        return evaluation.evaluate(self, closed_df, preset_key, preset_label)

    def _build_preset_score(
        self, metrics: dict, status: str, reason: str,
        preset_key: str, preset_label: str,
        force_raw_zero: bool = False,
    ) -> PresetScore:
        raw_score = 0.0 if force_raw_zero else self._score_from_metrics(metrics)
        return PresetScore(
            preset=preset_key,
            label=preset_label,
            raw_score=round(raw_score, 4),
            status=status,
            status_reason=reason,
            closed_trades=int(metrics.get("closed_trades", 0)),
            pf_20=round(float(metrics.get("pf_20", 0.0)), 4),
            pf_50=round(float(metrics.get("pf_50", 0.0)), 4),
            wr_20=round(float(metrics.get("wr_20", 0.0)), 2),
            expectancy_20=round(float(metrics.get("expectancy_20", 0.0)), 4),
            expectancy_50=round(float(metrics.get("expectancy_50", 0.0)), 4),
            payoff_20=round(float(metrics.get("payoff_20", 0.0)), 4),
            max_dd=round(float(metrics.get("max_dd", 0.0)), 4),
            current_dd=round(float(metrics.get("current_dd", 0.0)), 4),
            loss_streak=int(metrics.get("loss_streak", 0)),
            longest_loss_streak=int(metrics.get("longest_loss_streak", 0)),
            confidence=round(float(metrics.get("confidence", 0.0)), 4),
            profit_concentration=round(float(metrics.get("profit_concentration", 0.0)), 4),
            total_closed_pnl=round(float(metrics.get("total_closed_pnl", 0.0)), 2),
        )

    def _apply_stability_engine_to_results(self, results, base_dir, live_mode=True,
                                           config=None):
        state, state_path = self._load_stability_state(base_dir)
        out_rows = []
        _stability_log.debug("[stability] ranking %d preset(s) | live=%s | state_loaded=%d",
                             len(results), live_mode, len(state))

        # Stability hysteresis v2 (plan §7, flag stability_hysteresis_v2):
        # explicit switch-state machine + cooldown + promotion evidence,
        # persisted as a per-day snapshot.  Off by default - the legacy
        # statuses are reported unchanged.
        _hysteresis = None
        _hysteresis_states = {}
        _hysteresis_path = ""
        if config is not None and bool(getattr(config, "stability_hysteresis_v2", False)):
            from trading_engine.stability.hysteresis import (
                StabilityTransitionTracker,
                load_transition_states,
                save_transition_states,
            )
            _hysteresis = StabilityTransitionTracker(
                promotion_improvement_pct=float(
                    getattr(config, "hysteresis_promotion_improvement_pct", 10.0) or 10.0),
                min_scans_before_promotion=int(
                    getattr(config, "hysteresis_min_scans_before_promotion", 3) or 3),
                cooldown_minutes=int(
                    getattr(config, "hysteresis_cooldown_minutes", 15) or 15),
            )
            _hysteresis_path = os.path.join(base_dir, "stability_transitions.json")
            _hysteresis_states = load_transition_states(_hysteresis_path)

        for r in results:
            preset_key = str(r.get("preset", ""))
            metrics = r.get("_stability_metrics", {}) or {}
            history_metrics = r.get("_history_metrics") or {}
            label = str(r.get("label", preset_key))
            open_positions = int(r.get("open_positions", 0) or 0)
            open_unrealized_pnl = float(r.get("open_unrealized_pnl", 0.0) or 0.0)
            status, reason = self._preset_health_status(
                metrics,
                total_pnl=float(r.get("total_pnl", 0)) if r.get("total_pnl") is not None else None,
                open_unrealized_pnl=open_unrealized_pnl,
                open_positions=open_positions,
                history_metrics=history_metrics,
            )

            if metrics.get("_insufficient_data", False):
                closed_count = metrics.get("closed_trades", 0)
                if reason == "historical_edge_with_open_profit":
                    print(
                        f"[stability] Preset {label}: {open_positions} open position(s) "
                        f"in profit ({open_unrealized_pnl:+.2f}) + historical edge "
                        f"(closed={history_metrics.get('closed_trades', 0)} "
                        f"pf20={history_metrics.get('pf_20', 0):.2f} "
                        f"exp20={history_metrics.get('expectancy_20', 0):.2f}) - "
                        f"promoted to ACTIVE at reduced size."
                    )
                elif reason == "open_position_in_profit_insufficient_closed":
                    print(
                        f"[stability] Preset {label}: {open_positions} open position(s) "
                        f"in profit ({open_unrealized_pnl:+.2f}) with {closed_count} closed "
                        f"trade(s) - promoted to WARNING so the trend trades at reduced size."
                    )
                elif closed_count == 0:
                    best_tf = str(r.get("best_tf", ""))
                    tf_part = f" on {best_tf}" if best_tf else ""
                    print(
                        f"[stability] Preset {label}: Backtest produced 0 trades{tf_part} -- "
                        f"check filters/config. Status: {STABILITY_INSUFFICIENT_DATA_STATUS}."
                    )
                else:
                    print(
                        f"[stability] Preset {label}: Only {closed_count} closed trades "
                        f"(< {STABILITY_MIN_TRADES_FOR_METRICS}). Insufficient for stability evaluation. "
                        f"Status: {STABILITY_INSUFFICIENT_DATA_STATUS}."
                    )

            raw_score = self._score_from_metrics(metrics)
            prev = state.get(preset_key, {})
            prev_score = float(prev.get("smoothed_score", raw_score))

            _transition_fields = {}
            if _hysteresis is not None:
                from trading_engine.stability.hysteresis import (
                    PresetTransitionState,
                )
                h_state = _hysteresis_states.get(preset_key)
                if h_state is None:
                    h_state = PresetTransitionState(preset=preset_key)
                    _hysteresis_states[preset_key] = h_state
                _clock_now = getattr(self, "_now", None)
                scan_ts = (_clock_now() if _clock_now is not None
                           else datetime.now())
                _mapped = {
                    "ACTIVE": "ACTIVE", "WARNING": "OBSERVE",
                    "INSUFFICIENT_DATA": "INSUFFICIENT",
                    "COOLDOWN": "COOLDOWN", "OFF": "OFF",
                }.get(str(status).upper(), "INSUFFICIENT")
                try:
                    transition = _hysteresis.apply(
                        h_state,
                        status=_mapped,
                        metrics={
                            "closed_trades": metrics.get("closed_trades", 0),
                            "pf_20": metrics.get("pf_20", 0.0),
                            "profit_factor": metrics.get("pf_20", 0.0),
                            "max_dd": metrics.get("max_dd", 0.0),
                        },
                        scan_ts=(
                            scan_ts.isoformat()
                            if hasattr(scan_ts, "isoformat") else str(scan_ts)
                        ),
                    )
                    _transition_fields = {
                        "transition_status": transition.new_status,
                        "transition_reason": transition.reason,
                        "transition_incumbent_kept": transition.incumbent_kept,
                        "transition_eligible_scans": transition.eligible_scans,
                    }
                except ValueError:
                    # Stale replay snapshot: keep reporting without the
                    # transition columns (the leakage guard fired).
                    _transition_fields = {}

            if live_mode:
                smoothed_score = SCORE_SMOOTH_ALPHA * raw_score + (1.0 - SCORE_SMOOTH_ALPHA) * prev_score
            else:
                smoothed_score = raw_score

            active_scans = int(prev.get("active_scans", 0))
            off_scans = int(prev.get("off_scans", 0))
            has_open_positions = bool(r.get("_has_open_positions", False))

            # Increment active_scans ONLY when the preset is genuinely ACTIVE.
            # Presets merely holding open positions must not inflate the
            # activity counters that feed the confidence metrics.
            if status == "ACTIVE":
                active_scans += 1
            elif status == "OFF" and not has_open_positions:
                off_scans += 1

            if status == "ACTIVE":
                if metrics.get("pf_20", 0) >= PF_STRONG and metrics.get("confidence", 0) >= 0.50:
                    size_multiplier = 1.00
                else:
                    size_multiplier = 0.50
            elif status == "WARNING":
                size_multiplier = 0.25
            else:
                size_multiplier = 0.00

            row = dict(r)
            row.pop("_stability_metrics", None)
            row.pop("_history_metrics", None)
            row.update({
                "status": status,
                "status_reason": reason,
                "raw_score": round(raw_score, 4),
                "smoothed_score": round(smoothed_score, 4),
                "size_multiplier": size_multiplier,
                "closed_trades": metrics.get("closed_trades", 0),
                "pf_20": round(metrics.get("pf_20", 0.0), 4),
                "pf_50": round(metrics.get("pf_50", 0.0), 4),
                "wr_20": round(metrics.get("wr_20", 0.0), 2),
                "expectancy_20": round(metrics.get("expectancy_20", 0.0), 4),
                "expectancy_50": round(metrics.get("expectancy_50", 0.0), 4),
                "payoff_20": round(metrics.get("payoff_20", 0.0), 4),
                "max_dd": round(metrics.get("max_dd", 0.0), 4),
                "current_dd": round(metrics.get("current_dd", 0.0), 4),
                "loss_streak": metrics.get("loss_streak", 0),
                "confidence": round(metrics.get("confidence", 0.0), 4),
                "profit_concentration": round(metrics.get("profit_concentration", 0.0), 4),
                "total_closed_pnl": round(metrics.get("total_closed_pnl", 0.0), 2),
                "avg_pnl": round(float(metrics.get("total_closed_pnl", 0.0)) / max(int(metrics.get("closed_trades", 0)), 1), 2),
                "active_scans": active_scans,
                "off_scans": off_scans,
                **_transition_fields,
            })
            out_rows.append(row)

        if not out_rows:
            return pd.DataFrame()

        if _hysteresis is not None:
            from trading_engine.stability.hysteresis import (
                save_transition_states,
            )
            save_transition_states(_hysteresis_path, _hysteresis_states)

        state_rows = []
        # Clock-aware timestamp: DATA_MODE=HISTORICAL reports the replayed
        # session time (like every other state timestamp), LIVE falls back to
        # the wall clock. Standalone use (no _now) keeps datetime.now().
        _clock_now = getattr(self, "_now", None)
        updated_at = (_clock_now() if _clock_now is not None
                      else datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
        for row in out_rows:
            state_rows.append({
                "preset": row.get("preset"),
                "label": row.get("label"),
                "status": row.get("status"),
                "status_reason": row.get("status_reason"),
                "raw_score": row.get("raw_score"),
                "smoothed_score": row.get("smoothed_score"),
                "active_scans": row.get("active_scans"),
                "off_scans": row.get("off_scans"),
                "updated_at": updated_at,
            })
        self._save_stability_state(state_path, state_rows)

        df = pd.DataFrame(out_rows)
        df = rank_comparison_df(df)
        if not df.empty:
            top = df.iloc[0]
            _stability_log.debug(
                "[stability] ranked winner: preset=%s [%s] status=%s score=%.2f "
                "closed_pnl=%.2f trades=%s",
                top.get("preset"), top.get("label"), top.get("status"),
                top.get("smoothed_score", 0.0), top.get("total_closed_pnl", 0.0),
                top.get("closed_trades", 0),
            )
        return df
