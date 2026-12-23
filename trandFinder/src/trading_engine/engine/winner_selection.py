"""WinnerSelectionMixin - extracted from live_engine.py (verbatim methods)."""

from __future__ import annotations

from trading_engine.stability.engine import rank_comparison_df
from trading_engine.storage.session import write_csv_with_metadata
import glob
import logging
import os
import pandas as pd

_log = logging.getLogger(__name__)


class WinnerSelectionMixin:
    def _best_across_comparisons(self, base_dir):
        """Return the winner of the LATEST preset comparison, canonically ranked.

        Uses the same ranking as the stability engine (rank_comparison_df) so
        the ledger winner can never disagree with the displayed winner.
        """
        import glob
        from trading_engine.stability.engine import rank_comparison_df
        for cf in sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")), reverse=True):
            try:
                df = pd.read_csv(cf, comment="#")
                if df.empty:
                    continue
                if "status" in df.columns:
                    df = df[df["status"].astype(str).str.upper() != "OFF"]
                if df.empty:
                    continue
                ranked = rank_comparison_df(df)
                if not ranked.empty:
                    return ranked.iloc[0].to_dict()
            except Exception:
                continue
        return None
    @staticmethod
    def _safe_env_float(name, default):
        """Parse a float env knob, falling back on junk values."""
        try:
            return float(os.getenv(name, "") or default)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _safe_env_int(name, default):
        """Parse an int env knob, falling back on junk values."""
        try:
            return int(os.getenv(name, "") or default)
        except (TypeError, ValueError):
            return int(default)

    @staticmethod
    def _safe_int(value, default=0):
        """Coerce a possibly-corrupted value to int."""
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default
    def _rank_presets(self, df):
        """Canonical preset ranking (shared with the stability engine)."""
        from trading_engine.stability.engine import rank_comparison_df
        return rank_comparison_df(df)
    def _select_execution_winner(self, ranked, session_dir, state_date):
        """Choose the execution-ledger winner from a canonically ranked frame.

        Two guards on top of the canonical ranking:

        1. Hysteresis: while the incumbent (the previous write's winner) is
           still ACTIVE and its smoothed score is within
           LIVE_WINNER_HYSTERESIS_PCT (default 5%) of the challenger, it keeps
           the title - stopping the scan-to-scan promotion churn.
        2. Net-negative gate: a candidate whose all-time profit factor is
           below 1.0 AND total_pnl is negative cannot be promoted for NEW
           entries while a healthier candidate exists.
        """
        df = ranked
        if df is None or df.empty:
            return None
        hysteresis_pct = self._safe_env_float("LIVE_WINNER_HYSTERESIS_PCT", "5")

        prev_path = os.path.join(
            session_dir, f"execution_state_{state_date.isoformat()}.json")
        prev = self._load_previous_state(prev_path)
        incumbent_key = ""
        prev_partial = False
        if prev and isinstance(prev.get("signal_info"), dict):
            incumbent_key = str(prev.get("signal_info", {}).get("preset", "") or "")
            prev_partial = bool(prev.get("partial", False))

        # An exits-only (partial) write must not grant the incumbent
        # hysteresis: it was published because the day went negative, and a
        # healthy challenger must be able to take over immediately.
        if incumbent_key and "preset" in df.columns and not prev_partial:
            inc_rows = df[df["preset"].astype(str) == incumbent_key]
            if not inc_rows.empty:
                inc_row = inc_rows.iloc[0]
                if str(inc_row.get("status", "")).upper() == "ACTIVE":
                    challenger = df.iloc[0]
                    if str(challenger.get("preset", "")) != incumbent_key:
                        try:
                            inc_score = float(inc_row.get("smoothed_score", 0) or 0)
                            chal_score = float(challenger.get("smoothed_score", 0) or 0)
                        except (TypeError, ValueError):
                            inc_score = chal_score = 0.0
                        if inc_score > 0 and chal_score <= inc_score * (1.0 + hysteresis_pct / 100.0):
                            _log.debug(
                                "[flow] winner hysteresis: keeping incumbent preset %s "
                                "(score %.2f vs challenger %s %.2f within %.1f%%)",
                                incumbent_key, inc_score,
                                challenger.get("preset"), chal_score, hysteresis_pct,
                            )
                            return inc_row

        # Net-negative gate: prefer candidates with all-time PF >= 1.0 or
        # non-negative total pnl when any exist. NaN pnl counts as unhealthy
        # (never treat missing data as proof of health).
        if "profit_factor" in df.columns and "total_pnl" in df.columns:
            def _pf(v):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return 0.0
            _pnl = pd.to_numeric(df["total_pnl"], errors="coerce").fillna(float("-inf"))
            healthy = df[(df["profit_factor"].apply(_pf) >= 1.0) | (_pnl >= 0)]
            if not healthy.empty:
                df = healthy
        return df.iloc[0]
    def _update_preset_winner_history(self, base_dir, winner_key, live_mode,
                                      winner_closed_trades: int = 0):
        """Increment a CSV-backed tally of how many scans each preset has been
        ranked #1 today. Returns a dict {preset_key: times_first}. In non-live
        mode the history is not updated (single-shot run) but any existing
        history is still loaded so that the comparison output remains
        consistent across runs in the same day.

        ``winner_closed_trades`` gates the tally: a #1 finish only counts when
        the winning preset has at least one closed trade, so all-zero
        tie-break wins (every preset with identical empty stats) never
        accumulate a fake stable winner.
        """
        today = self._date_str()
        hist_path = os.path.join(base_dir, f"preset_winner_history_{today}.csv")
        counts = {}
        if os.path.isfile(hist_path):
            try:
                hdf = pd.read_csv(hist_path, comment="#")
                counts = {str(k): int(v) for k, v in zip(hdf["preset"], hdf["times_first"])}
            except Exception:
                counts = {}
        if live_mode and winner_key is not None and winner_closed_trades >= 1:
            counts[str(winner_key)] = counts.get(str(winner_key), 0) + 1
            out = pd.DataFrame(
                [{"preset": k, "times_first": v} for k, v in counts.items()]
            ).sort_values("times_first", ascending=False).reset_index(drop=True)
            write_csv_with_metadata(hist_path, out)
        return counts
    def _get_stable_winner(self, base_dir: str) -> dict | None:
        """Return the stable winner and its cumulative #1 count.

        The stable winner is the preset with the MOST #1 finishes in the
        day's tally (preset_winner_history CSV), NOT the current score-ranked
        top row - otherwise the skip optimization oscillates: a newly
        score-ranked preset with 0 #1 finishes would disable the skip and
        force a full sweep. Falls back to the latest comparison top row when
        no tally exists yet.
        """
        import glob
        hist = os.path.join(base_dir, f"preset_winner_history_{self._date_str()}.csv")
        if os.path.isfile(hist):
            try:
                hdf = pd.read_csv(hist, comment="#")
                if not hdf.empty and "preset" in hdf.columns:
                    if "times_first" not in hdf.columns:
                        hdf["times_first"] = 0
                    hdf["times_first"] = pd.to_numeric(
                        hdf["times_first"], errors="coerce"
                    ).fillna(0)
                    best = hdf.sort_values("times_first", ascending=False).iloc[0]
                    times_first = int(best["times_first"])
                    if times_first >= 1:
                        return {
                            "preset": str(best.get("preset", "")),
                            "label": str(best.get("label", "")) if "label" in hdf.columns else "",
                            "times_first": times_first,
                        }
            except Exception:
                pass
        try:
            files = sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")), reverse=True)
            if files:
                df = pd.read_csv(files[0], comment="#")
                if not df.empty:
                    row = None
                    if "winner" in df.columns:
                        winner_row = df[df["winner"].eq(True)].head(1)
                        row = winner_row.iloc[0] if not winner_row.empty else None
                    if row is None:
                        row = df.iloc[0]
                    try:
                        times_first = int(float(row.get("times_first", 0)))
                    except (TypeError, ValueError):
                        times_first = 0
                    return {
                        "preset": str(row.get("preset", "")),
                        "label": str(row.get("label", "")),
                        "times_first": times_first,
                    }
        except Exception:
            pass
        return None
    def _get_runners_up(self, base_dir: str, exclude: str, count: int = 2) -> set:
        """Return the top runner-up preset keys from the latest comparison
        (or the winner tally when no comparison exists yet)."""
        import glob
        try:
            files = sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")), reverse=True)
            if files:
                df = pd.read_csv(files[0], comment="#")
            else:
                hist = os.path.join(base_dir, f"preset_winner_history_{self._date_str()}.csv")
                if not os.path.isfile(hist):
                    return set()
                df = pd.read_csv(hist, comment="#")
            if df.empty or "preset" not in df.columns:
                return set()
            if "status" in df.columns:
                # Runners-up must be executable: never let an OFF preset
                # occupy a run slot in the skip-optimized sweep.
                df = df[df["status"].astype(str).str.upper() != "OFF"]
                if df.empty:
                    return set()
            if "times_first" not in df.columns:
                df["times_first"] = 0
            df = df[df["preset"].astype(str) != exclude]
            df["times_first"] = pd.to_numeric(df["times_first"], errors="coerce").fillna(0)
            df = df.sort_values("times_first", ascending=False)
            return set(df["preset"].astype(str).head(count).tolist())
        except Exception:
            return set()
