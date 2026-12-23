"""ExecStateHelpersMixin - extracted from live_engine.py (verbatim methods)."""

from __future__ import annotations

from datetime import datetime
import glob
import hashlib
import json
import logging
import os
import pandas as pd

_log = logging.getLogger(__name__)


class ExecStateHelpersMixin:
    def _load_previous_state(self, state_path):
        """Load the previous execution-state JSON (or None)."""
        import json as _json

        if not os.path.isfile(state_path):
            return None
        try:
            with open(state_path, encoding="utf-8") as f:
                prev = _json.load(f)
            return prev if isinstance(prev, dict) else None
        except Exception:
            return None

    def _archive_execution_state(self, state, state_path):
        """Keep a timestamped history copy when the state actually changed.

        Archives live OUTSIDE the session tree
        (``exports/execution_state_history``) so the bridge's recursive file
        watcher never fires on them. Byte-identical rewrites (same winner and
        positions, sub-cent pnl drift) are skipped, so the archive directory
        is a true change log of the execution ledger.
        """
        import hashlib
        import json as _json

        # Archiving is best-effort: a full disk or permission problem must
        # NEVER break the primary state write (which already succeeded).
        try:
            archive_dir = os.path.join("exports", "execution_state_history")
            os.makedirs(archive_dir, exist_ok=True)
            # Exclude the per-write volatile fields: they change every scan and
            # would defeat the dedup (archiving ~400 near-identical files a day).
            # They still live in the MAIN state file; archives hold the
            # meaningful ledger state only.
            dedup_state = {
                k: v for k, v in state.items()
                if k not in ("last_written_at", "write_count")
            }
            payload = _json.dumps(dedup_state, indent=2, default=str)
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            prefix = os.path.basename(state_path) + "_"
            try:
                candidates = sorted(
                    name for name in os.listdir(archive_dir)
                    if name.startswith(prefix) and name.endswith(".json")
                )
                if candidates:
                    latest_path = os.path.join(archive_dir, candidates[-1])
                    with open(latest_path, encoding="utf-8") as f:
                        if hashlib.sha256(f.read().encode("utf-8")).hexdigest() == digest:
                            return latest_path  # unchanged since the last archive
            except OSError:
                pass

            base = os.path.basename(state_path)
            stamp = self._now().strftime("%H%M%S")
            archive_path = os.path.join(archive_dir, f"{base}_{stamp}.json")
            n = 1
            while os.path.exists(archive_path):
                archive_path = os.path.join(archive_dir, f"{base}_{stamp}_{n}.json")
                n += 1
            tmp_archive = archive_path + ".tmp"
            with open(tmp_archive, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_archive, archive_path)
            _log.debug("[flow] exec-state: archived %s", archive_path)
            return archive_path
        except Exception as e:
            _log.debug("[flow] exec-state: archive skipped (%s)", e)
            return None
    def _resolve_carried_close(self, session_dir, pos):
        """Check a carried-open position against its own preset/timeframe
        trades CSV (latest available iteration) and return the close info
        when that sim has now closed the trade, else None.

        The per-preset trades CSVs are produced by the same backtest engine
        that applies the configured exit rules (max_target_template multi-TP
        levels, dynamic targets, trailing/breakeven), so a close taken from
        here is exactly the exit the position's own rules dictate.
        """
        if not session_dir or not os.path.isdir(session_dir):
            return None
        preset = str(pos.get("preset") or "").strip()
        tf = str(pos.get("best_tf") or "").strip()
        entry_time = str(pos.get("entry_time") or "").strip()
        direction = str(pos.get("direction") or "").strip().upper()
        if not (preset and tf and entry_time):
            return None
        try:
            entry_price = float(pos.get("entry_price"))
        except (TypeError, ValueError):
            return None

        # Newest-first scan of every per-iteration preset dir for this
        # preset key. Later run dirs sort higher (run_HHMMSS[_N]).
        pattern = os.path.join(session_dir, "run_*", f"live_*preset{preset}_*")
        for d in sorted(glob.glob(pattern), reverse=True):
            path = os.path.join(d, f"trades_{tf}.csv")
            if not os.path.isfile(path):
                continue
            try:
                tdf = pd.read_csv(path, comment="#")
            except Exception:
                continue
            if tdf.empty:
                continue
            row = None
            for _, t in tdf.iterrows():
                if str(t.get("entry_time") or "").strip() != entry_time:
                    continue
                ttype = str(t.get("trade_type") or "").strip().upper()
                if direction and ttype and ttype != direction:
                    continue
                try:
                    ep = float(t.get("entry_price"))
                except (TypeError, ValueError):
                    continue
                # Generous tolerance: the sim's fill price drifts by a few
                # points between scans when a trade entered on a forming bar
                # (provisional close -> finalized close).
                if abs(ep - entry_price) > 2.0:
                    continue
                row = t
                break
            if row is None:
                # The trade is no longer simulated by this preset/tf (the
                # signal re-evaluated away). Without its own rules there is
                # nothing to close on - keep it open (EOD square-off).
                return None
            exit_time = str(row.get("exit_time") or "").strip()
            if not exit_time or exit_time.lower() in ("nan", "none", "nat"):
                return None  # still open in its own sim - carry forward
            pnl = row.get("pnl")
            try:
                realized = round(float(pnl), 2) if pd.notna(pnl) else 0.0
            except (TypeError, ValueError):
                realized = 0.0
            exit_price = row.get("exit_price")
            try:
                exit_price = float(exit_price) if pd.notna(exit_price) else None
            except (TypeError, ValueError):
                exit_price = None
            return {
                "exit_price": exit_price,
                "exit_time": exit_time,
                "exit_reason": str(row.get("reason") or "Preset rules"),
                "realized_pnl": realized,
            }
        return None
    def _ledger_open_presets(self, state_dir):
        """Preset keys that currently have open positions in the session's
        execution_state ledger. Used to keep those presets running when the
        stable-winner skip optimization would otherwise freeze their CSVs."""
        if not state_dir or not os.path.isdir(state_dir):
            return set()
        found = set()
        for sp in sorted(glob.glob(os.path.join(state_dir, "execution_state_*.json"))):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            for p in data.get("open_positions") or []:
                key = str(p.get("preset") or "").strip()
                if key:
                    found.add(key)
        return found
    def _execution_state_date(self, config):
        raw = str(getattr(config, "end_date", "") or "").strip()
        try:
            return datetime.fromisoformat(raw).date()
        except ValueError:
            return self._today()
    def _single_execution_winner(self, export_dir, best, config):
        """Normalize a TimeframeOptimizer.best() row into execution-state shape."""
        best = best or {}
        return {
            "export_dir": export_dir,
            "best_tf": str(best.get("timeframe", "") or ""),
            "smoothed_score": self._safe_float(best.get("smoothed_score", 0), 0.0),
            "profit_factor": self._safe_float(best.get("profit_factor", 0), 0.0),
            "total_pnl": self._safe_float(best.get("total_pnl", 0), 0.0),
            "preset": str(getattr(config, "preset_key", "") or ""),
            "label": str(getattr(config, "preset_label", "") or ""),
        }
