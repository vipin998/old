"""StatePopulationMixin - trades/signals CSV readers for exec state.

Populates `open_positions` / `closed_positions` / `executed_signals`
from the winner preset's per-timeframe CSVs. Extracted verbatim from
exec_state.py / live_engine.py.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime

import pandas as pd

_log = logging.getLogger(__name__)


class StatePopulationMixin:
    @staticmethod
    def _csv_str(val):
        s = str(val) if pd.notna(val) else ""
        return "" if s.lower() in ("nan", "nat", "none") else s
    def _state_from_trades(self, state, winner, export_dir, best_tf,
                           allow_long, allow_short, open_age_cutoff):
        # Read winner's trades CSV
        trades_path = os.path.join(export_dir, f"trades_{best_tf}.csv")
        if not os.path.isfile(trades_path):
            return
        try:
            tdf = pd.read_csv(trades_path, comment="#")
            if tdf.empty:
                return
            trade_count = 0
            for _, t in tdf.iterrows():
                direction = self._csv_str(t.get("trade_type")).upper()
                if direction == "BUY" and not allow_long:
                    continue
                if direction == "SELL" and not allow_short:
                    continue

                entry_price = float(t.get("entry_price", 0))
                pnl = t.get("pnl")
                realized = round(float(pnl), 2) if pd.notna(pnl) else 0.0
                exit_time = self._csv_str(t.get("exit_time"))
                exit_price = float(t.get("exit_price", 0)) if pd.notna(t.get("exit_price")) else None

                is_open = not exit_time or exit_time.strip() == ""

                label = str(winner.get("label", ""))
                best_tf = str(winner.get("best_tf", ""))

                _log.debug(
                    "[flow] exec-state: trade row | dir=%s entry=%.2f entry_time=%s exit_time=%s pnl=%s",
                    direction, entry_price,
                    self._csv_str(t.get("entry_time")),
                    exit_time or "-",
                    f"{realized:.2f}",
                )

                pos = {
                    "direction": direction,
                    "quantity": int(t.get("quantity", 1)),
                    "entry_price": entry_price,
                    "entry_time": self._csv_str(t.get("entry_time")),
                    "pattern": self._csv_str(t.get("pattern")),
                    "label": label,
                    "best_tf": best_tf,
                    "preset": str(winner.get("preset", "")),
                    "export_dir": export_dir,
                }

                if is_open:
                    if open_age_cutoff is not None:
                        # entry_time is IST; compare naive against the
                        # naive wall-clock cutoff.
                        ts_str = str(t.get("entry_time") or "").strip().split("+")[0]
                        try:
                            entry_ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                        except ValueError:
                            entry_ts = None
                        if entry_ts is not None and entry_ts < open_age_cutoff:
                            _log.debug(
                                "[flow] exec-state: open skipped (stale) | dir=%s entry_ts=%s cutoff=%s",
                                direction, entry_ts, open_age_cutoff,
                            )
                            print(
                                f"  [EXEC STATE] Skipping stale open "
                                f"{entry_ts} [{label} {best_tf}] - older "
                                f"than the live publish window"
                            )
                            continue
                    pos["stop_loss"] = None
                    pos["target"] = None
                    pos["unrealized_pnl"] = realized
                    pos["created_at"] = self._csv_str(t.get("entry_time"))
                    state["open_positions"].append(pos)
                    _log.debug(
                        "[flow] exec-state: open position | dir=%s entry=%.2f entry_time=%s pattern=%s [%s %s]",
                        direction, entry_price,
                        self._csv_str(t.get("entry_time")),
                        self._csv_str(t.get("pattern")),
                        label, best_tf,
                    )
                else:
                    pos["exit_price"] = exit_price
                    pos["exit_time"] = exit_time
                    pos["exit_reason"] = self._csv_str(t.get("reason"))
                    pos["realized_pnl"] = realized
                    pos["best_tf"] = best_tf
                    pos["preset"] = str(winner.get("preset", ""))
                    pos["export_dir"] = export_dir
                    state["closed_positions"].append(pos)

                    if realized > 0:
                        state["win_count"] += 1
                    else:
                        state["loss_count"] += 1
                    state["realized_pnl"] += realized

                    _log.debug(
                        "[flow] exec-state: closed position | dir=%s entry=%.2f exit=%s reason=%s pnl=%.2f [%s %s]",
                        direction, entry_price,
                        f"{exit_price:.2f}" if exit_price is not None else "-",
                        self._csv_str(t.get("reason")) or "-",
                        realized,
                        label, best_tf,
                    )

                trade_count += 1

            state["order_count"] = trade_count
        except Exception as e:
            print(f"  [EXEC STATE] Error reading trades: {e}")
    def _state_from_signals(self, state, winner, export_dir, best_tf,
                            allow_long, allow_short, open_age_cutoff):
        # Populate executed_signals from winner's signals CSV
        sig_path = os.path.join(export_dir, f"signals_{best_tf}.csv")
        if not os.path.isfile(sig_path):
            return
        try:
            sdf = pd.read_csv(sig_path, comment="#")
            if sdf.empty or "signal" not in sdf.columns:
                return
            sig_rows = sdf[sdf["signal"].astype(int) != 0]
            for _, row in sig_rows.iterrows():
                dt = self._csv_str(row.get("datetime"))
                # Same live publish window as open positions: signals
                # fired long ago must not keep appearing in the file.
                if open_age_cutoff is not None:
                    try:
                        sig_ts = datetime.strptime(
                            dt.strip().split("+")[0], "%Y-%m-%d %H:%M:%S"
                        )
                    except ValueError:
                        sig_ts = None
                    if sig_ts is not None and sig_ts < open_age_cutoff:
                        _log.debug(
                            "[flow] exec-state: signal skipped (stale) | dt=%s cutoff=%s",
                            dt, open_age_cutoff,
                        )
                        continue
                sig = int(row.get("signal", 0))
                if sig > 0 and not allow_long:
                    _log.debug(
                        "[flow] exec-state: signal skipped (side) | sig=%d allow_long=%s",
                        sig, allow_long,
                    )
                    continue
                if sig < 0 and not allow_short:
                    _log.debug(
                        "[flow] exec-state: signal skipped (side) | sig=%d allow_short=%s",
                        sig, allow_short,
                    )
                    continue
                ep = row.get("entry_price", 0)
                entry_price = float(ep) if pd.notna(ep) else 0.0
                key = f"{dt}|{sig}|{entry_price}"
                state["executed_signals"].append({
                    "key": key,
                    **state["signal_info"],
                })
                _log.debug(
                    "[flow] exec-state: executed signal | dt=%s sig=%d entry=%.2f",
                    dt, sig, entry_price,
                )
        except Exception as e:
            print(f"  [EXEC STATE] Error reading signals: {e}")
