"""ExecLedgerMixin - the ledger carry-forward merge for execution state.

The file is a persistent ledger for the option bridge, not a fresh snapshot:
positions published as open earlier stay open until an explicit close shows
up, so trades never vanish between scans when the winner preset flips or
the re-simulation changes. Extracted verbatim from live_engine.py.
"""

from __future__ import annotations

import json
import logging
import os

import pandas as pd

_log = logging.getLogger(__name__)


class ExecLedgerMixin:
    def _merge_ledger(self, state, winner, state_path, state_dir, out_dir):
        """Merge the fresh winner state into the persistent ledger."""
        prev = self._load_previous_state(state_path)
        prev_history = (
            [h for h in (prev.get("promotion_history") or []) if isinstance(h, dict)]
            if prev else []
        )
        state["promotion_history"] = list(prev_history)
        state["write_count"] = self._safe_int(prev.get("write_count", 0)) + 1 if prev else 1
        state["last_written_at"] = self._now().strftime("%Y-%m-%dT%H:%M:%S%z")
        if not isinstance(prev, dict):
            return

        prev_open = [p for p in (prev.get("open_positions") or []) if isinstance(p, dict)]
        prev_closed = [c for c in (prev.get("closed_positions") or []) if isinstance(c, dict)]

        # Promotion visibility: log when the winning preset changed since
        # the previous write. The file IS rewritten on promotion (it is a
        # persistent ledger for the option bridge) - open positions from
        # the previous winner are carried forward below and never lost.
        prev_preset = str((prev.get("signal_info") or {}).get("preset", "") or "")
        new_preset = str(winner.get("preset", "") or "")
        if prev_preset and new_preset and prev_preset != new_preset:
            _log.debug(
                "[flow] exec-state: preset promotion | prev=%s -> new=%s "
                "(rewriting ledger; carried open=%d, closed history=%d)",
                prev_preset, new_preset,
                len(prev_open), len(prev_closed),
            )
            print(
                f"  [EXEC STATE] Winner changed: preset {prev_preset} -> "
                f"{new_preset} - rewriting {os.path.basename(state_path)} "
                f"(carrying {len(prev_open)} open, keeping "
                f"{len(prev_closed)} closed)"
            )
            state["promotion_history"].append({
                "from_preset": prev_preset,
                "from_label": str((prev.get("signal_info") or {}).get("label", "") or ""),
                "to_preset": new_preset,
                "to_label": str(winner.get("label", "") or ""),
                "at": self._now().strftime("%Y-%m-%dT%H:%M:%S%z"),
                "carried_open": len(prev_open),
                "closed_history": len(prev_closed),
                "reason": str(winner.get("status_reason", "") or "stability_rank"),
            })
            if len(state["promotion_history"]) > 100:
                state["promotion_history"] = state["promotion_history"][-100:]

        def _pos_key(p):
            return f"{p.get('entry_time', '')}|{p.get('entry_price', '')}"

        def _trade_id(p):
            """Logical trade identity that tolerates the small entry-price
            drift between re-simulations (a trade entered on a forming bar
            gets a provisional fill price that shifts once the bar
            finalizes). Same entry_time + preset + best_tf + direction =
            same trade, regardless of the exact price."""
            preset = str(p.get("preset") or "").strip()
            tf = str(p.get("best_tf") or "").strip()
            direction = str(p.get("direction") or "").strip()
            if preset and tf and direction:
                return f"{p.get('entry_time', '')}|{preset}|{tf}|{direction}"
            return _pos_key(p)  # legacy positions without preset/tf info

        prev_open_by_trade = {}
        for p in prev_open:
            prev_open_by_trade.setdefault(_trade_id(p), p)
        prev_closed_by_trade = {}
        for c in prev_closed:
            prev_closed_by_trade.setdefault(_trade_id(c), c)

        # Price-drift normalization: fresh positions that represent the
        # same logical trade as an already-published position keep the
        # ORIGINAL entry price. The option bridge identities positions by
        # entry_time|entry_price, so this is what makes closes match and
        # stops the bridge from re-entering the same trade at a drifted
        # price (the duplicate-entry override problem).
        for pos_list in (state["open_positions"], state["closed_positions"]):
            for p in pos_list:
                ref = prev_open_by_trade.get(_trade_id(p))
                if ref is None:
                    ref = prev_closed_by_trade.get(_trade_id(p))
                if ref is None:
                    continue
                try:
                    drifted = abs(
                        float(p.get("entry_price", 0) or 0)
                        - float(ref.get("entry_price", 0) or 0)
                    ) >= 0.01
                except (TypeError, ValueError):
                    drifted = False
                if drifted:
                    p["entry_price"] = ref.get("entry_price")

        closed_keys = {_pos_key(c) for c in state["closed_positions"]}
        open_keys = {_pos_key(p) for p in state["open_positions"]}
        # Heal pre-drift-fix duplicates: a position still listed as open
        # whose logical trade already appears closed (under a drifted
        # price) is stale - drop it so the bridge can phantom-retire it.
        closed_trade_ids = {_trade_id(c) for c in prev_closed}
        carried = [p for p in prev_open
                   if _pos_key(p) not in closed_keys
                   and _pos_key(p) not in open_keys
                   and _trade_id(p) not in closed_trade_ids]
        if carried:
            _log.debug(
                "[flow] exec-state: carrying %d open position(s) forward from previous write",
                len(carried),
            )

        # Winner-flip close resolution: when the stability engine promotes
        # a different preset/timeframe, positions carried over from the
        # previous winner must be closed by THEIR OWN rules (the same
        # max_target_template multi-TP / SL logic their preset sim used),
        # not left orphaned until EOD. Each carried position is checked
        # against its own preset's latest trades CSV; if that sim has now
        # closed the trade, the close is applied here and the new winner's
        # open positions simply continue the flow.
        still_open = []
        for p in carried:
            close_info = self._resolve_carried_close(
                state_dir or out_dir, p)
            if close_info is None:
                still_open.append(p)
                continue
            state["closed_positions"].append({
                "direction": p.get("direction", ""),
                "quantity": p.get("quantity", 1),
                "entry_price": p.get("entry_price"),
                "entry_time": p.get("entry_time", ""),
                "pattern": p.get("pattern", ""),
                "label": p.get("label", ""),
                "best_tf": p.get("best_tf", ""),
                "preset": p.get("preset", ""),
                "export_dir": p.get("export_dir", ""),
                "exit_price": close_info["exit_price"],
                "exit_time": close_info["exit_time"],
                "exit_reason": close_info["exit_reason"],
                "realized_pnl": close_info["realized_pnl"],
            })
            _log.debug(
                "[flow] exec-state: carried close | key=%s exit=%s reason=%s pnl=%s",
                _pos_key(p),
                close_info["exit_time"],
                close_info["exit_reason"],
                close_info["realized_pnl"],
            )
            print(
                f"  [EXEC STATE] Winner flip: closed carried position "
                f"{_pos_key(p)} [{p.get('label')} {p.get('best_tf')}] "
                f"by its own rules -> exit={close_info['exit_time']} "
                f"reason={close_info['exit_reason']} "
                f"pnl={close_info['realized_pnl']}"
            )
        carried = still_open

        state["open_positions"] = carried + state["open_positions"]

        seen_closed = {_pos_key(c) for c in state["closed_positions"]}
        state["closed_positions"] += [
            c for c in prev_closed if _pos_key(c) not in seen_closed
        ]

        # Recompute the summary over the merged ledger
        state["realized_pnl"] = 0.0
        state["win_count"] = 0
        state["loss_count"] = 0
        for c in state["closed_positions"]:
            try:
                rp = float(c.get("realized_pnl"))
            except (TypeError, ValueError):
                rp = 0.0
            state["realized_pnl"] += rp
            if rp > 0:
                state["win_count"] += 1
            else:
                state["loss_count"] += 1
        state["order_count"] = len(state["closed_positions"]) + len(state["open_positions"])
