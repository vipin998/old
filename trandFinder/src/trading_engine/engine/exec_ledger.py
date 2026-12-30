"""ExecLedgerMixin - the ledger carry-forward merge for execution state.

The file is a persistent ledger for the option bridge, not a fresh snapshot:
positions published as open earlier stay open until an explicit close shows
up, so trades never vanish between scans when the winner preset flips or
the re-simulation changes. Extracted verbatim from live_engine.py.

The merge also applies the phantom-close filter (A+B gates):

  A-gate  a fresh close whose logical trade was never published open is
          dropped (its entry must match a previously published open within
          one bar of drift, keyed by preset + direction + entry_time and
          tolerating a re-picked timeframe).
  B-gate  even a previously-published open is phantom when it entered
          before the preset first became tradeable (OFF/OBSERVE at 0x).

Both gates and every other ledger transition emit a structured ledger event
(see ledger_events.py).
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime

from .ledger_events import ledger_event

_log = logging.getLogger(__name__)


class ExecLedgerMixin:
    # ------------------------------------------------------------------
    # keys / parsing helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _pos_key(p):
        return f"{p.get('entry_time', '')}|{p.get('entry_price', '')}"

    @staticmethod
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
        return ExecLedgerMixin._pos_key(p)  # legacy positions without preset/tf info

    @staticmethod
    def _parse_entry_time(value):
        """Parse a naive entry timestamp ('YYYY-MM-DD HH:MM:SS[+HH:MM]')."""
        s = str(value or "").strip()
        if not s:
            return None
        s = s.split("+")[0].strip()
        try:
            return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                return datetime.fromisoformat(s)
            except ValueError:
                return None

    @staticmethod
    def _tf_minutes(tf):
        m = re.match(
            r"\s*(\d+(?:\.\d+)?)\s*(?:min|m)?\b", str(tf or "").strip(), re.I
        )
        return float(m.group(1)) if m else 5.0

    def _load_tradeable_since(self, state_dir):
        """Map of preset -> first-tradeable datetime for the session.

        When unknown (no per-preset tradeable-since record) the B-gate
        cannot drop anything, so an empty map keeps every close.
        """
        return {}

    # ------------------------------------------------------------------
    # phantom-close filter (A+B gates)
    # ------------------------------------------------------------------
    @staticmethod
    def _matches_published_open(close, prev_open):
        """A-gate match: the close's logical trade was published open.

        Match key: preset + direction + entry_time within one bar of drift
        (bar size = the larger of the two timeframes, so a re-simulation
        that moved the entry one bar or re-picked the timeframe still
        matches the published open).
        """
        cpreset = str(close.get("preset") or "")
        cdir = str(close.get("direction") or "").upper()
        centry = ExecLedgerMixin._parse_entry_time(close.get("entry_time"))
        if centry is None:
            return True  # unparseable entry: fail open (keep)
        window_min = ExecLedgerMixin._tf_minutes(close.get("best_tf"))
        for o in prev_open or []:
            if not isinstance(o, dict):
                continue
            if str(o.get("preset") or "") != cpreset:
                continue
            if str(o.get("direction") or "").upper() != cdir:
                continue
            oentry = ExecLedgerMixin._parse_entry_time(o.get("entry_time"))
            if oentry is None:
                continue
            window = max(window_min, ExecLedgerMixin._tf_minutes(o.get("best_tf")))
            if abs((centry - oentry).total_seconds()) <= window * 60.0:
                return True
        return False

    @staticmethod
    def _pre_tradeable_gate(pos, tradeable_since):
        """B-gate: 'pre_tradeable_entry' when the trade entered before the
        preset first became tradeable, else None (keep)."""
        if not tradeable_since:
            return None
        preset = str(pos.get("preset") or "")
        since = tradeable_since.get(preset)
        if since is None:
            return None
        entry = ExecLedgerMixin._parse_entry_time(pos.get("entry_time"))
        if entry is None:
            return None
        try:
            if entry < since:
                return "pre_tradeable_entry"
        except TypeError:
            pass
        return None

    def _phantom_event_once(self, gate, pos, cid):
        """Emit PHANTOM_CLOSE_DETECTED once per distinct fact per session."""
        seen = self.__dict__.setdefault("_phantom_close_events", set())
        key = f"{gate}|{cid}"
        if key in seen:
            return
        seen.add(key)
        ledger_event(
            "PHANTOM_CLOSE_DETECTED",
            gate=gate,
            trade_id=cid,
            preset=str(pos.get("preset") or ""),
            direction=str(pos.get("direction") or ""),
            entry_time=str(pos.get("entry_time") or ""),
            best_tf=str(pos.get("best_tf") or ""),
        )

    def _drop_phantom_closes(self, state, prev_open, tradeable_since,
                             apply_a=True):
        """Drop phantom closes from the fresh state in place.

        A-gate (``apply_a=True``): a close whose trade was never published
        open is phantom (gate ``never_published_open``). On the first write
        of the day there is no previous ledger, so only the B-gate runs.
        B-gate: a close that entered before its preset first became
        tradeable is phantom (gate ``pre_tradeable_entry``).
        """
        closes = [c for c in (state.get("closed_positions") or [])
                  if isinstance(c, dict)]
        kept = []
        for c in closes:
            cid = str(c.get("trade_id") or "") or self._pos_key(c)
            gate = None
            if apply_a and not self._matches_published_open(c, prev_open):
                gate = "never_published_open"
            if gate is None:
                gate = self._pre_tradeable_gate(c, tradeable_since)
            if gate:
                self._phantom_event_once(gate, c, cid)
            else:
                kept.append(c)
        state["closed_positions"] = kept

    # ------------------------------------------------------------------
    # published-signal gate
    # ------------------------------------------------------------------
    def _filter_signals_by_tradeable(self, state, tradeable_since):
        """Drop published signals that entered before their preset first
        became tradeable (the bridge could not have executed them)."""
        signals = state.get("executed_signals")
        if not signals or not tradeable_since:
            return
        kept = []
        for s in list(signals):
            if not isinstance(s, dict):
                continue
            tid = str(s.get("trade_id") or "")
            parts = tid.split("|") if tid else []
            preset = str(s.get("preset") or "")
            if not preset and len(parts) >= 2:
                preset = parts[1]
            since = tradeable_since.get(preset)
            if since is None:
                kept.append(s)
                continue
            entry = self._parse_entry_time(
                parts[0] if parts else s.get("key")
            )
            if entry is None:
                kept.append(s)
                continue
            try:
                stale = entry < since
            except TypeError:
                stale = False
            if stale:
                ledger_event(
                    "SIGNAL_STALE",
                    trade_id=tid or None,
                    preset=preset,
                    direction=str(s.get("direction") or ""),
                    datetime=str(s.get("key") or (parts[0] if parts else "")),
                    reason="pre_tradeable_entry",
                )
            else:
                kept.append(s)
        state["executed_signals"] = kept

    # ------------------------------------------------------------------
    # summary
    # ------------------------------------------------------------------
    @staticmethod
    def _recompute_ledger_summary(state):
        """Recompute realized_pnl / win_count / loss_count / order_count
        over the merged ledger."""
        realized = 0.0
        wins = 0
        losses = 0
        for c in state.get("closed_positions") or []:
            try:
                rp = float(c.get("realized_pnl"))
            except (TypeError, ValueError):
                rp = 0.0
            realized += rp
            if rp > 0:
                wins += 1
            else:
                losses += 1
        state["realized_pnl"] = round(realized, 2)
        state["win_count"] = wins
        state["loss_count"] = losses
        state["order_count"] = (
            len(state.get("closed_positions") or [])
            + len(state.get("open_positions") or [])
        )

    # ------------------------------------------------------------------
    # merge
    # ------------------------------------------------------------------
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

        tradeable_since = {}
        try:
            tradeable_since = self._load_tradeable_since(state_dir or out_dir) or {}
        except Exception:
            tradeable_since = {}

        has_prev = isinstance(prev, dict)
        prev_open = (
            [p for p in (prev.get("open_positions") or []) if isinstance(p, dict)]
            if has_prev else []
        )
        prev_closed = (
            [c for c in (prev.get("closed_positions") or []) if isinstance(c, dict)]
            if has_prev else []
        )

        # Promotion visibility: log when the winning preset changed since
        # the previous write. The file IS rewritten on promotion (it is a
        # persistent ledger for the option bridge) - open positions from
        # the previous winner are carried forward below and never lost.
        if has_prev:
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
                ledger_event(
                    "PRESET_PROMOTED",
                    from_preset=prev_preset,
                    to_preset=new_preset,
                    carried_open=len(prev_open),
                    closed_history=len(prev_closed),
                )

        if has_prev:
            # Price-drift normalization: fresh positions that represent the
            # same logical trade as an already-published position keep the
            # ORIGINAL entry price. The option bridge identities positions by
            # entry_time|entry_price, so this is what makes closes match and
            # stops the bridge from re-entering the same trade at a drifted
            # price (the duplicate-entry override problem).
            prev_open_by_trade = {}
            for p in prev_open:
                prev_open_by_trade.setdefault(self._trade_id(p), p)
            prev_closed_by_trade = {}
            for c in prev_closed:
                prev_closed_by_trade.setdefault(self._trade_id(c), c)
            for pos_list in (state["open_positions"], state["closed_positions"]):
                for p in pos_list:
                    ref = prev_open_by_trade.get(self._trade_id(p))
                    if ref is None:
                        ref = prev_closed_by_trade.get(self._trade_id(p))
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

        # Phantom-close filter: a fresh close is only booked when its
        # logical trade was published open (A-gate) and entered after the
        # preset first became tradeable (B-gate). On the first write of the
        # day there is no previous ledger, so only the B-gate runs.
        self._drop_phantom_closes(
            state, prev_open, tradeable_since, apply_a=has_prev
        )

        if has_prev:
            closed_keys = {self._pos_key(c) for c in state["closed_positions"]}
            open_keys = {self._pos_key(p) for p in state["open_positions"]}
            # Heal pre-drift-fix duplicates: a position still listed as open
            # whose logical trade already appears closed (under a drifted
            # price) is stale - drop it so the bridge can phantom-retire it.
            closed_trade_ids = {self._trade_id(c) for c in prev_closed}
            carried = [p for p in prev_open
                       if self._pos_key(p) not in closed_keys
                       and self._pos_key(p) not in open_keys
                       and self._trade_id(p) not in closed_trade_ids]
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
                    "trade_id": self._trade_id(p),
                    "exit_price": close_info["exit_price"],
                    "exit_time": close_info["exit_time"],
                    "exit_reason": close_info["exit_reason"],
                    "realized_pnl": close_info["realized_pnl"],
                })
                ledger_event(
                    "POSITION_RECONCILED",
                    kind="carried_close",
                    trade_id=self._trade_id(p),
                    preset=str(p.get("preset", "") or ""),
                    entry_time=str(p.get("entry_time", "") or ""),
                    best_tf=str(p.get("best_tf", "") or ""),
                )
                _log.debug(
                    "[flow] exec-state: carried close | key=%s exit=%s reason=%s pnl=%s",
                    self._pos_key(p),
                    close_info["exit_time"],
                    close_info["exit_reason"],
                    close_info["realized_pnl"],
                )
                print(
                    f"  [EXEC STATE] Winner flip: closed carried position "
                    f"{self._pos_key(p)} [{p.get('label')} {p.get('best_tf')}] "
                    f"by its own rules -> exit={close_info['exit_time']} "
                    f"reason={close_info['exit_reason']} "
                    f"pnl={close_info['realized_pnl']}"
                )
            carried = still_open

            for p in carried:
                ledger_event(
                    "POSITION_CARRIED",
                    trade_id=self._trade_id(p),
                    preset=str(p.get("preset", "") or ""),
                    entry_time=str(p.get("entry_time", "") or ""),
                    best_tf=str(p.get("best_tf", "") or ""),
                    direction=str(p.get("direction", "") or ""),
                )
            state["open_positions"] = carried + state["open_positions"]

            seen_closed = {self._pos_key(c) for c in state["closed_positions"]}
            state["closed_positions"] += [
                c for c in prev_closed if self._pos_key(c) not in seen_closed
            ]

        # Published-signal gate: signals that entered before the preset
        # first became tradeable never reached the bridge.
        self._filter_signals_by_tradeable(state, tradeable_since)

        # Recompute the summary over the merged ledger
        self._recompute_ledger_summary(state)
