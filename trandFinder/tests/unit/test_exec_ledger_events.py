"""Regression tests for the execution-ledger events and consistency fixes.

Covers (TASK 7): preset promotion, position carry-forward, phantom close,
stale signal rejection, duplicate-order prevention, application restart, and
the structured ledger events (TASK 8): PRESET_PROMOTED, POSITION_CARRIED,
POSITION_RECONCILED, PHANTOM_CLOSE_DETECTED, SIGNAL_STALE, STATE_MISMATCH.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd
import pytest

from trading_engine.engine.exec_ledger import ExecLedgerMixin
from trading_engine.engine.exec_state import ExecStateMixin
from trading_engine.engine.exec_state_helpers import ExecStateHelpersMixin
from trading_engine.engine.state_population import StatePopulationMixin

NOW = datetime(2026, 12, 24, 12, 40, 0)


def _open(preset="33", tf="10min", direction="SELL",
          entry="2026-12-24 11:00:00", price=25290.45) -> dict:
    return {
        "direction": direction,
        "quantity": 1,
        "entry_price": price,
        "entry_time": entry,
        "pattern": "Trend Resumption",
        "label": "Trend Runner",
        "best_tf": tf,
        "preset": preset,
        "export_dir": f"C:/x/replay/run_{entry[:10].replace('-', '')}_all_presets/"
                      f"live_20261224_preset{preset}_X",
        "stop_loss": None,
        "target": None,
        "unrealized_pnl": 0.0,
        "created_at": entry,
    }


def _close(preset="33", tf="10min", direction="SELL",
           entry="2026-12-24 11:00:00", price=25290.45, pnl=15.0) -> dict:
    p = _open(preset, tf, direction, entry, price)
    p.update({
        "exit_price": price - 10.0,
        "exit_time": "2026-12-24 11:20:00",
        "exit_reason": "tp",
        "realized_pnl": pnl,
    })
    return p


class _Ledger(ExecLedgerMixin, ExecStateHelpersMixin):
    def __init__(self, prev=None, carried_close=None, tradeable_since=None,
                 now=None):
        self._prev = prev
        self._carried_close = carried_close or {}
        self._tradeable_since = tradeable_since or {}
        self._now_ts = now or NOW

    def _load_previous_state(self, path):
        return self._prev

    def _now(self):
        return self._now_ts

    def _today(self):
        return self._now_ts.date()

    @staticmethod
    def _safe_int(v, d=0):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return d

    def _resolve_carried_close(self, session_dir, pos):
        return self._carried_close.get(pos.get("entry_time"))

    def _load_tradeable_since(self, state_dir):
        return self._tradeable_since


def _ledger_events(caplog):
    out = []
    for record in caplog.records:
        if "[ledger-event]" not in record.getMessage():
            continue
        try:
            out.append(json.loads(record.getMessage().split("[ledger-event] ",
                                                            1)[1]))
        except (ValueError, IndexError):
            continue
    return out


# ---------------------------------------------------------------------------
# promotion + carry-forward
# ---------------------------------------------------------------------------
def test_preset_promotion_event_and_history(caplog):
    prev = {
        "signal_info": {"preset": "33", "label": "Trend Runner"},
        "open_positions": [_open(), _open(entry="2026-12-24 11:50:00",
                                          price=25329.6)],
        "closed_positions": [],
        "promotion_history": [{"from_preset": "1", "to_preset": "33"}],
        "write_count": 5,
    }
    winner = {"preset": "32", "label": "Trend Ignition",
              "status_reason": "historical_edge_early_sample"}
    state = {"open_positions": [], "closed_positions": [],
             "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
             "order_count": 0}
    with caplog.at_level(logging.INFO):
        _Ledger(prev=prev)._merge_ledger(state, winner, "x.json", None, None)
    events = _ledger_events(caplog)
    promoted = [e for e in events if e["event"] == "PRESET_PROMOTED"]
    assert len(promoted) == 1
    assert promoted[0]["from_preset"] == "33"
    assert promoted[0]["to_preset"] == "32"
    assert promoted[0]["carried_open"] == 2
    assert state["promotion_history"][-1]["to_preset"] == "32"
    assert state["write_count"] == 6


def test_position_carried_keeps_original_ownership(caplog):
    prev = {
        "signal_info": {"preset": "33", "label": "Trend Runner"},
        "open_positions": [_open()],
        "closed_positions": [],
    }
    winner = {"preset": "32", "label": "Trend Ignition",
              "status_reason": "x"}
    state = {"open_positions": [], "closed_positions": [],
             "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
             "order_count": 0}
    with caplog.at_level(logging.INFO):
        _Ledger(prev=prev)._merge_ledger(state, winner, "x.json", None, None)
    carried = [e for e in _ledger_events(caplog)
               if e["event"] == "POSITION_CARRIED"]
    assert len(carried) == 1
    assert carried[0]["preset"] == "33"
    assert len(state["open_positions"]) == 1
    pos = state["open_positions"][0]
    # Ownership and risk config stay with the original strategy.
    assert pos["preset"] == "33"
    assert pos["label"] == "Trend Runner"
    assert pos["export_dir"].startswith("C:/x/replay/run_20261224")
    assert pos["direction"] == "SELL" and pos["quantity"] == 1


def test_carried_close_by_own_rules_is_reconciled(caplog, tmp_path):
    close_info = {"exit_price": 25280.0, "exit_time": "2026-12-24 12:20:00",
                  "exit_reason": "Preset rules", "realized_pnl": 10.45}
    prev = {
        "signal_info": {"preset": "33", "label": "Trend Runner"},
        "open_positions": [_open()],
        "closed_positions": [],
    }
    winner = {"preset": "32", "label": "Trend Ignition", "status_reason": "x"}
    state = {"open_positions": [], "closed_positions": [],
             "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
             "order_count": 0}
    with caplog.at_level(logging.INFO):
        _Ledger(prev=prev,
                carried_close={"2026-12-24 11:00:00": close_info}
                )._merge_ledger(state, winner, str(tmp_path / "s.json"),
                                str(tmp_path), None)
    events = _ledger_events(caplog)
    reconciled = [e for e in events if e["event"] == "POSITION_RECONCILED"]
    assert len(reconciled) == 1
    assert reconciled[0]["kind"] == "carried_close"
    assert state["open_positions"] == []
    assert len(state["closed_positions"]) == 1
    closed = state["closed_positions"][0]
    assert closed["preset"] == "33"  # closed under its OWN preset
    assert closed["realized_pnl"] == 10.45
    assert state["realized_pnl"] == pytest.approx(10.45)


def test_duplicate_orders_prevented(caplog):
    """The same logical open is never duplicated and prev_closed is never
    re-added when the fresh state already contains it."""
    prev = {
        "signal_info": {"preset": "33", "label": "Trend Runner"},
        "open_positions": [_open(), _open(entry="2026-12-24 11:50:00")],
        "closed_positions": [_close(entry="2026-12-24 10:00:00")],
    }
    winner = {"preset": "33", "label": "Trend Runner", "status_reason": "x"}
    # Fresh sim re-lists the SAME open positions + the same closed one.
    state = {
        "open_positions": [_open()],
        "closed_positions": [_close(entry="2026-12-24 10:00:00")],
        "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
        "order_count": 0,
    }
    with caplog.at_level(logging.INFO):
        _Ledger(prev=prev)._merge_ledger(state, winner, "x.json", None, None)
    keys = [p["entry_time"] + "|" + str(p["entry_price"])
            for p in state["open_positions"]]
    assert len(keys) == len(set(keys)) == 2  # 11:00 + carried 11:50
    ckeys = [c["entry_time"] + "|" + str(c["entry_price"])
             for c in state["closed_positions"]]
    assert len(ckeys) == len(set(ckeys)) == 1  # no duplicate close


def test_application_restart_continues_ledger(tmp_path):
    """The ledger file survives a process restart: write_count increments and
    promotion history/carried positions persist."""
    path = tmp_path / "execution_state_2026-12-24.json"
    winner33 = {"preset": "33", "label": "Trend Runner", "status_reason": "x"}
    state1 = {"open_positions": [_open()], "closed_positions": [],
              "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
              "order_count": 1,
              "signal_info": {"preset": "33", "label": "Trend Runner"}}
    # First write of the session (no prev file on disk).
    led1 = _Ledger(prev=None)
    led1._merge_ledger(state1, winner33, str(path), str(tmp_path), None)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state1, f, default=str)

    # "Restart": load from disk, then merge a new scan with a new winner.
    led2 = _Ledger(prev=json.loads(path.read_text(encoding="utf-8")))
    winner32 = {"preset": "32", "label": "Trend Ignition",
                "status_reason": "historical_edge_early_sample"}
    state2 = {"open_positions": [], "closed_positions": [],
              "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
              "order_count": 0}
    led2._merge_ledger(state2, winner32, str(path), str(tmp_path), None)
    assert state2["write_count"] == 2
    assert [h["from_preset"] for h in state2["promotion_history"]] == ["33"]
    assert [h["to_preset"] for h in state2["promotion_history"]] == ["32"]
    assert len(state2["open_positions"]) == 1
    assert state2["open_positions"][0]["preset"] == "33"


# ---------------------------------------------------------------------------
# phantom close events
# ---------------------------------------------------------------------------
def test_phantom_close_event_a_gate(caplog):
    state = {"closed_positions": [_close()], "open_positions": []}
    prev_open = [_open(entry="2026-12-24 09:00:00")]
    with caplog.at_level(logging.INFO):
        _Ledger()._drop_phantom_closes(state, prev_open, {})
    events = _ledger_events(caplog)
    phantom = [e for e in events if e["event"] == "PHANTOM_CLOSE_DETECTED"]
    assert len(phantom) == 1
    assert phantom[0]["gate"] == "never_published_open"
    assert state["closed_positions"] == []


def test_phantom_close_event_b_gate(caplog):
    state = {"closed_positions": [_close(entry="2026-12-24 09:45:00")],
             "open_positions": []}
    prev_open = [_open(entry="2026-12-24 09:45:00")]  # A alone would pass
    tradeable_since = {"33": datetime(2026, 12, 24, 9, 47)}
    with caplog.at_level(logging.INFO):
        _Ledger()._drop_phantom_closes(state, prev_open, tradeable_since)
    phantom = [e for e in _ledger_events(caplog)
               if e["event"] == "PHANTOM_CLOSE_DETECTED"]
    assert len(phantom) == 1
    assert phantom[0]["gate"] == "pre_tradeable_entry"


# ---------------------------------------------------------------------------
# stale signal rejection + SL/TP population
# ---------------------------------------------------------------------------
class _Population(StatePopulationMixin):
    pass


def test_stale_signal_rejected_with_event(caplog, tmp_path):
    export = tmp_path
    signals = pd.DataFrame({
        "datetime": ["2026-12-24 11:00:00+05:30", "2026-12-24 12:38:00+05:30"],
        "signal": [-1, -1],
        "entry_price": [25300.0, 25303.25],
    })
    signals.to_csv(export / "signals_5min.csv", index=False)
    cutoff = datetime(2026, 12, 24, 12, 30, 0)
    state = {"executed_signals": [],
             "signal_info": {"preset": "32", "label": "Trend Ignition"}}
    with caplog.at_level(logging.INFO):
        _Population()._state_from_signals(
            state, {"preset": "32"}, str(export), "5min",
            allow_long=True, allow_short=True, open_age_cutoff=cutoff)
    stale = [e for e in _ledger_events(caplog) if e["event"] == "SIGNAL_STALE"]
    assert len(stale) == 1
    assert stale[0]["datetime"].startswith("2026-12-24 11:00")
    # Only the fresh signal is published.
    assert len(state["executed_signals"]) == 1
    assert "12:38" in state["executed_signals"][0]["key"]


def test_open_position_populates_stop_loss_and_target(tmp_path):
    export = tmp_path
    signals = pd.DataFrame({
        "datetime": ["2026-12-24 11:00:00+05:30"],
        "signal": [-1],
        "entry_price": [25290.45],
        "stop_loss": [25310.5],
        "target": [25200.0],
    })
    signals.to_csv(export / "signals_10min.csv", index=False)
    trades = pd.DataFrame({
        "trade_type": ["SELL"], "entry_price": [25290.45],
        "entry_time": ["2026-12-24 11:00:00"], "quantity": [1],
        "pattern": ["Trend Resumption"], "exit_time": [""],
        "exit_price": [None], "pnl": [0.0], "reason": [""],
    })
    trades.to_csv(export / "trades_10min.csv", index=False)
    state = {"open_positions": [], "closed_positions": [],
             "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
             "order_count": 0}
    winner = {"preset": "33", "label": "Trend Runner", "best_tf": "10min"}
    _Population()._state_from_trades(
        state, winner, str(export), "10min",
        allow_long=True, allow_short=True, open_age_cutoff=None)
    assert len(state["open_positions"]) == 1
    pos = state["open_positions"][0]
    assert pos["stop_loss"] == pytest.approx(25310.5)
    assert pos["target"] == pytest.approx(25200.0)
    assert pos["preset"] == "33" and pos["best_tf"] == "10min"


# ---------------------------------------------------------------------------
# STATE_MISMATCH
# ---------------------------------------------------------------------------
class _ExecState(ExecStateMixin):
    pass


def test_state_mismatch_event_when_ranking_differs_from_ledger(caplog):
    winner = {"preset": "32", "total_closed_pnl": 64.0}
    state = {"realized_pnl": 0.0}
    with caplog.at_level(logging.INFO):
        emitted = _ExecState()._log_state_mismatch(state, winner)
    assert emitted is True
    events = _ledger_events(caplog)
    mismatch = [e for e in events if e["event"] == "STATE_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0]["ranking_closed_pnl"] == 64.0
    assert mismatch[0]["ledger_realized_pnl"] == 0.0


def test_no_state_mismatch_event_when_consistent(caplog):
    winner = {"preset": "32", "total_closed_pnl": 15.0}
    state = {"realized_pnl": 15.0}
    with caplog.at_level(logging.INFO):
        emitted = _ExecState()._log_state_mismatch(state, winner)
    assert emitted is False
    assert _ledger_events(caplog) == []


def test_state_mismatch_deduped_across_scans(caplog):
    """The same ranking-vs-ledger divergence recurs every scan; the event
    is one fact and must be reported once per distinct values."""
    winner = {"preset": "33", "total_closed_pnl": 15.85}
    state = {"realized_pnl": 0.0}
    exec_state = _ExecState()
    with caplog.at_level(logging.INFO):
        assert exec_state._log_state_mismatch(state, winner) is True
        assert exec_state._log_state_mismatch(state, winner) is False
        assert exec_state._log_state_mismatch(state, winner) is False
    mismatch = [e for e in _ledger_events(caplog)
                if e["event"] == "STATE_MISMATCH"]
    assert len(mismatch) == 1


# ---------------------------------------------------------------------------
# replay #7 regression: pre-tradeable signal + phantom close + shared trade_id
# ---------------------------------------------------------------------------
class TestReplay7Lifecycle:
    """The 09:45 SELL (entry 25400.75, exit 09:50 +11.35) under winner 33
    (tradeable_since 09:50): the close is phantom (B-gate) AND the signal is
    pre-tradeable - both must be rejected so the ledger never advertises an
    execution the bridge could not have performed."""

    def _populate(self, tmp_path, entry="2026-12-24 09:45:00",
                  exit_time="2026-12-24 09:50:00", pnl=11.35):
        signals = pd.DataFrame({
            "datetime": [entry + "+05:30"],
            "signal": [-1],
            "entry_price": [25400.75],
            "stop_loss": [25430.0],
            "target": [25300.0],
        })
        signals.to_csv(tmp_path / "signals_5min.csv", index=False)
        trades = pd.DataFrame({
            "trade_type": ["SELL"], "entry_price": [25400.75],
            "entry_time": [entry], "quantity": [1],
            "pattern": ["Trend Resumption"], "exit_time": [exit_time],
            "exit_price": [25389.4], "pnl": [pnl], "reason": ["MTF trend flip"],
        })
        trades.to_csv(tmp_path / "trades_5min.csv", index=False)
        state = {"open_positions": [], "closed_positions": [],
                 "executed_signals": [],
                 "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
                 "order_count": 0,
                 "signal_info": {"preset": "33", "label": "Trend Runner",
                                 "best_tf": "5min"}}
        winner = {"preset": "33", "label": "Trend Runner", "best_tf": "5min"}
        pop = _Population()
        pop._state_from_trades(state, winner, str(tmp_path), "5min",
                               True, True, None)
        pop._state_from_signals(state, winner, str(tmp_path), "5min",
                                True, True, None)
        return state, winner

    def test_trace_all_events_share_one_trade_id(self, tmp_path, caplog):
        tradeable = {"33": datetime(2026, 12, 24, 9, 50)}
        with caplog.at_level(logging.INFO):
            state, winner = self._populate(tmp_path)
            _Ledger(tradeable_since=tradeable)._merge_ledger(
                state, winner, str(tmp_path / "s.json"),
                str(tmp_path), None)
        events = _ledger_events(caplog)
        kinds = {e["event"] for e in events}
        # Full lifecycle observed: signal created, sim position closed,
        # close rejected as phantom (B-gate), signal rejected as stale
        # (pre-tradeable), ranking-vs-ledger mismatch logged.
        assert "SIGNAL_CREATED" in kinds
        assert "POSITION_CLOSED" in kinds
        assert "PHANTOM_CLOSE_DETECTED" in kinds
        assert "SIGNAL_STALE" in kinds
        # Every event references the SAME unique trade id.
        ids = {e.get("trade_id") for e in events if e.get("trade_id")}
        assert ids == {"2026-12-24 09:45:00|33|5min|SELL"}
        phantom = [e for e in events if e["event"] == "PHANTOM_CLOSE_DETECTED"][0]
        assert phantom["gate"] == "pre_tradeable_entry"
        stale = [e for e in events if e["event"] == "SIGNAL_STALE"][0]
        assert stale["reason"] == "pre_tradeable_entry"
        # Final ledger: nothing actionable, no fabricated PnL.
        assert state["open_positions"] == []
        assert state["closed_positions"] == []
        assert state["executed_signals"] == []
        assert state["realized_pnl"] == 0.0

    def test_fresh_signal_and_position_share_trade_id(self, tmp_path, caplog):
        entry = "2026-12-24 09:50:00"
        with caplog.at_level(logging.INFO):
            state, winner = self._populate(tmp_path, entry=entry, exit_time="",
                                           pnl=0.0)
            _Ledger(tradeable_since={"33": datetime(2026, 12, 24, 9, 50)}
                    )._merge_ledger(state, winner, str(tmp_path / "s.json"),
                                    str(tmp_path), None)
        events = _ledger_events(caplog)
        assert len(state["open_positions"]) == 1
        assert len(state["executed_signals"]) == 1
        assert (state["open_positions"][0]["trade_id"]
                == state["executed_signals"][0]["trade_id"]
                == "2026-12-24 09:50:00|33|5min|SELL")
        kinds = {e["event"] for e in events}
        assert "SIGNAL_CREATED" in kinds and "POSITION_OPENED" in kinds
        assert "PHANTOM_CLOSE_DETECTED" not in kinds

    def test_partial_write_still_carries_positions(self):
        prev = {
            "signal_info": {"preset": "33", "label": "Trend Runner"},
            "open_positions": [_open()],
            "closed_positions": [],
            "partial": True,
        }
        winner = {"preset": "33", "label": "Trend Runner", "status_reason": "x"}
        state = {"open_positions": [], "closed_positions": [],
                 "executed_signals": [],
                 "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
                 "order_count": 0, "partial": True}
        _Ledger(prev=prev)._merge_ledger(state, winner, "x.json", None, None)
        # Exits-only is the BRIDGE's rule; the engine ledger must still carry
        # positions across a partial write so closes stay reconcilable.
        assert len(state["open_positions"]) == 1
        assert state["open_positions"][0]["preset"] == "33"

    def test_merge_is_deterministic(self):
        prev = {
            "signal_info": {"preset": "33", "label": "Trend Runner"},
            "open_positions": [_open(), _open(entry="2026-12-24 11:50:00",
                                              price=25329.6)],
            "closed_positions": [_close(entry="2026-12-24 10:00:00")],
        }
        winner = {"preset": "32", "label": "Trend Ignition",
                  "status_reason": "historical_edge_early_sample"}
        fresh = {
            "open_positions": [_open()],
            "closed_positions": [_close(entry="2026-12-24 10:00:00")],
            "executed_signals": [{
                "key": "2026-12-24 12:40:00+05:30|-1|25303.25",
                "trade_id": "2026-12-24 12:40:00|32|5min|SELL",
                "preset": "32"}],
            "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
            "order_count": 0,
        }
        results = []
        for _ in range(2):
            state = json.loads(json.dumps(fresh))
            _Ledger(prev=prev)._merge_ledger(state, winner, "x.json",
                                             None, None)
            state.pop("last_written_at", None)
            state.pop("write_count", None)
            results.append(state)
        assert results[0] == results[1]


class TestReemittedHistoricalClose:
    """Confirmed root cause of the recurring mismatch in replays #7/#41:
    when the winner's re-simulation re-emits a close whose opening was never
    published (the winner's published timeframe at entry time was different,
    so the trade never reached the ledger), the A-gate rejects it on EVERY
    scan. The rejection is correct (the bridge never held the trade) and
    idempotent (the close is never booked), and the phantom event must be
    reported once, not every scan."""

    def _scan_state(self, carry_opens=True):
        close = _close(preset="33", tf="10min",
                       entry="2026-12-24 09:50:00", price=25385.75,
                       pnl=15.85)
        close["trade_id"] = "2026-12-24 09:50:00|33|10min|SELL"
        close["exit_time"] = "2026-12-24 10:00:00"
        return {
            "open_positions": ([_open()] if carry_opens else []),
            "closed_positions": [close],
            "executed_signals": [],
            "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
            "order_count": 0,
            "signal_info": {"preset": "33", "label": "Trend Runner",
                            "best_tf": "10min"},
        }

    def test_close_never_booked_and_event_reported_once(self, caplog):
        # Scan 1: winner 33 publishes only its carried 11:00 open; the fresh
        # state re-lists the 09:50 close (open never published).
        prev = {
            "signal_info": {"preset": "33", "label": "Trend Runner"},
            "open_positions": [_open()],
            "closed_positions": [],
        }
        ledger = _Ledger(prev=prev)
        results = []
        with caplog.at_level(logging.INFO):
            for _ in range(3):  # three consecutive scans, same facts
                state = self._scan_state()
                ledger._merge_ledger(state,
                                     {"preset": "33", "label": "Trend Runner",
                                      "status_reason": "x"},
                                     "x.json", None, None)
                results.append(state)
        for state in results:
            # The close is rejected every scan and never booked.
            assert state["closed_positions"] == []
            assert state["realized_pnl"] == 0.0
            # The carried open survives untouched.
            assert len(state["open_positions"]) == 1
            assert state["open_positions"][0]["preset"] == "33"
        phantom = [e for e in _ledger_events(caplog)
                   if e["event"] == "PHANTOM_CLOSE_DETECTED"]
        assert len(phantom) == 1  # deduped: one fact, one event
        assert phantom[0]["gate"] == "never_published_open"
        assert phantom[0]["trade_id"] == "2026-12-24 09:50:00|33|10min|SELL"

    def test_matching_open_keeps_close(self, caplog):
        """Same close, but its open WAS previously published -> kept."""
        prev = {
            "signal_info": {"preset": "33", "label": "Trend Runner"},
            "open_positions": [{
                **_open(entry="2026-12-24 09:50:00", price=25385.75),
                "trade_id": "2026-12-24 09:50:00|33|10min|SELL",
            }],
            "closed_positions": [],
        }
        state = self._scan_state(carry_opens=False)
        with caplog.at_level(logging.INFO):
            _Ledger()._merge_ledger(
                state, {"preset": "33", "label": "Trend Runner",
                        "status_reason": "x"}, "x.json", None, None)
        assert len(state["closed_positions"]) == 1
        assert state["realized_pnl"] == pytest.approx(15.85)
        assert _ledger_events(caplog) == []  # no phantom, no mismatch


