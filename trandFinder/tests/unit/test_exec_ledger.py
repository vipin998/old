"""Unit tests for the exec-ledger phantom-close filter (A+B gates)."""

from __future__ import annotations

from datetime import datetime

import pytest

from trading_engine.engine.exec_ledger import ExecLedgerMixin


class _Ledger(ExecLedgerMixin):
    pass


def _pos(preset="33", tf="5min", direction="SELL",
         entry="2026-12-24 09:45:00", pnl=15.0) -> dict:
    return {
        "preset": preset, "best_tf": tf, "direction": direction,
        "entry_time": entry, "exit_time": "2026-12-24 09:50:00",
        "realized_pnl": pnl,
    }


def test_phantom_close_dropped_never_published_open() -> None:
    """A-gate: a close whose trade was never published open is phantom."""
    L = _Ledger()
    state = {"closed_positions": [_pos()], "open_positions": []}
    prev_open = [_pos(entry="2026-12-24 11:00:00", tf="10min")]
    L._drop_phantom_closes(state, prev_open, {})
    assert state["closed_positions"] == []


def test_close_kept_when_previously_published_open() -> None:
    L = _Ledger()
    state = {"closed_positions": [_pos()], "open_positions": []}
    prev_open = [_pos()]
    L._drop_phantom_closes(state, prev_open, {})
    assert len(state["closed_positions"]) == 1


def test_drift_tolerance_entry_time_and_tf() -> None:
    """Re-sim drift: the entry moved one bar and the optimizer re-picked the
    timeframe - the logical trade must still match the published open."""
    L = _Ledger()
    state = {"closed_positions": [_pos(entry="2026-12-24 10:10:00", tf="5min")],
             "open_positions": []}
    prev_open = [_pos(entry="2026-12-24 10:05:00", tf="10min")]
    L._drop_phantom_closes(state, prev_open, {})
    assert len(state["closed_positions"]) == 1


def test_drift_beyond_window_dropped() -> None:
    L = _Ledger()
    state = {"closed_positions": [_pos(entry="2026-12-24 11:30:00")],
             "open_positions": []}
    prev_open = [_pos(entry="2026-12-24 10:00:00")]
    L._drop_phantom_closes(state, prev_open, {})
    assert state["closed_positions"] == []


def test_b_gate_pre_tradeable_entry_dropped() -> None:
    """B-gate: even a previously-published open is phantom when it entered
    before the preset first became tradeable (it was OFF/OBSERVE at 0x)."""
    L = _Ledger()
    state = {"closed_positions": [_pos(entry="2026-12-24 09:45:00")],
             "open_positions": []}
    prev_open = [_pos(entry="2026-12-24 09:45:00")]  # A alone would pass
    tradeable_since = {"33": datetime(2026, 12, 24, 9, 47)}
    L._drop_phantom_closes(state, prev_open, tradeable_since)
    assert state["closed_positions"] == []


def test_b_gate_after_tradeable_kept() -> None:
    L = _Ledger()
    state = {"closed_positions": [_pos(entry="2026-12-24 09:50:00")],
             "open_positions": []}
    prev_open = [_pos(entry="2026-12-24 09:50:00")]
    tradeable_since = {"33": datetime(2026, 12, 24, 9, 47)}
    L._drop_phantom_closes(state, prev_open, tradeable_since)
    assert len(state["closed_positions"]) == 1


def test_first_write_b_gate_only() -> None:
    """First write of the day: no prev ledger -> only the tradeable-since
    gate (B) runs; A cannot match anything."""
    L = _Ledger()
    state = {"closed_positions": [
        _pos(entry="2026-12-24 09:45:00"),
        _pos(entry="2026-12-24 10:00:00"),
    ], "open_positions": []}
    tradeable_since = {"33": datetime(2026, 12, 24, 9, 47)}
    L._drop_phantom_closes(state, [], tradeable_since, apply_a=False)
    entries = [c["entry_time"] for c in state["closed_positions"]]
    assert entries == ["2026-12-24 10:00:00"]


def test_recompute_ledger_summary() -> None:
    L = _Ledger()
    state = {
        "closed_positions": [
            _pos(pnl=20.0),
            _pos(entry="2026-12-24 10:00:00", pnl=-5.0),
        ],
        "open_positions": [{}],
        "realized_pnl": 999.0, "win_count": 0, "loss_count": 0,
        "order_count": 0,
    }
    L._recompute_ledger_summary(state)
    assert state["realized_pnl"] == pytest.approx(15.0)
    assert state["win_count"] == 1
    assert state["loss_count"] == 1
    assert state["order_count"] == 3
