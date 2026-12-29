"""Unit tests for the execution-winner guards (B4 open-profit protection,
C5 sustained challenge) added to _select_execution_winner."""

from __future__ import annotations

import json

import pandas as pd

from trading_engine.engine.winner_selection import WinnerSelectionMixin
from trading_engine.stability.engine import rank_comparison_df


class _Selector(WinnerSelectionMixin):
    """Stub engine: supplies only what _select_execution_winner needs."""

    def __init__(self, prev=None):
        self._prev = prev or {}

    def _load_previous_state(self, path):
        return self._prev


def _row(preset, status="ACTIVE", score=10.0, size=0.5, open_pos=False,
          open_pnl=0.0, pf=1.5, total_pnl=50.0, trades=5) -> dict:
    return {
        "preset": preset,
        "label": f"Preset{preset}",
        "status": status,
        "smoothed_score": score,
        "size_multiplier": size,
        "_has_open_positions": open_pos,
        "open_unrealized_pnl": open_pnl,
        "profit_factor": pf,
        "total_pnl": total_pnl,
        "total_trades": trades,
    }


def _df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _select(sel, rows, tmp_path, date="2026-12-24"):
    return sel._select_execution_winner(
        _df(rows), str(tmp_path), pd.Timestamp(date).date())


def test_b4_keeps_incumbent_with_open_profit_against_size0(tmp_path) -> None:
    sel = _Selector(prev={"signal_info": {"preset": "33"}, "partial": False})
    winner = _select(sel, [
        _row("1", status="ACTIVE", score=999.0, size=0.0),   # top-ranked but 0x
        _row("33", score=10.0, size=0.5, open_pos=True, open_pnl=120.0),
    ], tmp_path)
    assert str(winner["preset"]) == "33"


def test_b4_size0_challenger_never_displaces_tradeable(tmp_path) -> None:
    """A size-0 challenger must not displace a tradeable incumbent even
    without open positions - the bridge would stop trading."""
    sel = _Selector(prev={"signal_info": {"preset": "33"}, "partial": False})
    winner = _select(sel, [
        _row("1", status="ACTIVE", score=999.0, size=0.0),
        _row("33", score=10.0, size=0.5, open_pos=False, open_pnl=0.0),
    ], tmp_path)
    assert str(winner["preset"]) == "33"


def test_b4_allows_tradeable_challenger_even_with_open_profit(tmp_path) -> None:
    sel = _Selector(prev={"signal_info": {"preset": "33"}, "partial": False})
    winner = _select(sel, [
        _row("32", status="ACTIVE", score=999.0, size=0.5),
        _row("33", score=10.0, size=0.5, open_pos=True, open_pnl=120.0),
    ], tmp_path)
    # C5 applies: challenger 32 needs 5 consecutive scans first.
    assert str(winner["preset"]) == "33"


def test_c5_challenger_needs_consecutive_scans(tmp_path) -> None:
    """The challenger must beat the hysteresis margin for N consecutive
    scans before displacing an ACTIVE incumbent."""
    rows = [
        _row("32", status="ACTIVE", score=999.0, size=0.5),
        _row("33", score=10.0, size=0.5),
    ]
    prev = {"signal_info": {"preset": "33"}, "partial": False}
    for scan in range(1, 6):
        sel = _Selector(prev=prev)
        winner = _select(sel, rows, tmp_path)
        if scan < 5:  # LIVE_WINNER_SWITCH_MIN_SCANS default = 5
            assert str(winner["preset"]) == "33", f"scan {scan}"
        else:
            assert str(winner["preset"]) == "32", f"scan {scan}"
    # Challenge state file persisted
    ch = json.loads((tmp_path / "winner_challenge_2026-12-24.json").read_text())
    assert ch["preset"] == "32"
    assert ch["streak"] == 5


def test_c5_streak_resets_on_challenger_change(tmp_path) -> None:
    rows = [
        _row("1", status="ACTIVE", score=999.0, size=0.5),
        _row("33", score=10.0, size=0.5),
    ]
    prev = {"signal_info": {"preset": "33"}, "partial": False}
    for _ in range(4):
        sel = _Selector(prev=prev)
        winner = _select(sel, rows, tmp_path)
        assert str(winner["preset"]) == "33"
    # Now a DIFFERENT challenger tops the frame - the streak must restart.
    rows2 = [
        _row("7", status="ACTIVE", score=999.0, size=0.5),
        _row("33", score=10.0, size=0.5),
    ]
    sel = _Selector(prev=prev)
    winner = _select(sel, rows2, tmp_path)
    assert str(winner["preset"]) == "33"
    ch = json.loads((tmp_path / "winner_challenge_2026-12-24.json").read_text())
    assert ch["preset"] == "7"
    assert ch["streak"] == 1


def test_hysteresis_within_margin_keeps_incumbent(tmp_path) -> None:
    sel = _Selector(prev={"signal_info": {"preset": "33"}, "partial": False})
    winner = _select(sel, [
        _row("1", status="ACTIVE", score=10.8, size=0.5),  # within 10%
        _row("33", score=10.0, size=0.5),
    ], tmp_path)
    assert str(winner["preset"]) == "33"


def test_partial_prev_write_grants_no_guards(tmp_path) -> None:
    """An exits-only (partial) write must not protect the incumbent."""
    sel = _Selector(prev={"signal_info": {"preset": "33"}, "partial": True})
    winner = _select(sel, [
        _row("1", status="ACTIVE", score=999.0, size=0.5),
        _row("33", score=10.0, size=0.5, open_pos=True, open_pnl=120.0),
    ], tmp_path)
    assert str(winner["preset"]) == "1"


def test_net_negative_gate_still_applies(tmp_path) -> None:
    sel = _Selector(prev={})
    winner = _select(sel, [
        _row("1", status="ACTIVE", score=50.0, size=0.5, pf=0.5, total_pnl=-100.0),
        _row("33", status="ACTIVE", score=40.0, size=0.5, pf=1.4, total_pnl=20.0),
    ], tmp_path)
    assert str(winner["preset"]) == "33"


def test_zero_trade_candidates_are_not_healthier(tmp_path) -> None:
    """Regression for the 2026-12-24 replay: the only trading preset was
    net-negative (PF 0.85, -4.93) and the zero-trade presets displaced it
    because pnl=0 looked 'healthy'. Zero trades = no evidence."""
    sel = _Selector(prev={})
    # Production order: the caller feeds the canonically ranked frame.
    ranked = rank_comparison_df(_df([
        _row("1", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
        _row("33", status="WARNING", score=1.5, size=0.25, pf=0.85,
             total_pnl=-4.93, trades=5),
    ]))
    winner = sel._select_execution_winner(
        ranked, str(tmp_path), pd.Timestamp("2026-12-24").date())
    assert str(winner["preset"]) == "33"


def test_gate_still_blocks_net_negative_when_healthy_trader_exists(tmp_path) -> None:
    sel = _Selector(prev={})
    winner = _select(sel, [
        _row("33", status="WARNING", score=2.0, size=0.25, pf=0.85,
             total_pnl=-4.93, trades=5),
        _row("7", status="WARNING", score=1.0, size=0.5, pf=1.4,
             total_pnl=20.0, trades=4),
    ], tmp_path)
    assert str(winner["preset"]) == "7"


def test_observe_trader_ties_keep_canonical_order(tmp_path) -> None:
    """09:35-style frame: an OBSERVE trader with only unrealized losses ties
    on every canonical key with the zero-trade presets, so the canonical
    (stable row) order decides. The exits-only write guard (tested in
    test_winner_write_mode.py) then keeps the zero-trade winner harmless."""
    sel = _Selector(prev={})
    ranked = rank_comparison_df(_df([
        _row("1", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
        _row("32", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=-57.1, trades=2),
    ]))
    winner = sel._select_execution_winner(
        ranked, str(tmp_path), pd.Timestamp("2026-12-24").date())
    assert str(winner["preset"]) == "1"


def test_all_zero_trade_frames_keep_canonical_top(tmp_path) -> None:
    sel = _Selector(prev={})
    winner = _select(sel, [
        _row("1", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
        _row("2", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
    ], tmp_path)
    assert str(winner["preset"]) == "1"


def test_legacy_frames_without_trade_count_keep_old_gate(tmp_path) -> None:
    """Frames lacking a trade-count column keep the legacy filter."""
    rows = [
        {**_row("33", status="WARNING", score=2.0, pf=0.85, total_pnl=-4.93),
         **{"label": "Preset33"}},
        {**_row("1", status="OBSERVE", score=0.0, pf=0.0, total_pnl=0.0),
         **{"label": "Preset1"}},
    ]
    for row in rows:
        row.pop("total_trades")
    sel = _Selector(prev={})
    winner = _select(sel, rows, tmp_path)
    assert str(winner["preset"]) == "1"


def test_zero_trade_challenger_keeps_incumbent(tmp_path) -> None:
    """Morning warm-up: every preset is insufficient_data (0 trades). A
    zero-trade challenger must not displace the incumbent - this is what
    stops the 1<->32 promotion_history flapping on replay runs."""
    sel = _Selector(prev={"signal_info": {"preset": "32"}, "partial": False})
    ranked = rank_comparison_df(_df([
        _row("1", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
        _row("32", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=-57.1, trades=2),
    ]))
    winner = sel._select_execution_winner(
        ranked, str(tmp_path), pd.Timestamp("2026-12-24").date())
    assert str(winner["preset"]) == "32"


def test_zero_trade_challenger_no_incumbent_uses_canonical(tmp_path) -> None:
    """First write of the day (no incumbent): the canonical top wins even
    with zero trades."""
    sel = _Selector(prev={})
    winner = _select(sel, [
        _row("1", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
        _row("2", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
    ], tmp_path)
    assert str(winner["preset"]) == "1"


def test_tradeable_challenger_still_promotes(tmp_path) -> None:
    """A challenger WITH trades is never blocked by the no-trade guard."""
    sel = _Selector(prev={"signal_info": {"preset": "32"}, "partial": False})
    ranked = rank_comparison_df(_df([
        _row("33", status="WARNING", score=1.5, size=0.25, pf=0.85,
             total_pnl=-4.93, trades=5),
        _row("32", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=-57.1, trades=2),
    ]))
    winner = sel._select_execution_winner(
        ranked, str(tmp_path), pd.Timestamp("2026-12-24").date())
    assert str(winner["preset"]) == "33"


def test_off_incumbent_not_kept_against_zero_trade(tmp_path) -> None:
    """An OFF incumbent must never be protected by the no-trade guard."""
    sel = _Selector(prev={"signal_info": {"preset": "32"}, "partial": False})
    winner = _select(sel, [
        _row("1", status="OBSERVE", score=0.0, size=0.0, pf=0.0,
             total_pnl=0.0, trades=0),
        _row("32", status="OFF", score=0.0, size=0.0, pf=0.0,
             total_pnl=-57.1, trades=2),
    ], tmp_path)
    assert str(winner["preset"]) == "1"
