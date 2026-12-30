"""Integration tests for the decision-gate authorization boundary in the
execution-state writer (plan §3 phase 1: "No new entry for
OFF/OBSERVE/INSUFFICIENT; exits still work").

A winner the independent gate blocked must be written EXITS-ONLY
(``partial=True``); carried positions still close by their own rules.  With
the flag off (or no annotation) the legacy behavior is unchanged.
"""

from __future__ import annotations

from datetime import date, datetime

from trading_engine.engine.exec_state import ExecStateMixin
from trading_engine.models import BacktestConfig


class _State(ExecStateMixin):
    """Stub of the exec-state phases: records the ``partial`` value that
    reaches the state skeleton (the bridge's enter-vs-exit discriminator)."""

    def __init__(self, winner):
        self._winner = winner
        self.seen_partial = None
        self._now_ts = datetime(2026, 12, 28, 9, 15)

    def _now(self):
        return self._now_ts

    def _best_across_comparisons(self, base_dir):
        return self._winner

    def _build_state_skeleton(self, winner, partial):
        self.seen_partial = bool(partial)
        return {"executed_signals": [], "open_positions": [],
                "closed_positions": [], "realized_pnl": 0.0,
                "win_count": 0, "loss_count": 0, "order_count": 0,
                "partial": bool(partial), "signal_info": {}}

    def _state_from_trades(self, *args, **kwargs):
        pass

    def _state_from_signals(self, *args, **kwargs):
        pass

    def _merge_ledger(self, *args, **kwargs):
        pass

    def _archive_execution_state(self, *args, **kwargs):
        pass


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31",
        **overrides,
    )


def _winner(authorized=None, action="BLOCK", reasons="STABILITY_NOT_ACTIVE"):
    w = {"preset": 7, "label": "X", "best_tf": "10min",
         "smoothed_score": -3.3, "profit_factor": 0.0, "total_pnl": 0.0,
         "size_multiplier": 0.0}
    if authorized is not None:
        w["authorized"] = authorized
        w["decision_action"] = action
        w["decision_reason_codes"] = reasons
    return w


class TestAuthorizationBoundary:
    def test_blocked_winner_written_exits_only(self, tmp_path):
        st = _State(_winner(authorized=False))
        st._write_backtest_execution_state(
            str(tmp_path), date(2026, 12, 28), _cfg(decision_gate_v2=True),
            winner=st._winner)
        assert st.seen_partial is True

    def test_authorized_winner_keeps_full_write(self, tmp_path):
        st = _State(_winner(authorized=True, action="ALLOW", reasons=""))
        st._write_backtest_execution_state(
            str(tmp_path), date(2026, 12, 28), _cfg(decision_gate_v2=True),
            winner=st._winner)
        assert st.seen_partial is False

    def test_flag_off_keeps_legacy_full_write(self, tmp_path):
        st = _State(_winner(authorized=False))
        st._write_backtest_execution_state(
            str(tmp_path), date(2026, 12, 28), _cfg(decision_gate_v2=False),
            winner=st._winner)
        assert st.seen_partial is False

    def test_unanotated_winner_keeps_legacy_behavior(self, tmp_path):
        # A winner without the v2 annotation (e.g. pre-v2 comparison CSV)
        # must not silently become exits-only.
        st = _State(_winner())
        st._write_backtest_execution_state(
            str(tmp_path), date(2026, 12, 28), _cfg(decision_gate_v2=True),
            winner=st._winner)
        assert st.seen_partial is False

    def test_csv_string_false_is_parsed(self, tmp_path):
        st = _State(_winner(authorized="False"))
        st._write_backtest_execution_state(
            str(tmp_path), date(2026, 12, 28), _cfg(decision_gate_v2=True),
            winner=st._winner)
        assert st.seen_partial is True

    def test_csv_string_true_is_parsed(self, tmp_path):
        st = _State(_winner(authorized="True", action="ALLOW", reasons=""))
        st._write_backtest_execution_state(
            str(tmp_path), date(2026, 12, 28), _cfg(decision_gate_v2=True),
            winner=st._winner)
        assert st.seen_partial is False
