"""Regression tests for the winner write-mode guard and the today-filter.

Covers two Section-18-adjacent guarantees of the live/replay pipeline:

1. `_winner_negative_day` (live_feed_iteration.py): a selected winner is
   published exits-only (``partial=True``) when it is net-negative OR has no
   trades at all - the bridge then never opens new positions from it. This
   is the guard that makes the 2026-12-24 replay's zero-trade final state
   explicit instead of a misleading full write.

2. `_filter_to_today` (today_filter.py): warm-up (historical) trades never
   survive into the trade frames the execution-state writer reads, so
   historical optimization results can never create retroactive live orders.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from trading_engine.engine.live_feed_iteration import LiveFeedIterationMixin
from trading_engine.engine.today_filter import TodayFilterMixin


class _IterationStub(LiveFeedIterationMixin):
    pass


class _FilterStub(TodayFilterMixin):
    def _config_target_date(self, config, target_date):
        return target_date


class TestWinnerWriteMode:
    def test_net_negative_winner_is_exits_only(self):
        # 2026-12-24 10:00 preset 33: PF < 1 and negative total pnl.
        winner = {"profit_factor": 0.851, "total_closed_pnl": 15.0,
                  "total_pnl": -4.93, "total_trades": 5}
        assert _IterationStub._winner_negative_day(winner) is True

    def test_realized_profitable_open_drawdown_is_exits_only(self):
        winner = {"profit_factor": 0.85, "total_closed_pnl": 15.0,
                  "total_pnl": -19.93, "total_trades": 3}
        assert _IterationStub._winner_negative_day(winner) is True

    def test_negative_closed_pnl_is_exits_only(self):
        winner = {"profit_factor": 0.4, "total_closed_pnl": -30.0,
                  "total_pnl": -30.0, "total_trades": 4}
        assert _IterationStub._winner_negative_day(winner) is True

    def test_healthy_winner_is_full_write(self):
        winner = {"profit_factor": 1.5, "total_closed_pnl": 30.0,
                  "total_pnl": 30.0, "total_trades": 4}
        assert _IterationStub._winner_negative_day(winner) is False

    def test_zero_trade_winner_is_exits_only(self):
        # A 0-trade winner must never be published as an active strategy.
        winner = {"profit_factor": 0.0, "total_closed_pnl": 0.0,
                  "total_pnl": 0.0, "total_trades": 0}
        assert _IterationStub._winner_negative_day(winner) is True

    def test_missing_fields_default_safe(self):
        assert _IterationStub._winner_negative_day({}) is True  # 0 trades
        winner = {"profit_factor": "bad", "total_trades": 2}
        assert _IterationStub._winner_negative_day(winner) is False


class TestTodayFilterNoRetroactiveOrders:
    def test_warmup_trades_are_dropped(self, tmp_path):
        trades = pd.DataFrame({
            "entry_time": ["2026-12-18 09:30:00", "2026-12-24 09:45:00"],
            "exit_time": ["2026-12-18 09:35:00", "2026-12-24 09:50:00"],
            "pnl": [100.0, 15.0],
            "trade_type": ["BUY", "SELL"],
        })
        trades_by_tf = {"5min": trades.copy()}
        _FilterStub()._filter_to_today(
            str(tmp_path), trades_by_tf,
            target_date=date(2026, 12, 24), config=None,
        )
        kept = trades_by_tf["5min"]
        assert len(kept) == 1
        assert str(kept.iloc[0]["entry_time"]).startswith("2026-12-24")
        # The warm-up trade never reaches the frame the exec writer reads.
        assert kept["pnl"].sum() == 15.0

    def test_signals_also_filtered_to_today(self, tmp_path):
        signals = pd.DataFrame({
            "datetime": ["2026-12-18 09:30:00+05:30",
                         "2026-12-24 09:45:00+05:30"],
            "signal": [1, 1],
        })
        (tmp_path / "signals_5min.csv").write_text(
            signals.to_csv(index=False), encoding="utf-8")
        trades_by_tf = {"5min": pd.DataFrame({
            "entry_time": ["2026-12-24 09:45:00"],
            "exit_time": ["2026-12-24 09:50:00"],
            "pnl": [15.0], "trade_type": ["SELL"],
        })}
        _FilterStub()._filter_to_today(
            str(tmp_path), trades_by_tf,
            target_date=date(2026, 12, 24), config=None,
        )
        kept = pd.read_csv(tmp_path / "signals_5min.csv", comment="#")
        assert len(kept) == 1
        assert str(kept.iloc[0]["datetime"]).startswith("2026-12-24")
