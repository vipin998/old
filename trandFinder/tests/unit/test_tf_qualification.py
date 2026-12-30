"""Unit tests for qualified-timeframe separation (change plan §5).

Invariants:
* the research ``best_available_tf`` is preserved even when blocked;
* zero-trade / negative-only / one-win samples can never auto-qualify;
* ties are broken deterministically;
* the walk-forward cutoff never counts future candles.
"""

from __future__ import annotations

import pandas as pd

from trading_engine.execution.tf_qualification import (
    TfQualification,
    qualify_timeframes,
)


def _summary(rows):
    return pd.DataFrame(rows)


def _trades(tf, rows):
    return {tf: pd.DataFrame(rows)}


def _closed(n):
    return [
        {"timeframe": f"{n}min", "total_trades": n,
         "win_rate_pct": 50.0, "total_pnl": 10.0 * n, "profit_factor": 1.5,
         "closed_trades": n, "pf_20": 1.5, "expectancy_20": 5.0,
         "loss_streak": 0, "max_dd": 10.0}
    ]


class TestZeroAndThinSamples:
    def test_all_zero_trades_no_qualification(self):
        df = _summary([
            {"timeframe": "10min", "total_trades": 0, "closed_trades": 0},
            {"timeframe": "15min", "total_trades": 0, "closed_trades": 0},
        ])
        q = qualify_timeframes(df, min_closed_trades=20)
        assert q.qualified_tf is None
        assert q.best_available_tf == "10min"  # research answer survives
        assert q.blocked is True

    def test_one_winning_trade_is_insufficient(self):
        df = _summary([{"timeframe": "5min", "closed_trades": 1,
                        "pf_20": 5.0, "expectancy_20": 100.0}])
        q = qualify_timeframes(df, min_closed_trades=20)
        assert q.qualified_tf is None
        assert any("INSUFFICIENT" in r[1] for r in q.reasons)

    def test_all_losing_trades_never_qualify(self):
        df = _summary([{"timeframe": "5min", "closed_trades": 25,
                        "pf_20": 0.0, "expectancy_20": -40.0,
                        "loss_streak": 0, "max_dd": 1000.0}])
        q = qualify_timeframes(df, min_closed_trades=20)
        assert q.qualified_tf is None
        assert any("OBSERVE" == r[1] for r in q.reasons)

    def test_negative_pnl_in_every_tf(self):
        df = _summary([
            {"timeframe": "5min", "closed_trades": 25, "pf_20": 0.9,
             "expectancy_20": -10.0},
            {"timeframe": "10min", "closed_trades": 25, "pf_20": 0.8,
             "expectancy_20": -20.0},
        ])
        q = qualify_timeframes(df, min_closed_trades=20)
        assert q.qualified_tf is None


class TestQualification:
    def test_qualifies_on_evidence(self):
        df = _summary([
            {"timeframe": "5min", "closed_trades": 30, "pf_20": 1.6,
             "expectancy_20": 8.0, "loss_streak": 1, "max_dd": 50.0},
            {"timeframe": "10min", "closed_trades": 5, "pf_20": 9.9,
             "expectancy_20": 999.0, "loss_streak": 0, "max_dd": 0.0},
        ])
        q = qualify_timeframes(df, min_closed_trades=20)
        assert q.qualified_tf == "5min"  # huge-PF tiny sample loses
        assert q.best_available_tf == "5min"

    def test_deterministic_tie_break(self):
        rows = [
            {"timeframe": "5min", "closed_trades": 25, "pf_20": 1.5,
             "expectancy_20": 5.0, "loss_streak": 0, "max_dd": 10.0},
            {"timeframe": "10min", "closed_trades": 25, "pf_20": 1.5,
             "expectancy_20": 5.0, "loss_streak": 0, "max_dd": 10.0},
        ]
        q1 = qualify_timeframes(_summary(rows), min_closed_trades=20)
        q2 = qualify_timeframes(_summary(rows), min_closed_trades=20)
        assert q1.qualified_tf == q2.qualified_tf == "10min"
        assert q1.reasons == q2.reasons

    def test_closed_count_from_trades_frames(self):
        df = _summary([{"timeframe": "5min"}])
        trades = {
            "5min": pd.DataFrame({
                "exit_time": ["2026-12-24 10:00:00"] * 25 + [""] * 3,
                "pnl": [10.0] * 28,
            })
        }
        q = qualify_timeframes(df, trades_by_tf=trades, min_closed_trades=20)
        assert q.qualified_tf is None  # pf missing -> 0 -> below minimum
        assert any(r[1] == "OBSERVE" for r in q.reasons)

    def test_unknown_closed_count_excluded(self):
        df = _summary([{"timeframe": "5min"}])
        q = qualify_timeframes(df, trades_by_tf=None, min_closed_trades=20)
        assert q.qualified_tf is None
        assert any("NO_CLOSED_COUNT_AVAILABLE" in r[2] for r in q.reasons)


class TestWalkForward:
    def test_future_closes_not_counted(self):
        df = _summary([{"timeframe": "5min", "closed_trades": 30,
                        "pf_20": 1.5, "expectancy_20": 5.0,
                        "loss_streak": 0, "max_dd": 10.0}])
        trades = {
            "5min": pd.DataFrame({
                "exit_time": ["2026-12-24 10:00:00"] * 10
                             + ["2026-12-24 15:00:00"] * 20,
            })
        }
        cutoff = "2026-12-24 12:00:00"
        # Only 10 closed trades at/before the cutoff -> insufficient.
        q = qualify_timeframes(
            df, trades_by_tf=trades, min_closed_trades=20, cutoff=cutoff)
        assert q.qualified_tf is None
        assert any("INSUFFICIENT" == r[1] for r in q.reasons)


class TestEmptyInput:
    def test_empty_summary_blocks(self):
        q = qualify_timeframes(pd.DataFrame(), min_closed_trades=20)
        assert q.qualified_tf is None
        assert q.best_available_tf is None

    def test_dataclass_properties(self):
        q = TfQualification(best_available_tf="5min", qualified_tf=None)
        assert q.blocked is True
        q2 = TfQualification(best_available_tf="5min", qualified_tf="5min")
        assert q2.blocked is False
