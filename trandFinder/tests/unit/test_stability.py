"""Unit tests for the stability engine."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from trading_engine.stability.engine import (
    MAX_PROFIT_CONCENTRATION,
    PF_CAP,
    StabilityEngineMixin,
)


@pytest.fixture
def engine() -> StabilityEngineMixin:
    return StabilityEngineMixin()


def _closed_df(pnls: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "pnl": pnls,
        "exit_time": pd.to_datetime(
            [f"2026-01-{i + 1:02d} 10:00:00" for i in range(len(pnls))]
        ),
    })


def test_metrics_zero_trades(engine) -> None:
    m = engine._compute_stability_metrics(pd.DataFrame())
    assert m["closed_trades"] == 0
    assert m["_insufficient_data"] is True
    assert m["total_closed_pnl"] == 0.0


def test_metrics_insufficient_sample(engine) -> None:
    m = engine._compute_stability_metrics(_closed_df([10.0, -5.0]))
    assert m["closed_trades"] == 2
    assert m["_insufficient_data"] is True
    assert m["total_closed_pnl"] == pytest.approx(5.0)


def test_insufficient_data_status(engine) -> None:
    m = engine._compute_stability_metrics(pd.DataFrame())
    status, reason = engine._preset_health_status(m)
    assert status == "OBSERVE"
    assert reason == "insufficient_data"


def test_open_positions_in_profit_promoted_to_warning(engine) -> None:
    """Trending-day case: winners ride the trend with no closed trades yet.

    A preset holding open positions in profit must not sit at
    OBSERVE/insufficient_data (size 0.00) - it is promoted to WARNING so the
    trend trades at reduced size while the closed-trade sample fills up.
    """
    m = engine._compute_stability_metrics(pd.DataFrame())
    status, reason = engine._preset_health_status(
        m, open_positions=3, open_unrealized_pnl=324.6)
    assert status == "WARNING"
    assert reason == "open_position_in_profit_insufficient_closed"


def test_open_positions_flat_or_losing_not_promoted(engine) -> None:
    m = engine._compute_stability_metrics(pd.DataFrame())
    for open_pnl in (0.0, -50.0):
        status, reason = engine._preset_health_status(
            m, open_positions=3, open_unrealized_pnl=open_pnl)
        assert status == "OBSERVE"
        assert reason == "insufficient_data"


def _edge_history(engine) -> dict:
    wins = [12.0, 8.0, 15.0, 9.0, 11.0, 10.0]
    losses = [-3.0, -2.0, -4.0, -2.0, -3.0, -2.0]
    pnl = [v for win, los in zip(wins, losses) for v in (win, los)]
    return engine._compute_stability_metrics(_closed_df(pnl))


def test_open_profit_with_historical_edge_promoted_to_active(engine) -> None:
    """Trending-day case: no closed trades today, but the full simulated
    window proves a realized edge and today's open positions are in profit
    -> ACTIVE (reduced size) so the trend trades."""
    m = engine._compute_stability_metrics(pd.DataFrame())
    hist = _edge_history(engine)
    assert hist["_insufficient_data"] is False
    status, reason = engine._preset_health_status(
        m, open_positions=3, open_unrealized_pnl=253.25, history_metrics=hist)
    assert status == "ACTIVE"
    assert reason == "historical_edge_with_open_profit"


def test_open_profit_with_weak_history_stays_warning(engine) -> None:
    m = engine._compute_stability_metrics(pd.DataFrame())
    hist = engine._compute_stability_metrics(_closed_df([10.0, -5.0]))  # 2 trades
    status, reason = engine._preset_health_status(
        m, open_positions=3, open_unrealized_pnl=253.25, history_metrics=hist)
    assert status == "WARNING"
    assert reason == "open_position_in_profit_insufficient_closed"


def test_open_profit_with_loss_streak_history_stays_warning(engine) -> None:
    m = engine._compute_stability_metrics(pd.DataFrame())
    # Enough trades + good PF but trailing losing streak >= MAX_ALLOWED_LOSS_STREAK.
    pnl = [12.0, 8.0, 15.0, 9.0, 11.0, 10.0] + [-3.0, -2.0, -4.0, -2.0, -3.0, -2.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    hist = engine._compute_stability_metrics(_closed_df(pnl))
    assert hist["loss_streak"] >= 5
    status, reason = engine._preset_health_status(
        m, open_positions=3, open_unrealized_pnl=253.25, history_metrics=hist)
    assert status == "WARNING"
    assert reason == "open_position_in_profit_insufficient_closed"


def test_profit_factor_capped(engine) -> None:
    pnl = [100.0] * 30 + [-1.0]
    pf = engine._profit_factor_from_pnl(pnl)
    assert pf == pytest.approx(PF_CAP)


def test_profit_factor_zero_losses(engine) -> None:
    assert engine._profit_factor_from_pnl([5.0, 6.0]) == pytest.approx(PF_CAP)
    assert engine._profit_factor_from_pnl([-5.0, -6.0]) == 0.0
    assert engine._profit_factor_from_pnl([]) == 0.0


def test_win_rate_and_expectancy(engine) -> None:
    pnl = [10.0, -5.0, 10.0, 10.0]
    assert engine._win_rate_from_pnl(pnl) == pytest.approx(75.0)
    assert engine._expectancy_from_pnl(pnl) == pytest.approx(6.25)


def test_drawdowns(engine) -> None:
    pnl = [10.0, -20.0, -10.0, 30.0]
    assert engine._max_drawdown_from_pnl(pnl) == pytest.approx(30.0)
    assert engine._current_drawdown_from_pnl(pnl) == 0.0
    assert engine._current_drawdown_from_pnl([10.0, -25.0]) == pytest.approx(25.0)


def test_loss_streaks(engine) -> None:
    pnl = [-1.0, -2.0, 3.0, -4.0]
    assert engine._loss_streak(pnl) == 1
    assert engine._longest_loss_streak(pnl) == 2


def test_profit_concentration(engine) -> None:
    assert engine._profit_concentration([10.0, 90.0]) == pytest.approx(0.9)
    assert engine._profit_concentration([-5.0]) == 1.0
    assert engine._profit_concentration([]) == 1.0


def test_negative_pnl_off(engine) -> None:
    m = engine._compute_stability_metrics(_closed_df([-10.0, -5.0, -3.0, -2.0]))
    status, reason = engine._preset_health_status(m)
    assert status == "OFF"
    assert reason == "negative_total_pnl"


def test_window_not_full_profitable_not_off(engine) -> None:
    """3-4 closed trades: window metrics are placeholder zeros (window adapt).

    A profitable sample must not be turned OFF with 'pf20_below_1' - it waits
    for the short window to fill instead."""
    for pnl in ([10.0, -3.0, 8.0], [10.0, -3.0, 8.0, -4.0]):
        m = engine._compute_stability_metrics(_closed_df(pnl))
        assert m["_has_short"] is False
        status, reason = engine._preset_health_status(m)
        assert status == "OBSERVE"
        assert reason == "window_not_full"


def test_window_not_full_losing_still_off(engine) -> None:
    """Negative realized PnL must still turn a 3-4 close preset OFF."""
    m = engine._compute_stability_metrics(_closed_df([-10.0, -3.0, -8.0]))
    status, reason = engine._preset_health_status(m)
    assert status == "OFF"
    assert reason == "negative_total_pnl"


def test_full_window_still_activates(engine) -> None:
    """5 closes fill the short window: the robust override must still fire."""
    m = engine._compute_stability_metrics(_closed_df([10.0, -3.0, 8.0, -4.0, 9.0]))
    assert m["_has_short"] is True
    status, reason = engine._preset_health_status(m)
    assert status == "ACTIVE"
    assert reason == "robust_total_pnl"


def test_negative_guard_is_realized_only(engine) -> None:
    """The negative-pnl guard must use realized PnL, ignoring open unrealized.

    Breakeven realized + profitable opens still reads as breakeven (strict
    <= 0 -> OFF), and +5 realized with losing opens must not be turned OFF."""
    m = engine._compute_stability_metrics(_closed_df([0.0]))
    status, reason = engine._preset_health_status(m, total_pnl=10.0)
    assert status == "OFF"
    assert reason == "negative_total_pnl"

    m2 = engine._compute_stability_metrics(_closed_df([5.0, 0.0, 0.0, 0.0]))
    status2, reason2 = engine._preset_health_status(m2, total_pnl=-40.0)
    assert status2 == "OBSERVE"
    assert reason2 == "window_not_full"


def test_active_with_edge(engine) -> None:
    wins = [12.0, 8.0, 15.0, 9.0, 11.0, 10.0]
    losses = [-3.0, -2.0, -4.0, -2.0, -3.0, -2.0]
    pnl = []
    for win, los in zip(wins, losses):
        pnl.extend([win, los])
    m = engine._compute_stability_metrics(_closed_df(pnl))
    assert m["_insufficient_data"] is False
    status, reason = engine._preset_health_status(m)
    assert status in ("ACTIVE", "WARNING")
    assert reason != ""


def test_score_sane_ranges(engine) -> None:
    wins = [12.0, 8.0, 15.0, 9.0, 11.0, 10.0]
    losses = [-3.0, -2.0, -4.0, -2.0, -3.0, -2.0]
    pnl = []
    for win, los in zip(wins, losses):
        pnl.extend([win, los])
    m = engine._compute_stability_metrics(_closed_df(pnl))
    score = engine._score_from_metrics(m)
    assert math.isfinite(score)
    assert score > 0


def test_concentration_penalty_present(engine) -> None:
    pnl = [90.0, 10.0, 5.0, 3.0, 2.0, 1.0, -5.0, -4.0]
    m = engine._compute_stability_metrics(_closed_df(pnl))
    assert m["profit_concentration"] > MAX_PROFIT_CONCENTRATION
    assert m["_insufficient_data"] is False
    assert m["_win_count"] >= 2


def test_concentration_penalty_skipped_for_single_winner(engine) -> None:
    """One closed win owns 100% of gross profit trivially; the concentration
    penalty must not manufacture a negative score (ACTIVE rows used to read
    score ~ -11 with one closed trade)."""
    m = engine._compute_stability_metrics(_closed_df([65.2]))
    assert m["profit_concentration"] == pytest.approx(1.0)
    assert m["_win_count"] == 1
    score = engine._score_from_metrics(m)
    assert score > 0


def test_concentration_penalty_skipped_when_insufficient(engine) -> None:
    """While insufficient, concentration is irrelevant: forcing a different
    concentration must not move the score (the penalty is skipped)."""
    m = engine._compute_stability_metrics(_closed_df([10.0, -2.0]))
    assert m["_insufficient_data"] is True
    assert m["_win_count"] == 1
    base = engine._score_from_metrics(m)
    same = engine._score_from_metrics({**m, "profit_concentration": 0.1})
    assert base == pytest.approx(same)


def test_concentration_penalty_applies_with_multiple_winners(engine) -> None:
    """With >= 2 winners and a full sample, concentration still penalizes."""
    base = {
        "closed_trades": 5, "pf_20": 2.0, "pf_50": 2.0, "expectancy_20": 10.0,
        "expectancy_50": 10.0, "wr_20": 60.0, "payoff_20": 2.0, "confidence": 0.5,
        "max_dd": 0.0, "current_dd": 0.0, "loss_streak": 0,
        "profit_concentration": 0.90, "total_closed_pnl": 500.0,
        "_has_medium": True, "_insufficient_data": False, "_win_count": 4,
    }
    penalized = engine._score_from_metrics(base)
    unpenalized = engine._score_from_metrics({**base, "profit_concentration": 0.5})
    assert penalized < unpenalized


def test_evaluate_preset_empty(engine) -> None:
    score = engine.evaluate_preset(pd.DataFrame(), "1", "Balanced")
    assert score.raw_score == 0.0
    assert score.closed_trades == 0
    assert score.status == "OBSERVE"


def test_evaluate_preset_fresh_state(engine) -> None:
    df_a = _closed_df([10.0, -2.0, 8.0, -1.0, 9.0, -3.0, 7.0, -2.0])
    first = engine.evaluate_preset(df_a, "a", "A")
    second = engine.evaluate_preset(df_a, "a", "A")
    assert first == second  # deterministic, no state leak

def test_trade_count_constants_env_overridable(monkeypatch) -> None:
    """STABILITY_* trade-count constants honor env vars at import time."""
    import importlib

    import trading_engine.stability.engine as se

    monkeypatch.setenv("STABILITY_MIN_TRADES_ACTIVATE", "1")
    monkeypatch.setenv("STABILITY_MIN_TRADES_FOR_METRICS", "1")
    monkeypatch.setenv("STABILITY_ROLLING_SHORT", "3")
    monkeypatch.setenv("STABILITY_MAX_ALLOWED_LOSS_STREAK", "9")
    se = importlib.reload(se)
    try:
        assert se.STABILITY_MIN_TRADES_ACTIVATE == 1
        assert se.STABILITY_MIN_TRADES_FOR_METRICS == 1
        assert se.ROLLING_SHORT == 3
        assert se.MAX_ALLOWED_LOSS_STREAK == 9
    finally:
        for var in ("STABILITY_MIN_TRADES_ACTIVATE", "STABILITY_MIN_TRADES_FOR_METRICS",
                    "STABILITY_ROLLING_SHORT", "STABILITY_MAX_ALLOWED_LOSS_STREAK"):
            monkeypatch.delenv(var, raising=False)
        importlib.reload(se)  # restore production defaults for other tests


def test_trade_count_constants_defaults_without_env(monkeypatch) -> None:
    import importlib

    import trading_engine.stability.engine as se

    for var in ("STABILITY_MIN_TRADES_ACTIVATE", "STABILITY_MIN_TRADES_FOR_METRICS",
                "STABILITY_ROLLING_SHORT", "STABILITY_MAX_ALLOWED_LOSS_STREAK",
                "STABILITY_MIN_TRADES_OBSERVE"):
        monkeypatch.delenv(var, raising=False)
    se = importlib.reload(se)
    assert se.STABILITY_MIN_TRADES_OBSERVE == 1
    assert se.STABILITY_MIN_TRADES_ACTIVATE == 1  # user-tuned live default
    assert se.STABILITY_MIN_TRADES_FOR_METRICS == 1
    assert se.ROLLING_SHORT == 3  # user-tuned live default
    assert se.MAX_ALLOWED_LOSS_STREAK == 5
