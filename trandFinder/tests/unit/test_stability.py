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
