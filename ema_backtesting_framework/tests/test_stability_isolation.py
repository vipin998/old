import pandas as pd

from src.stability_engine import (
    StabilityEngineMixin,
    PresetScore,
)


class _StabilityTester(StabilityEngineMixin):
    pass


def _make_trade_df(pnl_list):
    df = pd.DataFrame({
        "pnl": [float(x) for x in pnl_list],
        "exit_time": pd.to_datetime([
            f"2025-01-{str(i + 1).zfill(2)} 10:00:00"
            for i in range(len(pnl_list))
        ]),
    })
    return df


def test_loss_streak_is_pure_function():
    engine = _StabilityTester()
    trades_a = [500, -200, 300, -100, -150, -50]
    trades_b = [100, -300, -200, -400]

    result_a1 = engine._loss_streak(trades_a)
    result_a2 = engine._loss_streak(trades_a)

    assert result_a1 == result_a2

    engine._loss_streak(trades_b)
    result_a3 = engine._loss_streak(trades_a)

    assert result_a1 == result_a3


def test_compute_stability_metrics_isolated():
    engine = _StabilityTester()

    df_a = _make_trade_df([500, -200, 300, -100, -150, -50, 200, 100, -50, 80])
    df_b = _make_trade_df([-300, -200, -400, 100, -500])

    m_a1 = engine._compute_stability_metrics(df_a)
    m_a2 = engine._compute_stability_metrics(df_a)

    assert m_a1 == m_a2

    engine._compute_stability_metrics(df_b)
    m_a3 = engine._compute_stability_metrics(df_a)

    assert m_a1 == m_a3


def test_preset_evaluation_state_isolation():
    engine = _StabilityTester()

    df_a = _make_trade_df([500, -200, 300, -100, -150, -50, 200, 100, -50, 80])
    df_b = _make_trade_df([-300, -200, -400, 100, -500])

    score_a1 = engine.evaluate_preset(df_a, "A", "Preset A")
    score_a2 = engine.evaluate_preset(df_a, "A", "Preset A")

    assert score_a1 == score_a2

    engine.evaluate_preset(df_b, "B", "Preset B")
    score_a3 = engine.evaluate_preset(df_a, "A", "Preset A")

    assert score_a1 == score_a3


def test_empty_preset_gets_zero_loss_streak():
    engine = _StabilityTester()
    df_empty = pd.DataFrame()

    score = engine.evaluate_preset(df_empty, "X", "Empty")
    assert score.loss_streak == 0
    assert score.closed_trades == 0


def test_preset_score_is_frozen():
    score = PresetScore(
        preset="1", label="Test", raw_score=10.0, status="ACTIVE",
        status_reason="ok", closed_trades=5, pf_20=1.5, pf_50=1.2,
        wr_20=60.0, expectancy_20=50.0, expectancy_50=40.0,
        payoff_20=2.0, max_dd=100.0, current_dd=20.0,
        loss_streak=1, longest_loss_streak=3,
        confidence=0.5, profit_concentration=0.4, total_closed_pnl=500.0,
    )

    try:
        score.raw_score = 99.0
        assert False, "Should have raised FrozenInstanceError"
    except Exception:
        pass

    assert score.raw_score == 10.0


def test_loss_streak_detection():
    engine = _StabilityTester()

    streak_0 = engine._loss_streak([100, -50, 200])
    assert streak_0 == 0

    streak_1 = engine._loss_streak([100, -50, -30])
    assert streak_1 == 2

    streak_2 = engine._loss_streak([-10, -20, -30])
    assert streak_2 == 3

    streak_3 = engine._loss_streak([-10, 50, -30, -40])
    assert streak_3 == 2

    streak_4 = engine._loss_streak([])
    assert streak_4 == 0


def test_preset_evaluation_with_insufficient_data():
    engine = _StabilityTester()
    df = _make_trade_df([500, -200, 300])

    score = engine.evaluate_preset(df, "C", "Few Trades")
    assert score.closed_trades == 3


def test_health_status_off_on_negative_pnl_before_metrics_minimum():
    """A losing preset must go OFF even when the sample is below
    STABILITY_MIN_TRADES_FOR_METRICS (regression: losing presets used to stay
    OBSERVE/'insufficient_data' forever)."""
    engine = _StabilityTester()
    metrics = engine._compute_stability_metrics(_make_trade_df([-17.73, -16.13, -14.57]))
    assert metrics["_insufficient_data"] is True  # 3 trades < metrics minimum

    status, reason = engine._preset_health_status(metrics)
    assert status == "OFF"
    assert reason == "negative_total_pnl"


def test_health_status_keeps_insufficient_for_profitable_small_sample():
    engine = _StabilityTester()
    metrics = engine._compute_stability_metrics(_make_trade_df([500, -200, 300]))
    assert metrics["_insufficient_data"] is True

    status, reason = engine._preset_health_status(metrics)
    assert status == "OBSERVE"
    assert reason == "insufficient_data"


def test_preset_score_avg_pnl():
    score = PresetScore(
        preset="2", label="Avg", raw_score=5.0, status="ACTIVE",
        status_reason="ok", closed_trades=4, pf_20=1.5, pf_50=1.2,
        wr_20=50.0, expectancy_20=10.0, expectancy_50=5.0,
        payoff_20=1.0, max_dd=50.0, current_dd=10.0,
        loss_streak=0, longest_loss_streak=2,
        confidence=0.3, profit_concentration=0.5, total_closed_pnl=400.0,
    )
    assert score.avg_pnl == 100.0

    score_zero = PresetScore(
        preset="3", label="ZeroTrades", raw_score=0.0, status="OBSERVE",
        status_reason="no_data", closed_trades=0, pf_20=0.0, pf_50=0.0,
        wr_20=0.0, expectancy_20=0.0, expectancy_50=0.0,
        payoff_20=0.0, max_dd=0.0, current_dd=0.0,
        loss_streak=0, longest_loss_streak=0,
        confidence=0.0, profit_concentration=1.0, total_closed_pnl=0.0,
    )
    assert score_zero.avg_pnl == 0.0


def test_preset_score_to_dict():
    score = PresetScore(
        preset="4", label="Dict", raw_score=7.5, status="WARNING",
        status_reason="test", closed_trades=3, pf_20=1.1, pf_50=0.9,
        wr_20=33.0, expectancy_20=-5.0, expectancy_50=-10.0,
        payoff_20=0.5, max_dd=200.0, current_dd=50.0,
        loss_streak=2, longest_loss_streak=4,
        confidence=0.2, profit_concentration=0.7, total_closed_pnl=-100.0,
    )
    d = score.to_dict()
    assert isinstance(d, dict)
    assert d["preset"] == "4"
    assert d["avg_pnl"] == score.avg_pnl
    assert d["raw_score"] == 7.5
