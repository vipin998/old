import numpy as np
import pandas as pd

from src.models.backtest_config import BacktestConfig
from src.strategies.regime_detector import compute_regime_features
from src.ui.input_handler import apply_preset_feature_overrides


def _make_bars(n=400, drift=0.0, start="2026-11-11 09:15"):
    times = pd.date_range(start, periods=n, freq="1min", tz="Asia/Kolkata")
    base = 25000.0 + np.arange(n) * drift
    noise = np.sin(np.arange(n) / 7.0) * 2.0
    close = base + noise
    open_ = close - drift * 0.4
    high = np.maximum(open_, close) + 3.0
    low = np.minimum(open_, close) - 3.0
    return pd.DataFrame({
        "datetime": times,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1000.0),
    })


def test_regime_columns_and_trend_direction():
    data = _make_bars(n=400, drift=-0.5)
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-11",
        end_date="2026-11-11",
        timeframe="1min",
        regime_detection_enabled=True,
    )
    result = compute_regime_features(data, cfg)

    for col in ("regime", "regime_dir", "regime_adx", "regime_gap_atr",
                "regime_valid", "exec_adx", "exec_gap_atr", "session_mean",
                "orb_high", "orb_low"):
        assert col in result.columns

    valid = result[result["regime_valid"]]
    assert not valid.empty
    assert int(valid["regime_dir"].iloc[-1]) == -1
    assert valid["regime"].iloc[-1] == "TREND_DOWN"


def test_regime_input_is_not_mutated():
    data = _make_bars(n=300, drift=0.0)
    original = data.copy()
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-11",
        end_date="2026-11-11",
        timeframe="1min",
        regime_detection_enabled=True,
    )
    compute_regime_features(data, cfg)
    pd.testing.assert_frame_equal(data, original)


def test_flat_market_classifies_as_range():
    data = _make_bars(n=400, drift=0.0)
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-11",
        end_date="2026-11-11",
        timeframe="1min",
        regime_detection_enabled=True,
    )
    result = compute_regime_features(data, cfg)
    valid = result[result["regime_valid"]]
    assert not valid.empty
    assert "RANGE" in set(valid["regime"])


def test_preset_32_enables_trend_engine():
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-11",
        end_date="2026-11-11",
    )
    cfg = apply_preset_feature_overrides(cfg, "32")
    assert cfg.regime_detection_enabled is True
    assert cfg.trend_engine_enabled is True
    assert cfg.regime_scalp_only_in_range is True
    assert cfg.regime_require_valid_entry is True
    assert cfg.max_same_direction_losses == 2
