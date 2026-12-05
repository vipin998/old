from datetime import datetime

import pandas as pd

from src.models import BacktestConfig, Trade, TradeType
from src.services.backtest_service import BacktestService
from src.services.trade_executor import TradeExecutor


class _FakeRepo:
    def place_order(self, **kwargs):
        return {}

    def cancel_order(self, oid):
        pass

    def get_order_status(self, oid):
        return {}


def _executor(tmp_path, monkeypatch, **overrides):
    monkeypatch.setenv("EXECUTION_MODE", "paper")
    monkeypatch.delenv("EXEC_MAX_SAME_DIRECTION_LOSSES", raising=False)
    monkeypatch.delenv("EXEC_DIRECTION_LOCK_MINUTES", raising=False)
    defaults = dict(
        symbol="NIFTY",
        start_date="2026-11-23",
        end_date="2026-11-23",
        max_same_direction_losses=2,
        direction_lock_minutes=60,
    )
    defaults.update(overrides)
    cfg = BacktestConfig(**defaults)
    return TradeExecutor(_FakeRepo(), state_dir=str(tmp_path / "state"), config=cfg)


def _signals(sig, dt="2026-11-23 11:46:00", entry=25555.6):
    if sig == 1:
        sl, target = entry - 20.0, entry + 40.0
    else:
        sl, target = entry + 20.0, entry - 40.0
    return pd.DataFrame([{
        "datetime": dt,
        "signal": sig,
        "entry_price": entry,
        "stop_loss": sl,
        "target": target,
        "pattern": "Strong Trend",
        "high": entry + 5.0,
        "low": entry - 5.0,
    }])


def _winner():
    return {
        "smoothed_score": 56.0,
        "profit_factor": 2.0,
        "total_pnl": 41.38,
        "preset": "14",
        "label": "Ultra Tight Scalp",
        "best_tf": "1min",
        "size_multiplier": 1.0,
        "status": "ACTIVE",
    }


def test_two_same_direction_losses_lock_only_that_direction(tmp_path, monkeypatch):
    ex = _executor(tmp_path, monkeypatch)

    ex._register_direction_result("SELL", -8.84, "2026-11-23 11:01:00")
    assert ex._direction_locked("SELL", "2026-11-23 11:30:00") is False

    ex._register_direction_result("SELL", -8.59, "2026-11-23 11:41:00")
    assert ex._direction_locked("SELL", "2026-11-23 11:46:00") is True
    assert ex._direction_locked("SELL", "2026-11-23 12:42:00") is False
    assert ex._direction_locked("BUY", "2026-11-23 11:46:00") is False


def test_lock_blocks_same_direction_entries_and_allows_the_other_side(tmp_path, monkeypatch):
    ex = _executor(tmp_path, monkeypatch)
    ex._register_direction_result("SELL", -8.84, "2026-11-23 11:01:00")
    ex._register_direction_result("SELL", -8.59, "2026-11-23 11:41:00")

    blocked = ex._check_new_signals(_winner(), _signals(-1))
    assert not any(a.get("type") in ("order", "pending_signal") for a in blocked)
    assert any(
        s.get("blocked") == "direction_lock"
        for s in ex._state.get("executed_signals", [])
        if isinstance(s, dict)
    )

    allowed = ex._check_new_signals(_winner(), _signals(1, dt="2026-11-23 11:47:00"))
    assert any(a.get("type") == "order" and a.get("direction") == "BUY" for a in allowed)


def test_a_win_resets_the_same_direction_streak(tmp_path, monkeypatch):
    ex = _executor(tmp_path, monkeypatch)
    ex._register_direction_result("BUY", -10.0, "2026-11-26 11:02:00")
    ex._register_direction_result("BUY", 59.1, "2026-11-26 11:20:00")
    ex._register_direction_result("BUY", -10.0, "2026-11-26 11:40:00")
    assert ex._direction_locked("BUY", "2026-11-26 11:45:00") is False


def test_lock_is_disabled_when_threshold_is_zero(tmp_path, monkeypatch):
    ex = _executor(tmp_path, monkeypatch, max_same_direction_losses=0)
    ex._register_direction_result("SELL", -10.0, "2026-11-23 11:01:00")
    ex._register_direction_result("SELL", -10.0, "2026-11-23 11:02:00")
    assert ex._direction_locked("SELL", "2026-11-23 11:03:00") is False


def _closed(direction, entry, exit_price, entry_time, exit_time):
    return Trade(
        entry_time=datetime.fromisoformat(entry_time),
        entry_price=entry,
        quantity=1,
        trade_type=direction,
        exit_time=datetime.fromisoformat(exit_time),
        exit_price=exit_price,
    )


def test_backtest_lock_uses_closed_same_direction_trades():
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-23",
        end_date="2026-11-23",
        max_same_direction_losses=2,
        direction_lock_minutes=60,
    )
    trades = [
        _closed(TradeType.SELL, 25553.15, 25561.99, "2026-11-23 11:01:00", "2026-11-23 11:07:00"),
        _closed(TradeType.SELL, 25598.10, 25556.71, "2026-11-23 11:37:00", "2026-11-23 11:40:00"),
        _closed(TradeType.SELL, 25555.60, 25564.19, "2026-11-23 11:41:00", "2026-11-23 11:43:00"),
        _closed(TradeType.SELL, 25551.05, 25510.89, "2026-11-23 11:46:00", "2026-11-23 11:59:00"),
        _closed(TradeType.SELL, 25507.00, 25514.68, "2026-11-23 12:00:00", "2026-11-23 12:01:00"),
        _closed(TradeType.SELL, 25504.65, 25512.20, "2026-11-23 12:02:00", "2026-11-23 12:03:00"),
    ]

    now = datetime.fromisoformat("2026-11-23 12:05:00")
    assert BacktestService._direction_loss_lock_active(trades, TradeType.SELL, now, cfg) is True
    assert BacktestService._direction_loss_lock_active(trades, TradeType.BUY, now, cfg) is False

    after = datetime.fromisoformat("2026-11-23 13:04:00")
    assert BacktestService._direction_loss_lock_active(trades, TradeType.SELL, after, cfg) is False


def test_backtest_lock_resets_after_a_win():
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-23",
        end_date="2026-11-23",
        max_same_direction_losses=2,
        direction_lock_minutes=60,
    )
    trades = [
        _closed(TradeType.BUY, 25836.35, 25822.75, "2026-11-26 09:54:00", "2026-11-26 09:56:00"),
        _closed(TradeType.BUY, 25856.05, 25915.15, "2026-11-26 10:16:00", "2026-11-26 10:30:00"),
        _closed(TradeType.BUY, 25951.40, 25940.15, "2026-11-26 11:02:00", "2026-11-26 11:06:00"),
    ]
    now = datetime.fromisoformat("2026-11-26 11:08:00")
    assert BacktestService._direction_loss_lock_active(trades, TradeType.BUY, now, cfg) is False
