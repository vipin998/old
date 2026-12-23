"""Integration: execution-state ledger publication (the option-bridge file)."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from trading_engine.engine import Application
from trading_engine.models import BacktestConfig


def _config(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31", **overrides
    )


def _write_trades_csv(path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_signals_csv(path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_execution_state_closed_positions(tmp_path) -> None:
    app = Application()
    export_dir = tmp_path / "run"
    export_dir.mkdir()
    _write_trades_csv(export_dir / "trades_1min.csv", [
        {
            "trade_id": "a", "entry_time": "2026-12-21 10:00:00", "entry_price": 25600.0,
            "quantity": 1, "trade_type": "BUY", "exit_time": "2026-12-21 10:05:00",
            "exit_price": 25620.0, "pnl": 20.0, "reason": "Target", "pattern": "Pin Bar",
        },
    ])
    _write_signals_csv(export_dir / "signals_1min.csv", [
        {"datetime": "2026-12-21 10:00:00", "signal": 1, "entry_price": 25600.0},
        {"datetime": "2026-12-21 10:05:00", "signal": 0, "entry_price": 0},
    ])
    winner = {
        "export_dir": str(export_dir),
        "best_tf": "1min",
        "smoothed_score": 42.0,
        "profit_factor": 1.4,
        "total_pnl": 20.0,
        "preset": "10",
        "label": "Quick Profit Lock",
    }
    state_path = app._write_backtest_execution_state(
        str(export_dir), date(2026, 12, 21), _config(), winner=winner,
        state_dir=str(tmp_path),
    )
    assert state_path is not None
    state = json.loads((tmp_path / "execution_state_2026-12-21.json").read_text())
    assert state["closed_positions"][0]["direction"] == "BUY"
    assert state["closed_positions"][0]["realized_pnl"] == 20.0
    assert state["realized_pnl"] == 20.0
    assert state["win_count"] == 1
    assert state["loss_count"] == 0
    assert state["order_count"] == 1
    assert state["signal_info"]["preset"] == "10"


def test_execution_state_open_positions_and_ledger_carry(tmp_path) -> None:
    app = Application()
    export_dir = tmp_path / "run"
    export_dir.mkdir()
    # Disable the stale-open publish window: this test covers carry-forward,
    # not staleness (covered separately).
    cfg = _config(live_feed_open_max_age_minutes=0)
    _write_trades_csv(export_dir / "trades_1min.csv", [
        {
            "trade_id": "a", "entry_time": "2026-12-21 11:00:00", "entry_price": 25600.0,
            "quantity": 1, "trade_type": "SELL", "exit_time": "", "exit_price": "",
            "pnl": 0.0, "reason": "", "pattern": "Breakout",
        },
    ])
    winner = {
        "export_dir": str(export_dir), "best_tf": "1min",
        "smoothed_score": 10.0, "profit_factor": 0.0, "total_pnl": 0.0,
        "preset": "10", "label": "Quick Profit Lock",
    }
    app._write_backtest_execution_state(
        str(export_dir), date(2026, 12, 21), cfg, winner=winner,
        state_dir=str(tmp_path),
    )
    first = json.loads((tmp_path / "execution_state_2026-12-21.json").read_text())
    assert len(first["open_positions"]) == 1
    assert first["open_positions"][0]["direction"] == "SELL"

    # Second write: the trade now closes in the sim; the ledger must carry
    # the position forward and book the close instead of vanishing.
    _write_trades_csv(export_dir / "trades_1min.csv", [
        {
            "trade_id": "a", "entry_time": "2026-12-21 11:00:00", "entry_price": 25600.0,
            "quantity": 1, "trade_type": "SELL", "exit_time": "2026-12-21 11:10:00",
            "exit_price": 25580.0, "pnl": 20.0, "reason": "Target", "pattern": "Breakout",
        },
    ])
    app._write_backtest_execution_state(
        str(export_dir), date(2026, 12, 21), cfg, winner=winner,
        state_dir=str(tmp_path),
    )
    second = json.loads((tmp_path / "execution_state_2026-12-21.json").read_text())
    assert second["open_positions"] == []
    assert len(second["closed_positions"]) == 1
    assert second["closed_positions"][0]["realized_pnl"] == 20.0
    assert second["realized_pnl"] == 20.0


def test_execution_state_stale_open_filtered(tmp_path, monkeypatch) -> None:
    app = Application()
    # Freeze now so the stale-open age filter is deterministic.
    from datetime import datetime

    import trading_engine.utils.timezone as tz

    frozen = datetime(2026, 12, 21, 12, 0, 0).astimezone(tz.IST)
    monkeypatch.setattr(tz, "ist_now", lambda: frozen)
    export_dir = tmp_path / "run"
    export_dir.mkdir()
    _write_trades_csv(export_dir / "trades_1min.csv", [
        {
            "trade_id": "a", "entry_time": "2026-12-21 09:20:00", "entry_price": 25600.0,
            "quantity": 1, "trade_type": "BUY", "exit_time": "", "exit_price": "",
            "pnl": 0.0, "reason": "", "pattern": "Pin Bar",
        },
    ])
    winner = {
        "export_dir": str(export_dir), "best_tf": "1min",
        "smoothed_score": 0.0, "profit_factor": 0.0, "total_pnl": 0.0,
        "preset": "10", "label": "Quick Profit Lock",
    }
    app._write_backtest_execution_state(
        str(export_dir), date(2026, 12, 21),
        _config(live_feed_open_max_age_minutes=10),
        winner=winner, state_dir=str(tmp_path),
    )
    state = json.loads((tmp_path / "execution_state_2026-12-21.json").read_text())
    # Entry fired at 09:20 - outside the 10-minute live publish window.
    assert state["open_positions"] == []


def test_skip_day_state(tmp_path) -> None:
    app = Application()
    winner = {
        "smoothed_score": 0.0, "profit_factor": 0.0, "total_pnl": -33.18,
        "preset": "10", "label": "Quick Profit Lock", "best_tf": "1min",
    }
    app._write_backtest_execution_state(
        str(tmp_path), date(2026, 12, 21), _config(), winner=winner,
        state_dir=str(tmp_path), skip_day=True, skip_reason="negative_winner_pnl",
    )
    state = json.loads((tmp_path / "execution_state_2026-12-21.json").read_text())
    assert state["skipped_day"] is True
    assert state["skip_reason"] == "negative_winner_pnl"
    assert state["open_positions"] == []
    assert state["closed_positions"] == []
    assert state["realized_pnl"] == 0.0


def test_atomic_write_no_tmp_left_behind(tmp_path) -> None:
    app = Application()
    export_dir = tmp_path / "run"
    export_dir.mkdir()
    _write_trades_csv(export_dir / "trades_1min.csv", [])
    winner = {
        "export_dir": str(export_dir), "best_tf": "1min",
        "smoothed_score": 0.0, "profit_factor": 0.0, "total_pnl": 0.0,
        "preset": "10", "label": "Quick Profit Lock",
    }
    app._write_backtest_execution_state(
        str(export_dir), date(2026, 12, 21), _config(), winner=winner,
        state_dir=str(tmp_path),
    )
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert tmp_files == []
    assert (tmp_path / "execution_state_2026-12-21.json").exists()
