"""Integration smoke test: live repository -> TimeframeOptimizer -> reports."""

import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.application import Application
from src.models import BacktestConfig, TimeFrame
from src.services.ist_timezone import IST


class FakeLiveRepository:
    def __init__(self, bars_1m):
        self.bars = bars_1m

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        from src.services.timeframe_optimizer import TimeframeOptimizer
        start = pd.Timestamp(from_date).tz_localize(IST)
        end = pd.Timestamp(to_date).tz_localize(IST) + pd.Timedelta(days=1)
        df = self.bars[(self.bars["datetime"] >= start) & (self.bars["datetime"] < end)]
        df = df.reset_index(drop=True)
        if int(interval) == 1:
            return df
        return TimeframeOptimizer(None, None)._resample(df, f"{int(interval)}min")

    def fetch_daily(self, from_date, to_date, config=None):
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])


def _synthetic_bars(days=2):
    rows = []
    today = datetime.now().date()
    for day_offset in range(days, 0, -1):
        day = today - timedelta(days=day_offset)
        for minute in range(375):
            ts = pd.Timestamp(day).tz_localize(IST) + pd.Timedelta(
                hours=9, minutes=15 + minute
            )
            base = 100.0 + minute * 0.01 + day_offset
            rows.append({
                "datetime": ts,
                "open": base,
                "high": base + 0.5,
                "low": base - 0.5,
                "close": base + 0.2,
                "volume": 1000 + minute,
                "volume_quality": 1.0,
            })
    return pd.DataFrame(rows)


def test_live_iteration_runs_full_pipeline(tmp_path):
    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M1, TimeFrame.M5],
        run_plan="single",
        min_trades_for_ranking=1,
        preset_key="1",
        preset_label="Balanced",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    result = app._run_live_feed_iteration(
        config, FakeLiveRepository(bars), str(tmp_path), 1
    )

    assert result["error"] == ""
    run_dir = result["run_dir"]
    for name in (
        "timeframe_optimization.csv",
        "signals_1min.csv",
        "signals_5min.csv",
        "latest_values.csv",
        "open_positions.csv",
    ):
        assert os.path.isfile(os.path.join(run_dir, name)), name
    assert os.path.isfile(os.path.join(tmp_path, "live_feed_run.log"))
    from src.services.ist_timezone import ist_today
    state_path = os.path.join(str(tmp_path), f"execution_state_{ist_today().isoformat()}.json")
    assert os.path.isfile(state_path)
    import json
    with open(state_path) as fh:
        state = json.load(fh)
    assert set(state) >= {"executed_signals", "open_positions", "closed_positions"}


def test_live_all_presets_iteration(tmp_path):
    import glob

    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)
    out_dir = tmp_path / "all_presets"
    app._run_all_presets(
        config,
        live_mode=True,
        per_scan_side_effects=False,
        base_dir_override=str(out_dir),
        state_dir_override=str(tmp_path),
    )
    assert glob.glob(os.path.join(str(out_dir), "preset_comparison_*.csv"))
    assert os.path.isfile(os.path.join(str(tmp_path), "preset_stability_state_"
                                       + datetime.now().strftime("%Y%m%d") + ".csv"))


def test_live_all_presets_iteration_writes_execution_state(tmp_path, monkeypatch):
    from src.services.ist_timezone import ist_today

    # Gate disabled so this plumbing test does not depend on synthetic edge.
    monkeypatch.setenv("LIVE_MIN_PROFIT_FACTOR", "0")
    monkeypatch.setenv("LIVE_MIN_SMOOTHED_SCORE", "0")
    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        run_all_presets=True,
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)
    result = app._run_live_feed_iteration(config, FakeLiveRepository(bars), str(tmp_path), 1)

    assert result["error"] == ""
    assert os.path.isfile(
        os.path.join(str(tmp_path), f"execution_state_{ist_today().isoformat()}.json")
    )


def _lock_test_config(bars):
    return BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        run_all_presets=True,
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )


def test_live_winner_lock_freezes_winner(tmp_path, monkeypatch):
    """After LIVE_WINNER_LOCK_SCANS #1 finishes, the winner (preset + tf) is
    frozen: the comparison CSV row 0 and execution_state stay on the locked
    preset for the rest of the session."""
    import glob
    import json

    from src.services.ist_timezone import ist_today

    monkeypatch.setenv("LIVE_WINNER_LOCK_SCANS", "2")
    bars = _synthetic_bars()
    config = _lock_test_config(bars)
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)

    lock_path = os.path.join(
        str(tmp_path), f"live_winner_lock_{datetime.now().strftime('%Y%m%d')}.json"
    )

    def latest_comparison():
        files = sorted(glob.glob(os.path.join(str(tmp_path), "run_*", "preset_comparison_*.csv")))
        assert files, "no comparison CSV written"
        return pd.read_csv(files[-1], comment="#")

    # Scan 1: no lock yet.
    app._run_live_feed_iteration(config, FakeLiveRepository(bars), str(tmp_path), 1)
    assert not os.path.isfile(lock_path)
    df = latest_comparison()
    first_winner = str(df.iloc[0]["preset"])

    # Scan 2: second #1 finish -> lock created and enforced in this scan.
    app._run_live_feed_iteration(config, FakeLiveRepository(bars), str(tmp_path), 2)
    assert os.path.isfile(lock_path)
    with open(lock_path) as fh:
        lock = json.load(fh)
    assert not lock.get("released")
    assert lock["preset"] == first_winner
    assert lock["best_tf"]
    df = latest_comparison()
    assert str(df.iloc[0]["preset"]) == lock["preset"]
    assert df.iloc[0]["best_tf"] == lock["best_tf"]
    assert str(df.iloc[0]["locked"]) == "True"

    state_path = os.path.join(
        str(tmp_path), f"execution_state_{ist_today().isoformat()}.json"
    )
    with open(state_path) as fh:
        state = json.load(fh)
    assert state["signal_info"]["preset"] == lock["preset"]
    assert state["signal_info"]["best_tf"] == lock["best_tf"]
    assert state["signal_info"]["locked"] is True

    # Scan 3: winner stays frozen.
    app._run_live_feed_iteration(config, FakeLiveRepository(bars), str(tmp_path), 3)
    df = latest_comparison()
    assert str(df.iloc[0]["preset"]) == lock["preset"]
    assert df.iloc[0]["best_tf"] == lock["best_tf"]
    assert str(df.iloc[0]["locked"]) == "True"


def test_live_winner_manual_lock_presets_tf(tmp_path, monkeypatch):
    """LIVE_LOCK_PRESET + LIVE_LOCK_TF pin a preset/timeframe from scan 1."""
    import glob
    import json

    monkeypatch.setenv("LIVE_LOCK_PRESET", "4")
    monkeypatch.setenv("LIVE_LOCK_TF", "15min")
    bars = _synthetic_bars()
    config = _lock_test_config(bars)
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)

    app._run_live_feed_iteration(config, FakeLiveRepository(bars), str(tmp_path), 1)

    files = sorted(glob.glob(os.path.join(str(tmp_path), "run_*", "preset_comparison_*.csv")))
    df = pd.read_csv(files[-1], comment="#")
    assert str(df.iloc[0]["preset"]) == "4"
    assert df.iloc[0]["best_tf"] == "15min"
    assert str(df.iloc[0]["locked"]) == "True"

    lock_path = os.path.join(
        str(tmp_path), f"live_winner_lock_{datetime.now().strftime('%Y%m%d')}.json"
    )
    with open(lock_path) as fh:
        lock = json.load(fh)
    assert lock["mode"] == "manual"
    assert lock["preset"] == "4"
    assert lock["best_tf"] == "15min"


def test_trigger_bar_alignment():
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-11-09", end_date="2026-11-10")
    ts = lambda hhmm: pd.Timestamp(f"2026-11-10 {hhmm}").tz_localize(IST)

    assert Application._is_live_trigger_bar(ts("09:15"), 1, cfg) is True
    assert Application._is_live_trigger_bar(ts("09:19"), 5, cfg) is True
    assert Application._is_live_trigger_bar(ts("09:20"), 5, cfg) is False
    assert Application._is_live_trigger_bar(ts("09:29"), 15, cfg) is True
    assert Application._is_live_trigger_bar(ts("09:30"), 15, cfg) is False
def test_exec_state_clears_stale_open_positions(tmp_path):
    """Stale execution files must never keep showing a phantom open
    position: when the helper is called it clears open_positions but keeps
    the closed-position history."""
    import json

    path = os.path.join(str(tmp_path), "execution_state_2026-12-01.json")
    data = {
        "open_positions": [{"direction": "BUY", "entry_price": 26076.3,
                            "created_at": "2026-12-01 09:30:00"}],
        "closed_positions": [{"direction": "BUY", "exit_reason": "Stop loss"}],
        "realized_pnl": -112.3,
    }
    with open(path, "w") as f:
        json.dump(data, f)

    assert Application._exec_state_clear_stale_open(path) is True
    with open(path) as f:
        reloaded = json.load(f)
    assert reloaded["open_positions"] == []
    assert len(reloaded["closed_positions"]) == 1  # history preserved

    # Second call: nothing open left -> no rewrite.
    assert Application._exec_state_clear_stale_open(path) is False

    # Missing file -> False.
    assert Application._exec_state_clear_stale_open(
        os.path.join(str(tmp_path), "nope.json")) is False


def _exec_state_file(tmp_path, day):
    return os.path.join(str(tmp_path), f"execution_state_{day.isoformat()}.json")


def _write_exec_state(path, open_positions=(), closed_positions=()):
    import json
    data = {
        "open_positions": list(open_positions),
        "closed_positions": list(closed_positions),
        "realized_pnl": 0.0,
    }
    with open(path, "w") as f:
        json.dump(data, f)


def test_exec_state_stale_clearing_end_to_end(tmp_path):
    """_write_backtest_execution_state must clear phantom open_positions when
    there is no winner / no trades, and overwrite normally with a winner."""
    import json
    from datetime import date as _date

    app = Application()
    day = _date(2026, 12, 1)
    state_path = _exec_state_file(tmp_path, day)
    config = BacktestConfig(symbol="NIFTY", start_date="2026-11-25",
                            end_date="2026-12-01")

    # --- Scenario A: no ACTIVE winner -> stale open_positions cleared.
    _write_exec_state(state_path, open_positions=[{
        "direction": "BUY", "entry_price": 26076.3,
        "entry_time": "2026-12-01 09:30:00", "label": "Legacy RR=2",
        "best_tf": "5min", "created_at": "2026-12-01 09:30:00",
    }], closed_positions=[{"direction": "BUY", "exit_reason": "Stop loss"}])
    app._write_backtest_execution_state(
        str(tmp_path), day, config, winner=None, state_dir=str(tmp_path))
    with open(state_path) as f:
        after = json.load(f)
    assert after["open_positions"] == []                       # phantom gone
    assert len(after["closed_positions"]) == 1                 # history kept

    # --- Scenario B: winner exists but has no trades -> also cleared.
    _write_exec_state(state_path, open_positions=[{
        "direction": "BUY", "entry_price": 26076.3,
        "entry_time": "2026-12-01 09:30:00", "label": "Legacy RR=2",
        "best_tf": "5min",
    }])
    empty_dir = os.path.join(str(tmp_path), "no_trades")
    os.makedirs(empty_dir, exist_ok=True)
    app._write_backtest_execution_state(
        str(tmp_path), day, config,
        winner={"export_dir": empty_dir, "best_tf": "5min",
                "label": "Legacy RR=2", "preset": "4"},
        state_dir=str(tmp_path))
    with open(state_path) as f:
        after = json.load(f)
    assert after["open_positions"] == []

    # --- Scenario C: winner with a closed trade -> normal overwrite.
    trade_dir = os.path.join(str(tmp_path), "trades")
    os.makedirs(trade_dir, exist_ok=True)
    with open(os.path.join(trade_dir, "trades_5min.csv"), "w") as f:
        f.write(
            "trade_type,entry_price,pnl,exit_time,exit_price,quantity,"
            "entry_time,pattern,reason\n"
            "BUY,26076.3,-109.95,2026-12-01 10:05:00,25964.0,1,"
            "2026-12-01 09:30:00,Breakout,Stop loss\n"
        )
    app._write_backtest_execution_state(
        str(tmp_path), day, config,
        winner={"export_dir": trade_dir, "best_tf": "5min",
                "label": "Legacy RR=2", "preset": "4",
                "smoothed_score": 1.0, "profit_factor": 1.0, "total_pnl": 1.0},
        state_dir=str(tmp_path))
    with open(state_path) as f:
        after = json.load(f)
    assert len(after["closed_positions"]) == 1
    closed = after["closed_positions"][0]
    assert closed["exit_reason"] == "Stop loss"
    assert closed["exit_time"] == "2026-12-01 10:05:00"
    assert closed["entry_price"] == 26076.3
