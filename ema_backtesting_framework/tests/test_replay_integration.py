"""Integration smoke tests for historical replay mode."""

import glob
import os
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.repositories as repositories
import src.repositories.live_feed_repository as live_feed_repository
from src.application import Application
from src.models import BacktestConfig, TimeFrame
from src.services.ist_timezone import IST
from src.services.replay_clock import RealClock


REPLAY_DATE = date(2026, 11, 13)


def _replay_bars(minutes=20):
    start = pd.Timestamp(f"{REPLAY_DATE} 09:15").tz_localize(IST)
    rows = []
    for m in range(minutes):
        base = 100.0 + m * 0.05
        rows.append({
            "datetime": start + pd.Timedelta(minutes=m),
            "open": base,
            "high": base + 0.4,
            "low": base - 0.4,
            "close": base + 0.2,
            "volume": 1000 + m,
            "volume_quality": 1.0,
        })
    return pd.DataFrame(rows)


class FakeHistorical:
    def __init__(self, replay_bars):
        self.replay_bars = replay_bars
        self.intraday_calls = []
        self.daily_calls = []

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        self.intraday_calls.append((str(from_date), str(to_date), int(interval)))
        if str(from_date) <= REPLAY_DATE.isoformat() <= str(to_date):
            return self.replay_bars.copy()
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    def fetch_daily(self, from_date, to_date, config=None):
        self.daily_calls.append((str(from_date), str(to_date)))
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])


def _config():
    return BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-08",
        end_date=REPLAY_DATE.isoformat(),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M1],
        run_plan="single",
        min_trades_for_ranking=1,
        preset_key="1",
        preset_label="Balanced",
        replay_enabled=True,
        replay_date=REPLAY_DATE.isoformat(),
        replay_speed=0.0,
        replay_start_time="09:15",
        replay_end_time="09:35",
        live_feed_mode="snapshot",
        live_feed_trigger_tf="1min",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
        live_feed_include_warmup_trades=False,
        nse_holidays_path="config/does_not_exist.csv",
        stability_state_isolation_test=False,
    )


def test_live_feed_replay_writes_run_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    monkeypatch.setattr(live_feed_repository, "DhanRepository", lambda: fake)

    app = Application()
    app.run_live_feed_backtest(_config())

    root = os.path.join(str(tmp_path), "exports", "replay_20261113", "feed_backtest")
    assert os.path.isdir(root)
    runs = glob.glob(os.path.join(root, "run_*"))
    assert runs, "replay produced no run directory"
    assert glob.glob(os.path.join(runs[0], "timeframe_optimization.csv"))
    assert os.path.isfile(os.path.join(root, "live_feed_session_summary.csv"))
    assert os.path.isfile(os.path.join(root, "replay_session_summary.csv"))
    assert os.path.isfile(os.path.join(root, "source_bars_1m.csv"))
    assert isinstance(app._clock, RealClock)


def test_tick_replay_without_recorded_data_falls_back_to_rest_bars(tmp_path, monkeypatch):
    """Ticks mode with no recorded live session must fall back to REST bars
    instead of dying with zero bars and no outputs."""
    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    monkeypatch.setattr(live_feed_repository, "DhanRepository", lambda: fake)

    from dataclasses import replace
    cfg = replace(_config(), replay_mode="ticks", replay_ticks_path="")

    app = Application()
    app.run_live_feed_backtest(cfg)

    root = os.path.join(str(tmp_path), "exports", "replay_20261113", "feed_backtest")
    assert os.path.isfile(os.path.join(root, "live_feed_session_summary.csv"))
    runs = glob.glob(os.path.join(root, "run_*"))
    assert runs, "replay produced no run directory after REST bars fallback"
    with open(os.path.join(root, "live_feed_run.log"), encoding="utf-8") as fh:
        log = fh.read()
    assert "falling back to REST bars" in log
    assert isinstance(app._clock, RealClock)


def test_tick_replay_wrong_date_ticks_path_falls_back(tmp_path, monkeypatch):
    """A ticks path pointing at another day's feed must not be used blindly:
    with no per-date recorded data the session falls back to REST bars."""
    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    monkeypatch.setattr(live_feed_repository, "DhanRepository", lambda: fake)

    other_day_ticks = tmp_path / "ticks_20261203.csv"
    other_day_ticks.write_text(
        "recv_ts_ist,exchange_ts,ltp,volume_cum,packet_type\n"
        "2026-12-03 09:15:00+05:30,2026-12-03 09:15:00+05:30,100.0,0.0,Quote Data\n",
        encoding="utf-8",
    )

    from dataclasses import replace
    cfg = replace(_config(), replay_mode="ticks",
                  replay_ticks_path=str(other_day_ticks))

    app = Application()
    app.run_live_feed_backtest(cfg)

    root = os.path.join(str(tmp_path), "exports", "replay_20261113", "feed_backtest")
    runs = glob.glob(os.path.join(root, "run_*"))
    assert runs, "replay produced no run directory after REST bars fallback"
    with open(os.path.join(root, "live_feed_run.log"), encoding="utf-8") as fh:
        log = fh.read()
    assert "falling back to REST bars" in log
    assert isinstance(app._clock, RealClock)


def test_replay_uses_shared_live_feed_session_loop(tmp_path, monkeypatch):
    """Replay must execute the same session loop as the live feed backtest."""
    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    monkeypatch.setattr(live_feed_repository, "DhanRepository", lambda: fake)

    app = Application()
    seen = {}
    original = app._run_live_feed_session

    def spy(cfg, repo, store, driver, session_dir, logger, snapshot_mode):
        seen["driver"] = type(driver).__name__
        seen["snapshot"] = snapshot_mode
        return original(cfg, repo, store, driver, session_dir, logger, snapshot_mode)

    monkeypatch.setattr(app, "_run_live_feed_session", spy)
    app.run_live_feed_backtest(_config())

    assert seen["driver"] == "ReplayFeedDriver"
    assert seen["snapshot"] is True


def test_live_feed_incremental_replay_fires_trigger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    monkeypatch.setattr(live_feed_repository, "DhanRepository", lambda: fake)

    cfg = _config()
    from dataclasses import replace
    cfg = replace(cfg, live_feed_mode="incremental", live_feed_trigger_tf="5min")

    app = Application()
    app.run_live_feed_backtest(cfg)

    root = os.path.join(str(tmp_path), "exports", "replay_20261113", "feed_backtest")
    summary = pd.read_csv(os.path.join(root, "live_feed_session_summary.csv"))
    assert "incremental" in summary["mode"].astype(str).tolist()
    assert isinstance(app._clock, RealClock)


def test_replay_interval_cadence_reduces_runs(tmp_path, monkeypatch):
    """A 10-minute recompute cadence must not run the pipeline every minute."""
    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    monkeypatch.setattr(live_feed_repository, "DhanRepository", lambda: fake)

    from dataclasses import replace

    cfg = replace(
        _config(),
        live_feed_mode="incremental",
        live_feed_trigger_tf="1min",
        live_feed_recompute_on="interval",
        live_feed_recompute_interval_sec=600,
        replay_end_time="09:35",
    )

    app = Application()
    app.run_live_feed_backtest(cfg)

    root = os.path.join(str(tmp_path), "exports", "replay_20261113", "feed_backtest")
    summary = pd.read_csv(os.path.join(root, "live_feed_session_summary.csv"))
    incremental = summary[summary["mode"].astype(str) == "incremental"]
    # 20 one-minute bars with a 10-minute cadence -> at most 2 runs, not 19.
    assert 1 <= len(incremental) <= 2
    assert isinstance(app._clock, RealClock)


def _scanner_config():
    return BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-08",
        end_date=REPLAY_DATE.isoformat(),
        data_source="dhan_replay",
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M1],
        run_plan="single",
        min_trades_for_ranking=1,
        preset_key="1",
        preset_label="Balanced",
        replay_enabled=True,
        replay_date=REPLAY_DATE.isoformat(),
        replay_speed=0.0,
        replay_start_time="09:20",
        replay_end_time="09:35",
        replay_step_minutes=1000,
        pre_backtest_data_validation=False,
        stability_state_isolation_test=False,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
        nse_holidays_path="config/does_not_exist.csv",
    )


def test_live_scanner_replay_runs_one_scan(tmp_path, monkeypatch):
    from src.repositories.as_of_repository import AsOfHistoricalRepository

    monkeypatch.chdir(tmp_path)
    fake = FakeHistorical(_replay_bars())
    cfg = _scanner_config()
    repo = AsOfHistoricalRepository(fake, cfg)
    app = Application()
    app.container._replay_repository = repo

    app.run_live_scanner_replay(cfg, execution_mode=False)

    scan_dir = os.path.join(str(tmp_path), "exports", "replay_20261113", "scanner", "scan_0920")
    assert os.path.isdir(scan_dir)
    assert os.path.isfile(os.path.join(scan_dir, "timeframe_optimization.csv"))
    assert isinstance(app._clock, RealClock)


def test_feed_replay_uses_same_gradual_plan_as_backtesting(tmp_path, monkeypatch):
    """Replay must dispatch run_plan exactly like the historical backtester."""
    app = Application()
    called = {}

    def fake_gradual(optimizer, config, **kwargs):
        called["plan"] = "gradual"
        called["kwargs"] = kwargs
        return {
            "summary_df": pd.DataFrame(),
            "trades_by_tf": {},
            "best": {},
            "export_dir": str(tmp_path),
            "config": config,
        }

    def fake_single(*args, **kwargs):
        called["plan"] = "single"
        return pd.DataFrame(), pd.DataFrame(), {}

    monkeypatch.setattr(app, "_run_gradual", fake_gradual)
    monkeypatch.setattr(app, "_run_single", fake_single)

    cfg = _config()
    from dataclasses import replace
    cfg = replace(cfg, run_plan="gradual", run_all_presets=False)

    app._run_live_feed_iteration(
        cfg, repo=object(), session_dir=str(tmp_path), iteration=1
    )

    assert called["plan"] == "gradual"
    assert os.path.basename(called["kwargs"]["base_export"]).startswith("run_")
    assert called["kwargs"]["base_export"].endswith("_preset1")


def test_feed_replay_uses_single_plan_when_configured(tmp_path, monkeypatch):
    app = Application()
    called = {}

    def fake_gradual(*args, **kwargs):
        called["plan"] = "gradual"
        return None

    def fake_single(*args, **kwargs):
        called["plan"] = "single"
        return pd.DataFrame(), pd.DataFrame(), {}

    monkeypatch.setattr(app, "_run_gradual", fake_gradual)
    monkeypatch.setattr(app, "_run_single", fake_single)

    cfg = _config()
    from dataclasses import replace
    cfg = replace(cfg, run_plan="single", run_all_presets=False)

    app._run_live_feed_iteration(
        cfg, repo=object(), session_dir=str(tmp_path), iteration=1
    )

    assert called["plan"] == "single"
