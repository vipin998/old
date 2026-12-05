"""Config-level tests for historical replay mode."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.repositories.live_feed_repository import apply_live_feed_env_overrides


def _base(**overrides):
    values = dict(symbol="NIFTY", start_date="2026-11-08", end_date="2026-11-13")
    values.update(overrides)
    return BacktestConfig(**values)


class TestReplayDefaults:
    def test_defaults_preserve_historical_behavior(self):
        cfg = _base()
        assert cfg.replay_enabled is False
        assert cfg.replay_date == ""
        assert cfg.replay_speed == 60.0
        assert cfg.replay_force_paper is True
        assert cfg.replay_now is None
        assert cfg.replay_warmup_file == ""
        assert cfg.replay_bars_file == ""

    def test_replay_config_fields(self):
        cfg = _base(
            data_source="dhan_live_feed",
            replay_enabled=True,
            replay_date="2026-11-13",
            replay_speed=0.0,
            replay_step_minutes=1,
            live_mode=True,
            today_only=True,
        )
        assert cfg.replay_enabled is True
        assert cfg.replay_date == "2026-11-13"
        assert cfg.replay_speed == 0.0
        assert cfg.data_source == "dhan_live_feed"


class TestReplayEnvOverrides:
    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("REPLAY_ENABLED", "true")
        monkeypatch.setenv("REPLAY_DATE", "2026-11-13")
        monkeypatch.setenv("REPLAY_SPEED", "0")
        monkeypatch.setenv("REPLAY_STEP_MINUTES", "5")
        cfg = apply_live_feed_env_overrides(_base())
        assert cfg.replay_enabled is True
        assert cfg.replay_date == "2026-11-13"
        assert cfg.replay_speed == 0.0
        assert cfg.replay_step_minutes == 5

    def test_tick_replay_env_overrides(self, monkeypatch):
        monkeypatch.setenv("REPLAY_MODE", "ticks")
        monkeypatch.setenv("REPLAY_TICKS_PATH", "exports/live_feed_x/ticks_x.csv")
        monkeypatch.setenv("REPLAY_SKIP_RECONCILE", "true")
        cfg = apply_live_feed_env_overrides(_base())
        assert cfg.replay_mode == "ticks"
        assert cfg.replay_ticks_path == "exports/live_feed_x/ticks_x.csv"
        assert cfg.replay_skip_reconcile is True


class TestReplayBaseConfig:
    def test_replay_base_matches_previous_template(self):
        from src.ui.input_handler import InputHandler

        cfg = InputHandler().replay_base_config(scanner=False)
        assert cfg.run_plan == "gradual"
        assert cfg.preset_key == "1"
        assert cfg.run_all_presets is False
        assert cfg.quantity == 75
        assert cfg.live_mode is True
        assert cfg.today_only is True

    def test_scanner_replay_base_runs_all_presets(self):
        from src.ui.input_handler import InputHandler

        cfg = InputHandler().replay_base_config(scanner=True)
        assert cfg.run_all_presets is True
        assert cfg.quantity == 75
        assert cfg.live_mode is True


class TestReplayRecomputeCadence:
    def _collect(self, monkeypatch, answers, run_all=False, recorded_ticks=""):
        from dataclasses import replace

        from src.ui.input_handler import InputHandler

        handler = InputHandler()
        base = replace(
            handler.replay_base_config(scanner=False),
            run_plan="single",
            run_all_presets=run_all,
        )
        # Isolate the replay-specific prompts from the full strategy setup.
        monkeypatch.setattr(
            handler,
            "collect",
            lambda live_mode=True, replay_mode=False: base,
        )
        # Keep the data-source auto-detection deterministic in tests.
        monkeypatch.setattr(
            handler, "_find_recorded_ticks", lambda day: recorded_ticks
        )
        values = iter(answers)
        monkeypatch.setattr("builtins.input", lambda *args, **kwargs: next(values))
        return handler.collect_replay(scanner=False)

    def test_all_presets_default_to_snapshot(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "instant", "bars", "5", ""],
            run_all=True,
        )
        assert cfg.run_all_presets is True
        assert cfg.run_plan == "single"
        assert cfg.live_feed_mode == "snapshot"
        assert cfg.live_feed_recompute_on == "bar_close"
        assert cfg.live_feed_recompute_interval_sec == 60
        assert cfg.start_date == "2026-11-08"
        assert cfg.replay_mode == "bars"

    def test_all_presets_incremental_defaults_to_15_minutes(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "instant", "bars", "5", "incremental", ""],
            run_all=True,
        )
        assert cfg.run_all_presets is True
        assert cfg.live_feed_mode == "incremental"
        assert cfg.live_feed_recompute_on == "interval"
        assert cfg.live_feed_recompute_interval_sec == 15 * 60

    def test_single_preset_incremental_defaults_to_3_minutes(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "", "bars", "5", "incremental", ""],
        )
        assert cfg.run_all_presets is False
        assert cfg.run_plan == "single"
        assert cfg.replay_speed == 0.0
        assert cfg.live_feed_recompute_on == "interval"
        assert cfg.live_feed_recompute_interval_sec == 3 * 60

    def test_snapshot_does_not_prompt_for_cadence(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "instant", "bars", "5", "snapshot"],
        )
        assert cfg.live_feed_mode == "snapshot"
        assert cfg.run_plan == "single"
        assert cfg.live_feed_recompute_on == "bar_close"
        assert cfg.live_feed_recompute_interval_sec == 60

    def test_days_back_queues_only_trading_sessions(self, monkeypatch):
        from datetime import timedelta

        from src.services.ist_timezone import trading_days_in_range

        cfg = self._collect(
            monkeypatch,
            ["5", "instant", "bars", "5", "snapshot"],
        )
        today = date.today()
        expected = trading_days_in_range(today - timedelta(days=5), today)
        assert cfg.replay_dates == [day.isoformat() for day in expected]
        assert cfg.replay_date == expected[-1].isoformat()
        assert cfg.start_date == (expected[0] - timedelta(days=5)).isoformat()
        assert cfg.end_date == expected[-1].isoformat()

    def test_ticks_source_defaults_to_live_like_minute_cadence(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "instant", "ticks", "5", "", "", "y"],
            run_all=True,
            recorded_ticks="exports/live_feed_20261113/ticks_20261113.csv",
        )
        assert cfg.run_all_presets is True
        assert cfg.replay_mode == "ticks"
        assert cfg.replay_ticks_path == "exports/live_feed_20261113/ticks_20261113.csv"
        # Tick replay mirrors the live session: incremental, every minute,
        # REST reconciliation on.
        assert cfg.live_feed_mode == "incremental"
        assert cfg.live_feed_recompute_on == "bar_close"
        assert cfg.live_feed_recompute_interval_sec == 60
        assert cfg.replay_skip_reconcile is False

    def test_ticks_source_can_opt_out_of_reconcile(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "instant", "ticks", "5", "", "1", "n"],
            run_all=False,
            recorded_ticks="exports/live_feed_20261113/ticks_20261113.csv",
        )
        assert cfg.replay_mode == "ticks"
        assert cfg.replay_skip_reconcile is True
        assert cfg.live_feed_recompute_on == "bar_close"
        assert cfg.live_feed_recompute_interval_sec == 60

    def test_ticks_without_recorded_file_warns_but_still_sets_mode(self, monkeypatch):
        cfg = self._collect(
            monkeypatch,
            ["2026-11-13", "instant", "ticks", "5", "snapshot", "", "y"],
            run_all=False,
            recorded_ticks="",
        )
        assert cfg.replay_mode == "ticks"
        assert cfg.replay_ticks_path == ""
        assert cfg.live_feed_mode == "snapshot"


class TestReplayDateShorthand:
    def test_days_back_expands_to_full_window(self):
        from src.ui.input_handler import InputHandler

        days, days_back = InputHandler._parse_replay_dates(
            "5", date(2026, 11, 23), today=date(2026, 11, 23)
        )
        assert days_back == 5
        assert days == [date(2026, 11, day) for day in (18, 19, 20, 21, 22, 23)]

    def test_zero_days_means_today_only(self):
        from src.ui.input_handler import InputHandler

        days, days_back = InputHandler._parse_replay_dates(
            "0", date(2026, 11, 23), today=date(2026, 11, 23)
        )
        assert days_back == 0
        assert days == [date(2026, 11, 23)]

    def test_explicit_date_is_unchanged(self):
        from src.ui.input_handler import InputHandler

        days, days_back = InputHandler._parse_replay_dates(
            "2026-11-13", date(2026, 11, 20)
        )
        assert days_back is None
        assert days == [date(2026, 11, 13)]

    def test_blank_uses_default_day(self):
        from src.ui.input_handler import InputHandler

        days, days_back = InputHandler._parse_replay_dates("", date(2026, 11, 20))
        assert days_back is None
        assert days == [date(2026, 11, 20)]

    def test_invalid_value_raises(self):
        import pytest

        from src.ui.input_handler import InputHandler

        with pytest.raises(ValueError):
            InputHandler._parse_replay_dates("not-a-date", date(2026, 11, 20))

    def test_too_many_days_raises(self):
        import pytest

        from src.ui.input_handler import InputHandler

        with pytest.raises(ValueError):
            InputHandler._parse_replay_dates("10000", date(2026, 11, 20))


class TestMultiSessionReplay:
    def test_scanner_replay_honours_warmup_days(self, monkeypatch):
        from dataclasses import replace

        from src.ui.input_handler import InputHandler

        handler = InputHandler()
        base = replace(
            handler.replay_base_config(scanner=True),
            run_plan="single",
        )
        monkeypatch.setattr(
            handler,
            "collect",
            lambda live_mode=True, replay_mode=False: base,
        )
        monkeypatch.setattr(
            handler, "_find_recorded_ticks", lambda day: ""
        )
        values = iter(["2026-11-13", "instant", "bars", "7", "1"])
        monkeypatch.setattr("builtins.input", lambda *args, **kwargs: next(values))

        cfg = handler.collect_replay(scanner=True)

        assert cfg.live_feed_warmup_days == 7
        assert cfg.start_date == "2026-11-06"
        assert cfg.end_date == "2026-11-13"

    def test_menu_runs_one_session_per_date(self, monkeypatch):
        from dataclasses import replace

        from src.application import Application
        from src.ui.input_handler import InputHandler

        base = replace(
            InputHandler().replay_base_config(scanner=False),
            replay_enabled=True,
            replay_date="2026-11-20",
            replay_dates=["2026-11-19", "2026-11-20"],
            live_feed_warmup_days=5,
        )
        calls = []

        app = Application()
        monkeypatch.setattr(
            app.input_handler, "collect_replay", lambda scanner=False: base
        )
        monkeypatch.setattr(app, "run_live_feed_backtest", calls.append)
        monkeypatch.setattr("builtins.input", lambda *args, **kwargs: "1")

        app.run_replay_menu()

        assert [cfg.replay_date for cfg in calls] == ["2026-11-19", "2026-11-20"]
        assert [cfg.start_date for cfg in calls] == ["2026-11-14", "2026-11-15"]
        assert [cfg.end_date for cfg in calls] == ["2026-11-19", "2026-11-20"]


class TestReplayDataSource:
    def test_dhan_replay_is_an_allowed_data_source(self):
        from src.services import validate_config

        cfg = _base(
            data_source="dhan_replay",
            replay_enabled=True,
            replay_date="2026-11-13",
        )
        result = validate_config(cfg)
        assert not any(issue.param == "data_source" for issue in result.errors)


class TestReplayExecutorSafety:
    def test_replay_forces_paper_and_uses_replay_state_date(self, tmp_path, monkeypatch):
        from src.services import TradeExecutor

        monkeypatch.setenv("EXECUTION_MODE", "live")
        cfg = _base(
            replay_enabled=True,
            replay_date="2026-11-13",
            live_mode=True,
            today_only=True,
        )
        executor = TradeExecutor(object(), config=cfg, state_dir=str(tmp_path))
        assert executor.is_live() is False
        assert executor.is_paper() is True
        assert executor._state_path.endswith("execution_state_2026-11-13.json")
