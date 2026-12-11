"""Config-level tests for the live market feed backtest."""

import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.repositories.live_feed_repository import apply_live_feed_env_overrides
from src.ui.input_handler import InputHandler


def _base(**overrides):
    values = dict(symbol="NIFTY", start_date="2026-11-09", end_date="2026-11-10")
    values.update(overrides)
    return BacktestConfig(**values)


class TestDefaults:
    def test_historical_defaults_unchanged(self):
        cfg = _base()
        assert cfg.data_source == "dhan"
        assert cfg.live_feed_enabled is False
        assert cfg.live_mode is False
        assert cfg.today_only is False

    def test_live_feed_fields(self):
        cfg = _base(
            data_source="dhan_live_feed",
            live_feed_enabled=True,
            live_mode=True,
            today_only=True,
            live_feed_mode="snapshot",
            live_feed_trigger_tf="5min",
        )
        assert cfg.data_source == "dhan_live_feed"
        assert cfg.live_feed_enabled is True
        assert cfg.live_feed_mode == "snapshot"
        assert cfg.live_feed_trigger_tf == "5min"
        assert cfg.live_feed_warmup_days == 10

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("LIVE_FEED_MODE", "snapshot")
        monkeypatch.setenv("LIVE_FEED_WARMUP_DAYS", "9")
        monkeypatch.setenv("LIVE_FEED_STALE_TIMEOUT_SEC", "45")
        cfg = apply_live_feed_env_overrides(_base(live_feed_enabled=True))
        assert cfg.live_feed_mode == "snapshot"
        assert cfg.live_feed_warmup_days == 9
        assert cfg.live_feed_stale_tick_timeout_sec == 45


class TestInputHelpers:
    def test_parse_run_until(self):
        assert InputHandler._parse_run_until("market_close") == "market_close"
        assert InputHandler._parse_run_until("manual") == "manual"
        assert InputHandler._parse_run_until("14:45") == "14:45"
        assert InputHandler._parse_run_until("garbage") == "market_close"

    def test_smallest_timeframe(self):
        from src.models import TimeFrame
        assert InputHandler._smallest_timeframe([TimeFrame.M15, TimeFrame.M5]) == "5min"
        assert InputHandler._smallest_timeframe([]) == "1min"

    def test_manual_historical_defaults_are_valid(self, monkeypatch):
        """The manual flow (template menu removed) must produce a valid config."""
        from src.services import validate_config

        monkeypatch.setattr("builtins.input", lambda *args, **kwargs: "")
        cfg = InputHandler().collect()

        assert cfg.data_source == "dhan"
        assert cfg.live_feed_trigger_tf == "1min"
        result = validate_config(cfg)
        assert not result.has_errors

    def test_manual_live_defaults_are_valid(self, monkeypatch):
        """The live-mode manual flow is reused by replay and must stay valid."""
        from src.services import validate_config

        monkeypatch.setattr("builtins.input", lambda *args, **kwargs: "")
        cfg = InputHandler().collect(live_mode=True)

        assert cfg.live_mode is True
        assert cfg.today_only is True
        assert cfg.live_feed_trigger_tf == "1min"
        result = validate_config(cfg)
        assert not result.has_errors

    def test_replay_mode_rejects_optimize_plan(self, monkeypatch):
        def fake_input(prompt=""):
            return "optimize" if "Run plan" in prompt else ""

        monkeypatch.setattr("builtins.input", fake_input)
        cfg = InputHandler().collect(live_mode=True, replay_mode=True)

        assert cfg.run_plan == "single"
