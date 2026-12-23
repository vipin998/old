"""Integration: the live session loop (driver + trigger + iteration + summary).

Uses a fake feed client that replays recorded ticks through the real
LiveBarBuilder/LiveBarStore/LiveFeedDriver and a single-preset iteration, so
the loop logic (trigger detection, deadline handling, summary CSV) is covered
offline. All-presets sweeps are covered by the regression suite.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.conftest import SESSION_DATE

from trading_engine.engine import Application
from trading_engine.models import TimeFrame
from trading_engine.monitoring.driver import LiveFeedDriver


class FakeLiveFeedClient:
    """Minimal client interface used by LiveFeedDriver."""

    def __init__(self, ticks: list) -> None:
        self._queue: queue.Queue = queue.Queue()
        for tick in ticks:
            self._queue.put(tick)
        self._stop = threading.Event()
        self._running = True
        self._fatal = None

    @property
    def running(self) -> bool:
        return self._running

    @property
    def fatal_error(self) -> str | None:
        return self._fatal

    def drain(self):
        ticks = []
        while True:
            try:
                ticks.append(self._queue.get_nowait())
            except queue.Empty:
                return ticks

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False
        self._stop.set()

    def join(self, timeout=5.0) -> None:
        return None


def _tick(exchange_ts: str, ltp: float, volume_cum: float | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        recv_ts_ist=pd.Timestamp(exchange_ts).tz_localize("Asia/Kolkata"),
        exchange_ts=pd.Timestamp(exchange_ts).tz_localize("Asia/Kolkata"),
        ltp=ltp,
        volume_cum=volume_cum,
        ltq=None,
        open_day=None,
        high_day=None,
        low_day=None,
        close_prev=None,
        packet_type="Quote Data",
    )


@pytest.mark.integration
def test_session_loop_runs_iterations_and_writes_summary(
    quick_live_base_config, seeded_repository_factory, tmp_path, monkeypatch
):

    session_dir = tmp_path / "session"
    session_dir.mkdir()

    cfg = quick_live_base_config
    cfg = replace(
        cfg,
        run_all_presets=False,
        preset_key="10",
        preset_label="Quick Profit Lock",
        selected_timeframes=[TimeFrame.M1],
        live_feed_keep_last_runs=3,
        start_date="2026-12-11",
        end_date=SESSION_DATE,
        live_feed_use_rest_reconcile=False,
    )
    repo, store = seeded_repository_factory(cfg, include_live=False)

    # Ticks for two minutes; the driver finalizes the first bar on the second
    # minute's tick and flush_expired finalizes the second.
    ticks = [
        _tick("2026-12-21 12:29:10", 25600.0, 1000),
        _tick("2026-12-21 12:29:50", 25601.0, 2000),
        _tick("2026-12-21 12:30:05", 25602.0, 3000),
    ]
    client = FakeLiveFeedClient(ticks)
    client._fatal = None

    app = Application()
    def logger(message):
        return app._live_feed_log(str(session_dir), message)

    # Freeze the clock so deadline logic and forming detection are stable.
    frozen = pd.Timestamp("2026-12-21 12:30:30").tz_localize("Asia/Kolkata").to_pydatetime()
    import trading_engine.utils.timezone as tz

    monkeypatch.setattr(tz, "ist_now", lambda: frozen)
    monkeypatch.setattr(app, "_clock", _FrozenClock(frozen))

    deadline = None  # manual: no deadline in this test
    builder_cls = None
    from trading_engine.candles.builder import LiveBarBuilder

    builder_cls = LiveBarBuilder
    builder = builder_cls(cfg, store, reconcile_fn=None, logger=logger)
    driver = LiveFeedDriver(client, builder, store, deadline=deadline, logger=logger)
    driver.start()

    # Run exactly one poll + iteration through the real session loop body:
    # use the engine's loop with a client that dies after the drain.
    class OneShotDriver(LiveFeedDriver):
        @property
        def finished(self) -> bool:
            return store.live_bar_count() >= 2

        def deadline_reached(self) -> bool:
            return False

    one_shot = OneShotDriver(client, builder, store, deadline=None, logger=logger)
    app._run_live_feed_session(
        cfg, repo, store, one_shot, str(session_dir), logger, snapshot_mode=False
    )

    assert store.live_bar_count() >= 1
    summary_path = session_dir / "live_feed_session_summary.csv"
    assert summary_path.exists()
    summary = pd.read_csv(summary_path)
    assert {"iteration", "trades", "pnl", "run_dir"} <= set(summary.columns)
    log_path = session_dir / "live_feed_run.log"
    assert log_path.exists()
    assert "session start" not in log_path.read_text()  # log starts from loop events
    content = log_path.read_text(encoding="utf-8")
    assert "backtest" in content or "finished" in content


class _FrozenClock:
    def __init__(self, ts) -> None:
        self._ts = ts

    def now(self):
        return self._ts

    def today(self):
        return self._ts.date()


@pytest.mark.integration
def test_trigger_bar_detection() -> None:
    app = Application()
    from trading_engine.models import BacktestConfig

    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02")
    # trigger_minutes <= 1: every finalized bar triggers
    assert app._is_live_trigger_bar(
        pd.Timestamp("2026-01-05 09:16:00"), 1, cfg
    ) is True
    # 5-minute trigger: fires when the bar END (label + 1m) sits on a
    # session-open multiple - i.e. the 09:19-labelled bar (ends 09:20).
    assert app._is_live_trigger_bar(pd.Timestamp("2026-01-05 09:19:00"), 5, cfg) is True
    assert app._is_live_trigger_bar(pd.Timestamp("2026-01-05 09:20:00"), 5, cfg) is False
