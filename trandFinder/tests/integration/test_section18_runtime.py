"""Section 18 integration: the shared LIVE / HISTORICAL / PAPER runtime.

Covers 18.1 (one pipeline, only source/execution differ), 18.5 (warm-up
seeding + readiness), 18.9 (stale-feed degradation blocks new signals while
preserving positions and resumes after reconciliation), 18.10 (paper default
and the triple lock) and 18.11 (deterministic live-vs-replay parity: identical
inputs/config -> identical events).
"""

from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trading_engine.engine.section18_runtime import Section18Runtime
from trading_engine.execution.adapters import ExecutionMode
from trading_engine.market_data.feed_client import LiveTick
from trading_engine.models import BacktestConfig
from trading_engine.utils.timezone import IST

SESSION = "2026-12-21"


class FakeClock:
    def __init__(self, ts=None):
        self._ts = ts or pd.Timestamp(f"{SESSION} 09:30").tz_localize(IST)

    def now(self):
        return self._ts

    def set_now(self, value):
        self._ts = pd.Timestamp(value)
        if self._ts.tzinfo is None:
            self._ts = self._ts.tz_localize(IST)


def _cfg(**kw) -> BacktestConfig:
    base = dict(symbol="NIFTY", start_date="2026-12-01",
                end_date=SESSION, section18_enabled=True)
    base.update(kw)
    return BacktestConfig(**base)


def _warmup(n=40):
    rng = np.random.default_rng(5)
    close = 25000 + np.cumsum(rng.normal(0, 2, n))
    idx = pd.date_range(f"{SESSION} 09:15", periods=n, freq="1min", tz="Asia/Kolkata")
    return pd.DataFrame({
        "datetime": idx,
        "open": close, "high": close + 1.0, "low": close - 1.0,
        "close": close, "volume": 1000.0, "volume_quality": 1.0,
    })


def _bar(ts, close, *, seed=200.0):
    return {
        "datetime": ts, "open": close - seed, "high": close + 1.0,
        "low": close - 1.0, "close": close, "volume": 1000.0,
        "volume_quality": 1.0,
    }


def _tick(ts, ltp=100.0, valid=True):
    return LiveTick(
        recv_ts_ist=ts, exchange_ts=ts, ltp=ltp, volume_cum=1000.0,
        ltq=10.0, open_day=None, high_day=None, low_day=None,
        close_prev=None, packet_type="Quote Data", exchange_ts_valid=valid,
    )


def _runtime(tmp_path, cfg, clock, tag):
    return Section18Runtime(cfg, str(tmp_path / tag), clock,
                            logger=None, warmup_df=_warmup())


class TestPaperDefaults:
    def test_paper_by_default(self, tmp_path):
        cfg = _cfg()
        clock = FakeClock()
        rt = _runtime(tmp_path, cfg, clock, "a")
        assert rt.exec_mode is ExecutionMode.PAPER
        assert rt.mode == "PAPER"
        assert rt.live_orders_enabled is False

    def test_live_bridge_requires_full_triple_lock(self, tmp_path):
        # live_bridge requested + live flag on, but paper_trading still True:
        # the runtime must resolve to PAPER (never auto-enabled).
        cfg = _cfg(execution_mode="live_bridge",
                   live_order_execution_enabled=True, paper_trading=True)
        rt = _runtime(tmp_path, cfg, FakeClock(), "a")
        assert rt.exec_mode is ExecutionMode.PAPER
        assert rt.mode == "PAPER" and rt.live_orders_enabled is False

    def test_explicit_live_bridge_resolves(self, tmp_path):
        cfg = _cfg(execution_mode="live_bridge",
                   live_order_execution_enabled=True, paper_trading=False)
        rt = _runtime(tmp_path, cfg, FakeClock(), "a")
        assert rt.exec_mode is ExecutionMode.LIVE_BRIDGE
        assert rt.mode == "LIVE" and rt.live_orders_enabled is True


class TestTickGateAndWarmup:
    def test_invalid_exchange_time_rejected(self, tmp_path):
        clock = FakeClock()
        rt = _runtime(tmp_path, _cfg(), clock, "a")
        bad = _tick(clock.now(), valid=False)
        decision = rt.accept_tick(bad)
        assert not decision.accepted
        assert decision.reason == "exchange_ts_invalid"
        good = _tick(clock.now(), valid=True)
        assert rt.accept_tick(good).accepted

    def test_duplicate_tick_suppressed(self, tmp_path):
        clock = FakeClock()
        rt = _runtime(tmp_path, _cfg(), clock, "a")
        tick = _tick(clock.now())
        assert rt.accept_tick(tick).accepted
        decision = rt.accept_tick(tick)
        assert not decision.accepted and decision.reason == "duplicate"

    def test_warmup_seeds_indicators_and_readiness(self, tmp_path):
        clock = FakeClock()
        rt = _runtime(tmp_path, _cfg(), clock, "a")
        snap = rt.snapshot()
        assert snap["readiness"]["1min"]["ready"] is True
        assert snap["readiness"]["5min"]["ready"] is False
        assert snap["tick_guard"]["accepted"] == 0
        # warm-up seeding did not mint signals
        assert snap["registry"] is not None and snap["registry"]["count"] == 0


class TestStaleFeedDegradation:
    def test_stale_blocks_new_signals_then_resumes(self, tmp_path):
        cfg = _cfg(section18_stale_feed_degradation=True)
        clock = FakeClock()
        rt = _runtime(tmp_path, cfg, clock, "a")
        assert rt.new_signals_allowed() is True
        # Feed one valid tick so health has a reference, then let it go stale.
        rt.accept_tick(_tick(clock.now()))
        clock.set_now(clock.now() + pd.Timedelta(seconds=31))
        assert rt.new_signals_allowed() is False
        assert rt.monitor.health.state.value == "STALE"
        # A confirmed signal during the stale window is BLOCKED, never routed.
        rt._submit_confirmed({
            "signal_id": "S1", "direction": "LONG", "timeframe": "1min",
            "price": 101.0, "trigger_price": 100.5, "stop_loss": 85.0,
            "target": 120.0, "datetime": str(clock.now()),
        })
        outcome = rt.execution_outcomes[-1]
        assert outcome["status"] == "BLOCKED_STALE_FEED"
        assert outcome["broker_order_sent"] is False
        assert "stale_feed_new_signals_blocked" in outcome["reasons"]
        # positions preserved: no registry OPEN, nothing in execution ledger
        assert rt.registry.get("S1") is None
        assert rt.monitor.counter("signals_blocked_stale_feed") == 1
        # Fresh tick -> RECOVERING; new bars -> reconcile -> signals allowed.
        rt.accept_tick(_tick(clock.now(), ltp=101.0))
        assert rt.monitor.health.state.value == "RECOVERING"
        rt.on_poll([_bar(clock.now(), 101.0)])
        assert rt.new_signals_allowed() is True
        assert rt.monitor.health.state.value == "HEALTHY"

    def test_degradation_disabled_keeps_signals_open(self, tmp_path):
        cfg = _cfg(section18_stale_feed_degradation=False)
        clock = FakeClock()
        rt = _runtime(tmp_path, cfg, clock, "a")
        rt.accept_tick(_tick(clock.now()))
        clock.set_now(clock.now() + pd.Timedelta(seconds=31))
        assert rt.new_signals_allowed() is True

    def test_reconnect_hooks(self, tmp_path):
        clock = FakeClock()
        rt = _runtime(tmp_path, _cfg(), clock, "a")
        rt.on_reconnect_attempt()
        assert rt.monitor.health.state.value == "STALE"
        assert rt.monitor.counter("reconnect_attempts") == 1
        rt.accept_tick(_tick(clock.now()))
        assert rt.monitor.health.state.value == "RECOVERING"
        assert rt.confirm_resume() is True
        assert rt.monitor.health.state.value == "HEALTHY"


class TestLiveReplayParity:
    """18.11: identical inputs/config through LIVE vs HISTORICAL runtimes
    must produce identical strategy events (only source/execution adapters
    and transport metadata may differ)."""

    def _drive(self, rt, clock, bars):
        events = []
        for bar in bars:
            upd = rt.on_poll([bar])
            events.extend(upd["events"])
        return events

    def test_identical_event_streams(self, tmp_path):
        base = _cfg()
        live_cfg = replace(base, data_mode="LIVE")
        replay_cfg = replace(base, data_mode="HISTORICAL")
        clock = FakeClock()
        bars = []
        start = pd.Timestamp(f"{SESSION} 09:55").tz_localize(IST)
        close = 25050.0
        for i in range(12):
            close += 2.0 if i % 3 else -1.0
            bars.append(_bar(start + pd.Timedelta(minutes=i), close))
        rt_live = _runtime(tmp_path, live_cfg, clock, "live")
        rt_replay = _runtime(tmp_path, replay_cfg, clock, "replay")
        live_events = self._drive(rt_live, clock, bars)
        replay_events = self._drive(rt_replay, clock, bars)
        assert live_events == replay_events
        # Confirmed indicator state and finalized TF bars are also identical.
        assert rt_live.finalized_tf_bars == rt_replay.finalized_tf_bars
        for tf in ("1min", "2min", "3min", "5min"):
            live_snap = rt_live.indicators.confirmed_snapshot(tf)
            replay_snap = rt_replay.indicators.confirmed_snapshot(tf)
            for key in ("close", "ema_fast", "ema_slow", "atr", "regime",
                        "regime_dir", "regime_valid", "bars"):
                assert live_snap.get(key) == replay_snap.get(key), (tf, key)
        # The only permitted difference: transport/execution metadata.
        assert rt_live.source_label == "live"
        assert rt_replay.source_label == "historical"
        assert rt_live.mode == "PAPER"
        assert rt_replay.mode == "HISTORICAL"
        assert rt_live.exec_mode is ExecutionMode.PAPER
        assert rt_replay.exec_mode is ExecutionMode.PAPER

    def test_registry_and_summary_artifacts(self, tmp_path):
        cfg = _cfg()
        clock = FakeClock()
        rt = _runtime(tmp_path, cfg, clock, "a")
        rt.on_poll([_bar(clock.now(), 25100.0)])
        snap = rt.close()
        assert snap["mode"] == "PAPER"
        out = tmp_path / "a" / "section18"
        assert (out / "runtime_summary.json").exists()
        assert (out / "operational_metrics.json").exists()
        assert (out / "signal_registry.json").exists()
        summary = json.loads((out / "runtime_summary.json").read_text())
        assert summary["execution_mode"] == "paper"
        assert summary["live_orders_enabled"] is False


class TestExecutionThroughPaperAdapter:
    def test_confirmed_event_routes_to_paper_fill(self, tmp_path):
        cfg = _cfg(section18_paper_slippage_points=0.0)
        clock = FakeClock()
        rt = _runtime(tmp_path, cfg, clock, "a")
        rt.accept_tick(_tick(clock.now()))
        # White-box but end-to-end through _handle_event: a CONFIRMED event
        # with completed candles routes through the paper adapter.
        rt._handle_event({
            "signal_id": "EE-1", "symbol": "NIFTY", "timeframe": "1min",
            "direction": "LONG", "state": "CONFIRMED",
            "previous_state": "TRIGGERED", "timestamp": str(clock.now()),
            "price": 101.0, "trigger_price": 100.5, "stop_loss": 85.0,
            "target": 120.0, "completed_candle": True, "provisional": False,
            "reason": "completed_candle_confirmed", "sequence": 1,
        })
        assert rt.execution_outcomes[-1]["status"] == "PAPER_FILLED"
        assert rt.execution_outcomes[-1]["simulated"] is True
        assert rt.registry.get("EE-1").state == "OPEN"
