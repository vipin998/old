"""Section 18 unit tests: persistent signal registry + execution adapters.

Covers 18.7 (live signal dedup with persistent idempotency keys and lifecycle
state, restored after restart) and 18.10 (live trading safety: paper default,
triple-locked live route, no orders from market-data callbacks).
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from trading_engine.engine.signal_registry import (
    SignalRegistry,
    deterministic_signal_id,
)
from trading_engine.execution.adapters import (
    ExecutionMode,
    LiveBridgeAdapter,
    PaperExecutionAdapter,
    PreOrderSafetyChecks,
    fill_difference,
    make_execution_adapter,
    resolve_execution_mode,
)
from trading_engine.models import BacktestConfig
from trading_engine.utils.timezone import IST

NOW = pd.Timestamp("2026-12-21 10:00").tz_localize(IST)


def _cfg(**kw) -> BacktestConfig:
    base = dict(symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-21")
    base.update(kw)
    return BacktestConfig(**base)


# ---------------------------------------------------------------------------
# registry (18.7)
# ---------------------------------------------------------------------------
class TestDeterministicId:
    def test_same_inputs_same_id(self):
        a = deterministic_signal_id("NIFTY", "1min", "LONG", "2026-12-21 09:15",
                                    25600.0)
        b = deterministic_signal_id("NIFTY", "1min", "LONG", "2026-12-21 09:15",
                                    25600.0)
        assert a == b and a.startswith("SIG-")

    def test_different_price_or_time_different_id(self):
        base = ("NIFTY", "1min", "LONG", "2026-12-21 09:15")
        assert deterministic_signal_id(*base, 25600.0) != deterministic_signal_id(*base, 25601.0)
        assert deterministic_signal_id("NIFTY", "1min", "LONG", "2026-12-21 09:16",
                                       25600.0) != deterministic_signal_id(*base, 25600.0)


class TestRegistryLifecycle:
    def _reg(self, path):
        return SignalRegistry(str(path), mode="paper", symbol="NIFTY",
                              clock=lambda: str(NOW))

    def test_register_idempotent_and_dedup_counted(self, tmp_path):
        reg = self._reg(tmp_path / "r.json")
        rec, created = reg.register(signal_id="S1", timeframe="1min",
                                    direction="LONG", bar_ts="ts", state="CONFIRMED",
                                    trigger_price=100.0)
        assert created and rec.state == "CONFIRMED"
        rec2, created2 = reg.register(signal_id="S1", timeframe="1min",
                                      direction="LONG", bar_ts="ts", state="CONFIRMED")
        assert not created2 and rec2 is rec
        assert reg.duplicates_suppressed == 1

    def test_valid_transition_chain(self, tmp_path):
        reg = self._reg(tmp_path / "r.json")
        reg.register(signal_id="S1", state="CONFIRMED", direction="LONG",
                     trigger_price=100.0)
        rec, did = reg.transition("S1", "OPEN", price=101.0, entry_price=101.0)
        assert did and rec.state == "OPEN" and rec.entry_price == 101.0
        rec, did = reg.transition("S1", "CLOSED", price=99.0, exit_price=99.0)
        assert did and rec.state == "CLOSED" and rec.exit_price == 99.0
        assert reg.invalid_transitions == 0

    def test_same_state_transition_suppressed(self, tmp_path):
        reg = self._reg(tmp_path / "r.json")
        reg.register(signal_id="S1", state="OPEN")
        _, did = reg.transition("S1", "OPEN")
        assert not did and reg.duplicates_suppressed == 1

    def test_invalid_transition_counted(self, tmp_path):
        reg = self._reg(tmp_path / "r.json")
        reg.register(signal_id="S1", state="READY")
        # READY -> CONFIRMED skips TRIGGERED: invalid and not a replayed
        # earlier state, so it must be counted, not silently suppressed.
        rec, did = reg.transition("S1", "CONFIRMED")
        assert not did and reg.invalid_transitions == 1
        assert reg.get("S1").state == "READY"

    def test_persistence_across_restart(self, tmp_path):
        path = tmp_path / "r.json"
        reg = self._reg(path)
        reg.register(signal_id="S1", state="OPEN", direction="LONG",
                     entry_price=101.0)
        reg.save()
        reg2 = self._reg(path)
        assert reg2.get("S1") is not None
        assert reg2.get("S1").state == "OPEN"
        assert reg2.get("S1").entry_price == 101.0

    def test_early_entry_event_lifecycle(self, tmp_path):
        reg = self._reg(tmp_path / "r.json")
        sid = "EE-abc123"
        chain = [
            ("WATCH", 95.0), ("READY", 95.0), ("TRIGGERED", 100.5),
            ("CONFIRMED", 101.0), ("OPEN", 101.0),
        ]
        for state, price in chain:
            changed = reg.ingest_early_entry_events([{
                "signal_id": sid, "state": state, "direction": "LONG",
                "timeframe": "1min", "timestamp": "2026-12-21 09:16:00+05:30",
                "price": price, "trigger_price": 100.5,
                "stop_loss": 85.0, "target": 120.0,
                "completed_candle": True, "provisional": False, "reason": "t",
            }])
            assert changed == 1
        rec = reg.get(sid)
        assert rec is not None and rec.state == "OPEN"
        assert [h["state"] for h in rec.history[:5]] == [s for s, _ in chain]

    def test_sync_execution_state_positions(self, tmp_path):
        reg = self._reg(tmp_path / "r.json")
        state = {
            "open_positions": [{
                "entry_time": "2026-12-21 09:16:00", "entry_price": 101.0,
                "direction": "BUY", "best_tf": "1min", "preset": "10",
                "label": "l", "pattern": "p", "unrealized_pnl": 5.0,
            }],
            "closed_positions": [{
                "entry_time": "2026-12-21 09:20:00", "entry_price": 102.0,
                "direction": "SELL", "best_tf": "1min", "exit_price": 103.0,
                "exit_time": "2026-12-21 09:25:00", "exit_reason": "tp",
                "realized_pnl": -1.0, "preset": "10",
            }],
            "executed_signals": [],
        }
        assert reg.sync_execution_state(state) > 0
        assert reg.active_count() == 1  # one CLOSED, one OPEN
        # idempotent re-sync: no new signals, only suppressed duplicates
        before = reg.duplicates_suppressed
        assert reg.sync_execution_state(state) == 0
        assert reg.duplicates_suppressed >= before


# ---------------------------------------------------------------------------
# execution adapters (18.10)
# ---------------------------------------------------------------------------
class TestExecutionModeResolution:
    def test_defaults_are_paper(self):
        mode, live = resolve_execution_mode(_cfg())
        assert mode is ExecutionMode.PAPER and live is False

    def test_triple_lock_required_for_live(self):
        cfg = _cfg(execution_mode="live_bridge",
                   live_order_execution_enabled=True, paper_trading=False)
        mode, live = resolve_execution_mode(cfg)
        assert mode is ExecutionMode.LIVE_BRIDGE and live is True

    def test_paper_trading_overrides_live_request(self):
        cfg = _cfg(execution_mode="live_bridge",
                   live_order_execution_enabled=True, paper_trading=True)
        mode, live = resolve_execution_mode(cfg)
        assert mode is ExecutionMode.PAPER and live is False

    def test_live_flag_alone_insufficient(self):
        cfg = _cfg(execution_mode="paper", live_order_execution_enabled=True,
                   paper_trading=False)
        mode, live = resolve_execution_mode(cfg)
        assert mode is ExecutionMode.PAPER and live is False

    def test_factory_default_paper(self):
        adapter = make_execution_adapter(_cfg())
        assert isinstance(adapter, PaperExecutionAdapter)


def _confirmed_signal(price=101.0, sid="SIG-1", direction="LONG",
                      sl=85.0, tp=120.0) -> dict:
    return {
        "signal_id": sid, "state": "CONFIRMED", "direction": direction,
        "timeframe": "1min", "datetime": "2026-12-21 09:16:00+05:30",
        "price": price, "trigger_price": 100.5, "stop_loss": sl,
        "target": tp, "provisional": False, "completed_candle": True,
    }


class TestPaperExecutionAdapter:
    def _adapter(self, tmp_path, cfg=None):
        reg = SignalRegistry(str(tmp_path / "r.json"), mode="paper",
                             symbol="NIFTY", clock=lambda: str(NOW))
        return PaperExecutionAdapter(cfg or _cfg(), registry=reg), reg

    def test_fill_with_adverse_slippage(self, tmp_path):
        cfg = _cfg(section18_paper_slippage_points=2.0)
        adapter, reg = self._adapter(tmp_path, cfg)
        sig = _confirmed_signal()
        reg.register(signal_id=sig["signal_id"], state="CONFIRMED",
                     direction="LONG", trigger_price=100.5)
        outcome = adapter.submit(sig, market_price=101.0, now=NOW)
        assert outcome.status == "PAPER_FILLED"
        assert outcome.simulated is True
        assert outcome.broker_order_sent is False
        assert outcome.fill_price == 103.0  # LONG: adverse +2 points
        assert outcome.fill_model == "paper_market_plus_adverse_slippage"
        assert reg.get(sig["signal_id"]).state == "OPEN"

    def test_short_fill_slippage_sign(self, tmp_path):
        cfg = _cfg(section18_paper_slippage_points=2.0)
        adapter, reg = self._adapter(tmp_path, cfg)
        sig = _confirmed_signal(direction="SHORT", sl=120.0, tp=85.0)
        reg.register(signal_id=sig["signal_id"], state="CONFIRMED",
                     direction="SHORT", trigger_price=100.0)
        outcome = adapter.submit(sig, market_price=100.0, now=NOW)
        assert outcome.status == "PAPER_FILLED"
        assert outcome.fill_price == 98.0  # SHORT: adverse -2 points

    def test_duplicate_signal_rejected(self, tmp_path):
        adapter, reg = self._adapter(tmp_path)
        sig = _confirmed_signal()
        reg.register(signal_id=sig["signal_id"], state="OPEN",
                     direction="LONG", entry_price=101.0)
        outcome = adapter.submit(sig, market_price=101.0, now=NOW)
        assert outcome.status == "REJECTED"
        assert "duplicate_signal" in outcome.reasons
        assert outcome.broker_order_sent is False

    def test_unconfirmed_signal_rejected(self, tmp_path):
        adapter, _ = self._adapter(tmp_path)
        sig = _confirmed_signal()
        sig["state"] = "TRIGGERED"
        outcome = adapter.submit(sig, market_price=101.0, now=NOW)
        assert outcome.status == "REJECTED"
        assert "signal_not_confirmed" in outcome.reasons

    def test_outside_session_rejected(self, tmp_path):
        adapter, _ = self._adapter(tmp_path)
        sig = _confirmed_signal()
        after_close = pd.Timestamp("2026-12-21 18:00").tz_localize(IST)
        outcome = adapter.submit(sig, market_price=101.0, now=after_close)
        assert outcome.status == "REJECTED"
        assert "outside_trading_session" in outcome.reasons


class TestLiveBridgeAdapter:
    def test_returns_intent_never_an_order(self, tmp_path):
        cfg = _cfg(execution_mode="live_bridge",
                   live_order_execution_enabled=True, paper_trading=False)
        reg = SignalRegistry(str(tmp_path / "r.json"), mode="live_bridge",
                             symbol="NIFTY", clock=lambda: str(NOW))
        adapter = LiveBridgeAdapter(cfg, registry=reg)
        sig = _confirmed_signal()
        reg.register(signal_id=sig["signal_id"], state="CONFIRMED",
                     direction="LONG", trigger_price=100.5)
        outcome = adapter.submit(sig, market_price=101.0, now=NOW)
        assert outcome.status == "PENDING_BRIDGE"
        assert outcome.broker_order_sent is False
        assert outcome.simulated is False
        assert outcome.bridge_route == "optionChain"
        assert outcome.fill_model == "optionchain_bridge_actual_fill"

    def test_rejected_when_not_explicitly_enabled(self, tmp_path):
        adapter = LiveBridgeAdapter(_cfg())
        outcome = adapter.submit(_confirmed_signal(), market_price=101.0,
                                 now=NOW)
        assert outcome.status == "REJECTED"
        assert "live_execution_not_explicitly_enabled" in outcome.reasons
        assert outcome.broker_order_sent is False


class TestFillDifference:
    def test_explicit_paper_vs_live_difference(self):
        assert fill_difference(100.0, 102.0) == pytest.approx(2.0)
        assert fill_difference(None, 102.0) is None
        assert fill_difference(100.0, "bad") is None
