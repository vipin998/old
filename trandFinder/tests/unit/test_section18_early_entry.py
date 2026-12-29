"""Section 18 unit tests: event-driven early-entry state machine (18.6).

Covers all six states (WATCH / READY / TRIGGERED / CONFIRMED / REJECTED /
EXPIRED), deterministic signal identity continuity across the WATCH -> READY ->
TRIGGERED -> CONFIRMED chain, per-episode WATCH dedup, provisional triggers
with completed-candle confirmation, and rejection when a completed candle
fails to confirm a provisional trigger.
"""

from __future__ import annotations

import pandas as pd
import pytest

from trading_engine.monitoring.candidate_audit import (
    build_audit_record,
    join_early_entry_state,
)
from trading_engine.strategies.early_entry import (
    EarlyEntryState,
    EarlyEntryStateMachine,
)

TS0 = pd.Timestamp("2026-12-21 09:15").tz_localize("Asia/Kolkata")


def snap(ts, close, *, direction=1, score=0.0, atr=10.0,
         prior_high=100.0, prior_low=80.0, ema_fast=None, ema_slow=None,
         regime="TRANSITION", ready_confirmed=True, ready_early=True):
    return {
        "datetime": ts,
        "close": close,
        "early_score": score,
        "direction_bias": direction,
        "atr": atr,
        "prior_high": prior_high,
        "prior_low": prior_low,
        "ema_fast": ema_fast if ema_fast is not None else close + 1,
        "ema_slow": ema_slow if ema_slow is not None else close,
        "regime": regime,
        "ready_confirmed": ready_confirmed,
        "ready_early": ready_early,
        "ready": ready_confirmed,
    }


def machine(**kw):
    defaults = dict(symbol="NIFTY", timeframe="1min", allow_provisional=True,
                    expiry_bars=3, enabled=True)
    defaults.update(kw)
    return EarlyEntryStateMachine(**defaults)


def states(events):
    return [e.state for e in events]


def ids(events):
    return [e.signal_id for e in events]


class TestWatchReadiness:
    def test_watch_then_ready_keeps_same_identity(self):
        m = machine()
        ev1 = m.on_update(snap(TS0, 95.0, score=0.20), completed=True)
        assert states(ev1) == [EarlyEntryState.WATCH.value]
        ev2 = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 95.0, score=0.30),
                          completed=True)
        assert states(ev2) == [EarlyEntryState.READY.value]
        assert ev2[0].previous_state == EarlyEntryState.WATCH.value
        assert ev1[0].signal_id == ev2[0].signal_id

    def test_watch_emitted_once_per_episode(self):
        m = machine()
        ev1 = m.on_update(snap(TS0, 95.0, score=0.20), completed=True)
        ev2 = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 95.0, score=0.20),
                          completed=True)
        assert states(ev1) == [EarlyEntryState.WATCH.value]
        assert ev2 == []

    def test_below_watch_score_no_events(self):
        m = machine()
        assert m.on_update(snap(TS0, 95.0, score=0.05), completed=True) == []

    def test_watch_requires_completed_candle(self):
        m = machine()
        assert m.on_update(snap(TS0, 95.0, score=0.20), completed=False) == []


class TestConfirmedPath:
    def test_ready_triggered_confirmed_on_completed_candles(self):
        m = machine()
        ready = m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        assert states(ready) == [EarlyEntryState.READY.value]
        # trigger = prior_high(100) + 0.05*atr(10) = 100.5
        done = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 101.0, score=0.30),
                           completed=True)
        assert states(done) == [EarlyEntryState.TRIGGERED.value,
                                EarlyEntryState.CONFIRMED.value]
        assert done[0].completed_candle is True
        assert done[1].completed_candle is True
        assert done[1].provisional is False
        assert all(e.signal_id == ready[0].signal_id for e in done)
        assert m.snapshot()["active"] is False
        assert m.snapshot()["state"] == EarlyEntryState.CONFIRMED.value

    def test_same_completed_candle_fed_twice_is_idempotent(self):
        m = machine()
        m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        assert m.on_update(snap(TS0, 96.0, score=0.30), completed=True) == []

    def test_direction_flip_rejects(self):
        m = machine()
        ready = m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        # SHORT-aligned snapshot (ema_fast < ema_slow keeps direction -1).
        reject = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 95.0,
                                  direction=-1, score=-0.30,
                                  ema_fast=94.0, ema_slow=95.0),
                             completed=True)
        assert states(reject) == [EarlyEntryState.REJECTED.value]
        assert reject[0].reason == "direction_flip"
        assert reject[0].signal_id == ready[0].signal_id

    def test_expiry_without_trigger(self):
        m = machine(expiry_bars=3)
        m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        for i in (1, 2):
            assert m.on_update(
                snap(TS0 + pd.Timedelta(minutes=i), 95.0, score=0.30),
                completed=True,
            ) == []
        expired = m.on_update(snap(TS0 + pd.Timedelta(minutes=3), 95.0,
                                   score=0.30), completed=True)
        assert states(expired) == [EarlyEntryState.EXPIRED.value]
        assert expired[0].reason == "expiry_without_trigger"

    def test_range_regime_rejects_completed(self):
        m = machine()
        m.on_update(snap(TS0, 95.0, score=0.30, regime="TREND_UP"),
                    completed=True)
        reject = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 95.0,
                                  score=0.30, regime="RANGE"), completed=True)
        assert states(reject) == [EarlyEntryState.REJECTED.value]
        assert reject[0].reason == "range_regime"


class TestProvisionalPath:
    def test_provisional_trigger_then_completed_confirmation(self):
        m = machine()
        ready = m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        prov = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 101.0,
                                score=0.30), completed=False)
        assert states(prov) == [EarlyEntryState.TRIGGERED.value]
        assert prov[0].provisional is True
        assert prov[0].completed_candle is False
        confirm = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 101.0,
                                   score=0.30), completed=True)
        assert states(confirm) == [EarlyEntryState.CONFIRMED.value]
        assert confirm[0].completed_candle is True
        assert all(e.signal_id == ready[0].signal_id
                   for e in prov + confirm)

    def test_provisional_trigger_failed_confirmation_rejects(self):
        m = machine()
        m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 101.0, score=0.30),
                    completed=False)
        reject = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 99.0,
                                  score=0.30), completed=True)
        assert states(reject) == [EarlyEntryState.REJECTED.value]
        assert reject[0].reason == "failed_confirmation"

    def test_provisional_disallowed_never_triggers(self):
        m = machine(allow_provisional=False)
        m.on_update(snap(TS0, 95.0, score=0.30), completed=True)
        assert m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 101.0,
                                score=0.30), completed=False) == []
        assert m.snapshot()["state"] == EarlyEntryState.READY.value
        # Completed confirmation still works afterwards.
        confirm = m.on_update(snap(TS0 + pd.Timedelta(minutes=1), 101.0,
                                   score=0.30), completed=True)
        assert states(confirm) == [EarlyEntryState.TRIGGERED.value,
                                   EarlyEntryState.CONFIRMED.value]


class TestNotReady:
    def test_not_ready_gates_all_paths(self):
        m = machine()
        assert m.on_update(snap(TS0, 95.0, score=0.30,
                                ready_confirmed=False, ready_early=False),
                           completed=True) == []
        assert m.on_update(snap(TS0, 95.0, score=0.30,
                                ready_confirmed=False, ready_early=False),
                           completed=False) == []

    def test_ready_early_gates_provisional_only(self):
        m = machine()
        # ready_confirmed=False blocks the completed path; ready_early=True
        # still allows provisional arming (no cross yet -> READY only).
        ev = m.on_update(snap(TS0, 95.0, score=0.30,
                              ready_confirmed=False, ready_early=True),
                         completed=False)
        assert states(ev) == [EarlyEntryState.READY.value]
        assert ev[0].provisional is True and ev[0].completed_candle is False


class TestStageStateSeparation:
    def test_no_strong_in_state_enum_and_allowed_stage_combinations(self):
        assert {s.value for s in EarlyEntryState} == {
            "WATCH", "READY", "TRIGGERED", "CONFIRMED", "REJECTED", "EXPIRED"
        }
        assert not hasattr(EarlyEntryState, "STRONG")

        m = machine()
        m.on_update(snap(TS0, 95.0, score=0.30), completed=True)  # READY
        trigger_ts = TS0 + pd.Timedelta(minutes=1)
        events = m.on_update(
            snap(trigger_ts, 101.0, score=0.30), completed=True
        )  # TRIGGERED + CONFIRMED
        assert states(events) == ["TRIGGERED", "CONFIRMED"]
        assert all(e.state != "STRONG" for e in m.history)

        # Per-bar signal_stage is independent of lifecycle state: the
        # combinations TRIGGERED+EARLY and CONFIRMED+STRONG are both allowed.
        base = dict(
            instrument="NIFTY",
            timeframe="1min",
            bar_end=str(trigger_ts),
            entry_method="EARLY_ENTRY",
            candidate_direction=1,
        )
        early_rec = build_audit_record(
            **base, signal_stage="EARLY", early_entry_state=""
        )
        strong_rec = build_audit_record(
            **base, signal_stage="STRONG", early_entry_state=""
        )
        joined_early = join_early_entry_state(
            [early_rec], [e for e in m.history if e.state == "TRIGGERED"]
        )[0]
        joined_strong = join_early_entry_state(
            [strong_rec], [e for e in m.history if e.state == "CONFIRMED"]
        )[0]
        assert (joined_early["early_entry_state"], joined_early["signal_stage"]) == (
            "TRIGGERED", "EARLY"
        )
        assert (joined_strong["early_entry_state"], joined_strong["signal_stage"]) == (
            "CONFIRMED", "STRONG"
        )
