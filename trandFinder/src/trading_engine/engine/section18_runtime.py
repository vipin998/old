"""Section 18 runtime: shared LIVE / HISTORICAL replay / PAPER pipeline glue.

This orchestrator composes the opt-in Section 18 components around the
existing, unchanged shared flow:

    transport (WS or recorded ticks)
      -> TickStreamGuard (normalize / dedup / out-of-order / exchange-time)
      -> LiveBarBuilder -> LiveBarStore (existing finalized 1m bars)
      -> MultiTimeframeAggregator (incremental 1/2/3/5-min + provisional)
      -> IncrementalIndicatorSet (confirmed state + non-mutating preview)
      -> EarlyEntryStateMachine (WATCH/READY/TRIGGERED/CONFIRMED/...)
      -> SignalRegistry (persistent dedup + lifecycle)
      -> Execution adapter (PAPER default; optional bridge-routing intent)
      -> OperationalMonitor (feed health, latency P50/P95/P99, metrics)
      -> optional ShadowModeComparator (baseline vs candidate, never executed)

The existing strategy sweep / preset ranking / execution_state writer remain
the baseline path; this runtime never duplicates strategy logic and never
places orders. The only order route remains the existing optionChain bridge.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from trading_engine.candles.multi_timeframe import (
    MultiTimeframeAggregator,
    _parse_timeframes,
    bucket_label,
)
from trading_engine.engine.signal_registry import SignalRegistry
from trading_engine.execution.adapters import (
    ExecutionMode,
    make_execution_adapter,
    resolve_execution_mode,
)
from trading_engine.market_data.feed_health import FeedState
from trading_engine.market_data.tick_normalizer import TickStreamGuard
from trading_engine.monitoring.candidate_audit import (
    CandidateAuditWriter,
    build_audit_record,
    join_early_entry_state,
    make_candidate_id,
)
from trading_engine.monitoring.operational import OperationalMonitor
from trading_engine.monitoring.shadow import (
    ShadowModeComparator,
    baseline_signals_from_state,
)
from trading_engine.strategies.early_entry import EarlyEntryStateMachine
from trading_engine.strategies.incremental_indicators import IncrementalIndicatorSet

_log = logging.getLogger(__name__)


class Section18Runtime:
    """Owns Section 18 state for one live/replay session."""

    def __init__(self, config, session_dir: str, clock, logger=None,
                 warmup_df: Optional[pd.DataFrame] = None):
        self.config = config
        self.session_dir = str(session_dir)
        self.clock = clock
        self._logger_cb = logger
        self.data_mode = str(getattr(config, "data_mode", "LIVE") or "LIVE").upper()
        self.data_mode = "HISTORICAL" if self.data_mode == "HISTORICAL" else "LIVE"
        self.source_label = "historical" if self.data_mode == "HISTORICAL" else "live"
        self.symbol = str(getattr(config, "symbol", "") or "")
        self.exec_mode, self.live_orders_enabled = resolve_execution_mode(config)
        if self.data_mode == "HISTORICAL":
            self.mode = "HISTORICAL"
        elif self.exec_mode is ExecutionMode.LIVE_BRIDGE and self.live_orders_enabled:
            self.mode = "LIVE"
        else:
            self.mode = "PAPER"
        self.out_dir = os.path.join(self.session_dir, "section18")
        os.makedirs(self.out_dir, exist_ok=True)
        self.events_path = os.path.join(self.out_dir, "early_entry_events.jsonl")

        self.timeframes = _parse_timeframes(
            getattr(config, "section18_mtf_timeframes", "1,2,3,5")
        )
        self.monitor = OperationalMonitor(
            mode=self.mode,
            data_mode=self.data_mode,
            execution_mode=self.exec_mode.value,
            paper_trading=(self.exec_mode is ExecutionMode.PAPER),
            live_orders_enabled=self.live_orders_enabled,
            stale_timeout_sec=float(
                getattr(config, "live_feed_stale_tick_timeout_sec", 30) or 30
            ),
            clock=lambda: self.clock.now(),
            logger=logger,
        )
        self.tick_guard = TickStreamGuard(strict_exchange_time=True)
        self.aggregator = MultiTimeframeAggregator(self.timeframes)
        self._incremental_enabled = bool(
            getattr(config, "section18_incremental_indicators", True)
        )
        self._stale_degradation_enabled = bool(
            getattr(config, "section18_stale_feed_degradation", True)
        )
        self.indicators = IncrementalIndicatorSet(
            self.timeframes,
            min_warmup_bars=int(getattr(config, "section18_min_warmup_bars", 30) or 30),
            config=config,
        )
        self._seen_labels: Dict[int, set] = {tf: set() for tf in self.timeframes}
        self._warmup_cutoff = None
        self._warmup_open_labels: Dict[int, Optional[pd.Timestamp]] = {
            tf: None for tf in self.timeframes
        }
        self._first_live_bar_ts: Optional[pd.Timestamp] = None
        self.last_provisional: Dict[str, Dict[str, Any]] = {}
        self.finalized_tf_bars: Dict[str, List[Dict[str, Any]]] = {
            f"{tf}min": [] for tf in self.timeframes
        }
        self.last_update: Dict[str, Any] = {}

        self.registry: Optional[SignalRegistry] = None
        if bool(getattr(config, "section18_signal_registry", True)):
            self.registry = SignalRegistry(
                os.path.join(self.out_dir, "signal_registry.json"),
                mode=self.exec_mode.value,
                symbol=self.symbol,
                clock=lambda: str(self.clock.now()),
            )
        self.early_machines: Dict[str, EarlyEntryStateMachine] = {}
        if (self._incremental_enabled
                and bool(getattr(config, "section18_early_entry", True))):
            allow_prov = bool(
                getattr(config, "section18_early_entry_allow_provisional", True)
            )
            expiry = int(getattr(config, "section18_early_entry_expiry_bars", 3) or 3)
            for tf in self.timeframes:
                key = f"{tf}min"
                self.early_machines[key] = EarlyEntryStateMachine(
                    symbol=self.symbol, timeframe=key,
                    allow_provisional=allow_prov, expiry_bars=expiry,
                    enabled=True,
                )
        self.execution_adapter = make_execution_adapter(
            config, registry=self.registry, health=self.monitor.health,
            clock=lambda: self.clock.now(),
        )
        self.execution_outcomes: List[Dict[str, Any]] = []
        self.shadow: Optional[ShadowModeComparator] = None
        self._shadow_candidate_events: List[Dict[str, Any]] = []
        self.candidate_audit: Optional[CandidateAuditWriter] = None
        self._candidate_audit_pending: Dict[str, Dict[str, Any]] = {}
        if bool(getattr(config, "section18_shadow_mode", False)):
            self.shadow = ShadowModeComparator(
                self.out_dir, logger=logger,
            )
        if (self.shadow is not None
                or bool(getattr(config, "signal_decision_engine_enabled", False))):
            self.candidate_audit = CandidateAuditWriter(
                self.out_dir, logger=logger,
            )

        self._closed = False
        self._seed(warmup_df)

    # ------------------------------------------------------------------
    # seeding
    # ------------------------------------------------------------------
    @staticmethod
    def _ist_label(value) -> Optional[pd.Timestamp]:
        if value is None:
            return None
        try:
            ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
            if pd.isna(ts):
                return None
            if ts.tzinfo is None:
                return ts.tz_localize("Asia/Kolkata")
            return ts.tz_convert("Asia/Kolkata")
        except Exception:
            return None

    def _seed(self, warmup_df: Optional[pd.DataFrame]) -> None:
        seeded_rows = 0
        if warmup_df is not None and not getattr(warmup_df, "empty", True):
            seeded_rows = self.aggregator.seed(warmup_df)
            try:
                labels = [
                    self._ist_label(v)
                    for v in warmup_df["datetime"].tolist()
                ]
                labels = [ts for ts in labels if ts is not None]
                if labels:
                    self._warmup_cutoff = max(labels)
            except Exception:
                self._warmup_cutoff = None
        for tf in self.timeframes:
            key = f"{tf}min"
            # Seed confirmed indicator state ONLY from finalized warm-up
            # buckets. Any bucket still open at the end of warm-up stays in
            # the aggregator and is applied exactly once when it closes with
            # live bars (never double-counted).
            finalized: List[Dict[str, Any]] = []
            for bar in self.aggregator.finalized_bars(tf):
                label = self._ist_label(bar.get("datetime"))
                if label is None:
                    continue
                clean = dict(bar)
                clean["datetime"] = label
                finalized.append(clean)
                self._seen_labels[tf].add(label)
            self.finalized_tf_bars[key] = finalized
            if self._incremental_enabled:
                self.indicators.seed(key, finalized)
            current = self.aggregator.current_forming(tf)
            self._warmup_open_labels[tf] = (
                self._ist_label(current.get("datetime")) if current else None
            )
        self.monitor.set_counter("warmup_bars_seeded", seeded_rows)
        self.monitor.set_counter("seeded_timeframes", len(self.timeframes))

    # ------------------------------------------------------------------
    # tick lane (called by LiveFeedDriver)
    # ------------------------------------------------------------------
    def accept_tick(self, raw_tick):
        decision = self.tick_guard.observe(
            raw_tick,
            recv_ts=getattr(raw_tick, "recv_ts_ist", None),
            source=self.source_label,
        )
        if not decision.accepted or decision.tick is None:
            self.monitor.observe_invalid_tick(decision.reason)
            self.monitor.set_counter("duplicates", self.tick_guard.duplicates)
            self.monitor.set_counter("out_of_order", self.tick_guard.out_of_order)
            return decision
        norm = decision.tick
        self.monitor.observe_tick(
            norm, now=self.clock.now(), exchange_ts=norm.exchange_ts
        )
        if bool(getattr(self.config, "section18_latency_monitoring", True)):
            if norm.ingest_latency_ms is not None and norm.ingest_latency_ms >= 0:
                self.monitor.record_latency(
                    "tick_ingest_to_recv_ms", norm.ingest_latency_ms
                )
        self.monitor.set_counter("ticks_accepted", self.tick_guard.accepted)
        return decision

    def on_idle_poll(self, now=None) -> FeedState:
        state = self.monitor.evaluate_health(now if now is not None else self.clock.now())
        self.monitor.set_counter("ticks_seen", self.tick_guard.accepted + self.tick_guard.rejected)
        return state

    def on_reconnect_attempt(self) -> None:
        self.monitor.health.on_disconnect()
        self.monitor.increment("reconnect_attempts")

    def confirm_resume(self) -> bool:
        was = self.monitor.health.state
        ok = self.monitor.health.resume(reconciled=True)
        if ok:
            self._emit(
                f"feed reconciled and resumed | previous={was.value} | new_signals_allowed=True"
            )
        return ok

    def new_signals_allowed(self) -> bool:
        if not self._stale_degradation_enabled:
            return True
        return self.monitor.can_open_new_signals(self.clock.now())

    def _maybe_resume_after_new_bars(self, new_bars: List[Dict[str, Any]]) -> None:
        if self.monitor.health.state == FeedState.RECOVERING and new_bars:
            self.confirm_resume()

    # ------------------------------------------------------------------
    # bar lane
    # ------------------------------------------------------------------
    def on_poll(self, new_bars: List[Dict[str, Any]],
                forming_bar: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        started = time.perf_counter()
        events: List[Dict[str, Any]] = []
        # Fresh data after a stale episode: reconcile/resume BEFORE processing
        # so a confirmed signal on the first recovered bar is not dropped.
        if (self.monitor.health.state == FeedState.RECOVERING
                and (new_bars or forming_bar is not None)):
            self.confirm_resume()
        for bar in new_bars or []:
            events.extend(self._process_finalized_bar(bar))
        if forming_bar is not None and bool(
            getattr(self.config, "section18_forming_bars", True)
        ):
            events.extend(self.process_forming_bar(forming_bar))
        self.on_idle_poll()
        self._maybe_resume_after_new_bars(new_bars or [])
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if bool(getattr(self.config, "section18_latency_monitoring", True)):
            self.monitor.record_latency("decision_ms", elapsed_ms)
        self.last_update = {
            "finalized_bars": len(new_bars or []),
            "events": events,
            "feeding": self.monitor.snapshot()["feed_health"]["state"],
            "elapsed_ms": elapsed_ms,
        }
        return self.last_update

    def _is_warmup_only_bucket(self, tf_minutes: int,
                               label: pd.Timestamp) -> bool:
        """True for the bucket left open at warm-up end when it is closed by
        a later live bucket (gap) without ever receiving a live 1m bar."""
        open_label = self._warmup_open_labels.get(tf_minutes)
        if open_label is None or label != open_label:
            return False
        if self._first_live_bar_ts is None:
            return True
        try:
            first_label = bucket_label(self._first_live_bar_ts, tf_minutes)
        except Exception:
            return False
        return first_label > label

    def _process_finalized_bar(self, bar: Dict[str, Any]) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if not bar:
            return events
        bar_ts = self._ist_label(bar.get("datetime"))
        if bar_ts is None:
            return events
        if self._first_live_bar_ts is None:
            self._first_live_bar_ts = bar_ts
        normalized = dict(bar)
        normalized["datetime"] = bar_ts

        update = self.aggregator.update(normalized)
        for raw_tf_bar in update.finalized:
            tf = raw_tf_bar.get("timeframe", "1min")
            try:
                tf_minutes = int(str(tf).replace("min", ""))
            except ValueError:
                tf_minutes = 1
            label = self._ist_label(raw_tf_bar.get("datetime"))
            if label is None:
                continue
            seen = self._seen_labels.setdefault(tf_minutes, set())
            if label in seen:
                continue
            seen.add(label)
            tf_bar = dict(raw_tf_bar)
            tf_bar["datetime"] = label
            self.finalized_tf_bars.setdefault(tf, []).append(dict(tf_bar))
            self._record_signal_counters(tf)
            if not self._incremental_enabled:
                continue
            snapshot = self.indicators.update(tf, tf_bar)
            if not snapshot:
                continue
            machine = self.early_machines.get(tf)
            if machine is None:
                continue
            if self._is_warmup_only_bucket(tf_minutes, label):
                continue
            if self._is_warmup_ts(label):
                continue
            for ev in machine.on_update(snapshot, completed=True):
                self._handle_event(ev)
                events.append(ev.to_dict())
        return events

    def process_forming_bar(self, forming_bar: Dict[str, Any]) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if not forming_bar:
            return events
        if not self._incremental_enabled:
            return events
        if not bool(getattr(self.config, "section18_forming_bars", True)):
            return events
        if not self.early_machines:
            return events
        try:
            provisional_bars = self.aggregator.preview(forming_bar)
        except Exception:
            return events
        for tf_minutes, tf_bar in provisional_bars.items():
            tf = f"{tf_minutes}min"
            snapshot = self.indicators.preview(tf, tf_bar)
            if not snapshot:
                continue
            self.last_provisional[tf] = snapshot
            machine = self.early_machines.get(tf)
            if machine is None:
                continue
            for ev in machine.on_update(snapshot, completed=False):
                self._handle_event(ev)
                events.append(ev.to_dict())
        return events

    def _is_warmup_ts(self, ts) -> bool:
        if self._warmup_cutoff is None:
            return False
        try:
            return pd.Timestamp(ts) <= pd.Timestamp(self._warmup_cutoff)
        except Exception:
            return False

    def _record_signal_counters(self, tf: str) -> None:
        self.monitor.increment("tf_bars_processed")

    # ------------------------------------------------------------------
    # events / registry / execution / shadow
    # ------------------------------------------------------------------
    def _handle_event(self, ev) -> None:
        data = ev.to_dict() if hasattr(ev, "to_dict") else dict(ev)
        data["mode"] = self.mode
        self.monitor.increment(f"early_state_{str(data.get('state', '')).lower()}")
        try:
            with open(self.events_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(data, default=str) + "\n")
        except Exception:
            pass
        if self.registry is not None:
            self.registry.ingest_early_entry_events([ev])
        state = str(data.get("state", "")).upper()
        if self.candidate_audit is not None:
            self._record_candidate_audit_event(data, state)
        if state == "CONFIRMED" and data.get("completed_candle"):
            self._shadow_candidate_events.append({
                "signal_id": data.get("signal_id"),
                "direction": "LONG" if data.get("direction") == "LONG" else "SHORT",
                "timeframe": data.get("timeframe"),
                "timestamp": data.get("timestamp"),
                "price": data.get("price"),
                "state": "CONFIRMED",
            })
            self._submit_confirmed(data)

    def _record_candidate_audit_event(self, data: Dict[str, Any],
                                      state: str) -> None:
        """Queue/emit one candidate-audit row per early-entry candidate.

        Lifecycle state is joined from ``EarlyEntryStateMachine.history`` at
        audit time (by event timestamp), never written as a strategy dataframe
        column.  Terminal states are emitted immediately; non-terminal states
        are emitted at the next shadow comparison or close.
        """
        direction = str(data.get("direction") or "").upper()
        if direction not in ("LONG", "SHORT"):
            direction = ""
        direction_value = 1 if direction == "LONG" else (-1 if direction == "SHORT" else 0)
        signal_id = str(data.get("signal_id") or "")
        ts = data.get("timestamp")
        timeframe = data.get("timeframe") or ""
        key = signal_id or make_candidate_id(
            self.symbol, timeframe, ts, direction_value, "EARLY_ENTRY"
        )
        existing = self._candidate_audit_pending.get(key)
        # Keep the candidate's bar_end (first event timestamp) stable across
        # WATCH -> READY -> TRIGGERED -> CONFIRMED transitions so the
        # deterministic CAND- id derived from symbol|tf|bar_end|dir|method
        # does not change as the lifecycle advances.
        bar_end = existing.get("bar_end") if existing else ts
        candidate_id = make_candidate_id(
            self.symbol, timeframe, bar_end, direction_value, "EARLY_ENTRY"
        )
        # Stable disambiguator only when another live candidate already owns
        # the same base key.
        for other_key, other in self._candidate_audit_pending.items():
            if other_key != key and other.get("candidate_id") == candidate_id:
                candidate_id = make_candidate_id(
                    self.symbol, timeframe, bar_end, direction_value,
                    "EARLY_ENTRY", disambiguator=key,
                )
                break
        stage = {
            "WATCH": "EARLY",
            "READY": "EARLY",
            "TRIGGERED": "EARLY",
            "CONFIRMED": "CONFIRMED",
            "REJECTED": "REJECTED",
            "EXPIRED": "REJECTED",
        }.get(state, "NO_SIGNAL")
        completed = bool(data.get("completed_candle"))
        executable = state == "CONFIRMED" and completed
        block_reason = ""
        if state in ("REJECTED", "EXPIRED"):
            block_reason = str(data.get("reason") or state)
        elif state in ("WATCH", "READY", "TRIGGERED"):
            block_reason = "EARLY_NOT_CONFIRMED"
        record = build_audit_record(
            instrument=self.symbol,
            timeframe=timeframe,
            bar_end=bar_end,
            entry_method="EARLY_ENTRY",
            candidate_direction=direction_value,
            raw_pattern=str(data.get("reason") or ""),
            pattern_eligible=state not in ("REJECTED", "EXPIRED"),
            execution_alignment="ALIGNED" if direction else "",
            htf_alignment="",
            regime_alignment="",
            chop_veto=False,
            market_state="",
            early_entry_state=state,
            signal_stage=stage,
            hard_gate_passed=state not in ("REJECTED", "EXPIRED"),
            signal_executable=executable,
            legacy_signal=0,
            proposed_signal=(direction_value if executable else 0),
            signal_block_reason=block_reason,
            feature_available_at=ts,
            candidate_id=candidate_id,
        )
        self._candidate_audit_pending[key] = record
        if state in ("CONFIRMED", "REJECTED", "EXPIRED"):
            # Emit only the terminal candidate so in-flight candidates keep
            # exactly one final audit row at their own terminal event.
            self.flush_candidate_audit(keys=[key])

    def flush_candidate_audit(self, keys: Optional[List[str]] = None) -> int:
        """Write pending audit rows, joining lifecycle state at flush time."""
        if self.candidate_audit is None or not self._candidate_audit_pending:
            return 0
        history: List[Any] = []
        for machine in self.early_machines.values():
            history.extend(machine.history)
        if keys is None:
            selected_keys = list(self._candidate_audit_pending.keys())
        else:
            selected_keys = [
                k for k in keys if k in self._candidate_audit_pending
            ]
        if not selected_keys:
            return 0
        pending_records = [
            self._candidate_audit_pending[k] for k in selected_keys
        ]
        records = join_early_entry_state(pending_records, history)
        try:
            written = len(self.candidate_audit.write_many(records))
        except Exception:
            written = 0
        for k in selected_keys:
            self._candidate_audit_pending.pop(k, None)
        return written

    def _submit_confirmed(self, data: Dict[str, Any]) -> None:
        """Route a confirmed signal to the paper-safe execution adapter."""
        signal = dict(data)
        signal["state"] = "CONFIRMED"
        signal["provisional"] = False
        # Paper fills use the confirmed close as the observable market price;
        # bridge mode only returns a routing intent and sends nothing.
        try:
            price = float(data.get("price"))
        except (TypeError, ValueError):
            return
        if not self.new_signals_allowed():
            # Stale-feed degradation contract: block NEW signals, preserve
            # existing positions (nothing here touches positions/ledger).
            record = {
                "status": "BLOCKED_STALE_FEED",
                "signal_id": str(data.get("signal_id", "")),
                "mode": self.exec_mode.value,
                "broker_order_sent": False,
                "simulated": self.exec_mode is ExecutionMode.PAPER,
                "market_price": price,
                "fill_price": None,
                "fill_model": "blocked_stale_feed",
                "reasons": ["stale_feed_new_signals_blocked"],
                "bridge_route": "",
                "submitted_at": str(self.clock.now()),
            }
            self.execution_outcomes.append(record)
            self.monitor.increment("signals_blocked_stale_feed")
            self._emit(
                f"confirmed signal blocked (stale feed) | signal_id={record['signal_id']} "
                f"| positions_preserved=True"
            )
            return
        outcome = self.execution_adapter.submit(
            signal, price, now=self.clock.now()
        )
        record = outcome.to_dict()
        record["submitted_at"] = str(self.clock.now())
        self.execution_outcomes.append(record)
        mode = record.get("mode")
        status = record.get("status")
        self.monitor.increment(f"execution_{str(status).lower()}")
        if status == "PAPER_FILLED":
            self.monitor.increment("paper_fills")
        elif status == "PENDING_BRIDGE":
            self.monitor.increment("live_bridge_intents")
        elif status == "REJECTED":
            self.monitor.increment("execution_rejected")
        if self.registry is not None:
            self.registry.save()

    def after_iteration(self, state_path: Optional[str] = None,
                        state_dir: Optional[str] = None) -> None:
        """Sync persistent registry with execution_state and run shadow compare."""
        state = None
        path = state_path
        if not path and state_dir:
            try:
                matches = sorted(
                    f for f in os.listdir(state_dir)
                    if f.startswith("execution_state_") and f.endswith(".json")
                )
                if matches:
                    path = os.path.join(state_dir, matches[-1])
            except Exception:
                path = None
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    state = json.load(handle)
            except Exception:
                state = None
        if state and self.registry is not None:
            self.registry.sync_execution_state(state)
        if self.shadow is not None and state is not None:
            baseline = baseline_signals_from_state(state)
            candidate = list(self._shadow_candidate_events)
            summary = self.shadow.compare(
                baseline, candidate,
                window=str(self.clock.now()),
            )
            self.monitor.set_counter("shadow_matched", summary.matched)
            self.monitor.set_counter("shadow_baseline_only", summary.baseline_only)
            self.monitor.set_counter("shadow_candidate_only", summary.candidate_only)
            self._shadow_candidate_events = []
            self.flush_candidate_audit()

    # ------------------------------------------------------------------
    # reporting / close
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        early = {
            tf: machine.snapshot() for tf, machine in self.early_machines.items()
        }
        return {
            "mode": self.mode,
            "data_mode": self.data_mode,
            "execution_mode": self.exec_mode.value,
            "live_orders_enabled": self.live_orders_enabled,
            "timeframes": [f"{tf}min" for tf in self.timeframes],
            "tick_guard": self.tick_guard.stats(),
            "operational": self.monitor.snapshot(),
            "readiness": self.aggregator.readiness(
                int(getattr(self.config, "section18_min_warmup_bars", 30) or 30)
            ),
            "early_entry": {
                tf: {
                    "state": s["state"], "active": s["active"],
                    "signal_id": s["signal_id"],
                    "transition_counts": s["transition_counts"],
                }
                for tf, s in early.items()
            },
            "registry": self.registry.snapshot() if self.registry is not None else None,
            "execution_outcomes": list(self.execution_outcomes),
            "shadow": self.shadow.latest_summary() if self.shadow is not None else None,
        }

    def close(self) -> Dict[str, Any]:
        if self._closed:
            return self.snapshot()
        self._closed = True
        self.flush_candidate_audit()
        if self.registry is not None:
            self.registry.save()
        snap = self.snapshot()
        try:
            with open(os.path.join(self.out_dir, "runtime_summary.json"), "w",
                      encoding="utf-8") as handle:
                json.dump(snap, handle, indent=2, default=str)
        except Exception:
            pass
        if bool(getattr(self.config, "section18_operational_metrics", True)):
            self.monitor.write_snapshot(
                os.path.join(self.out_dir, "operational_metrics.json")
            )
            self.monitor.log_summary()
        return snap

    # ------------------------------------------------------------------
    # logging helper
    # ------------------------------------------------------------------
    def _emit(self, message: str) -> None:
        _log.info("[section18] %s", message)
        if self._logger_cb is not None:
            try:
                self._logger_cb(message)
            except Exception:
                pass
