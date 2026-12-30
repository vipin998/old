# trandFinder: Corrective Change Plan

**Scope:** Replay/preset selection, signal qualification, stability, execution state, risk, observability, and performance.  
**Evidence:** `new 33 17.txt`, `new 33 18.txt`, `new 33 19.txt` (28 Dec 2026 replay excerpts, logged 29 Dec 2026).  
**Status:** Implementation proposal, **not** verified source-code audit. Confirm semantics and tests against the actual repository before changing production behavior.

## 1. Executive decision

**Do not equate `ranked_winner` with `executable_preset`.** Separate research ranking, operational stability, statistically supported performance, current market entry eligibility, and final risk authorization. Keep existing reporting intact; gate new orders only after independent checks. Roll out in shadow mode, then paper trading, then controlled live release.

### Evidence and implications

| Observation | Evidence | Interpretation / action |
|---|---|---|
| Preset 7 ranked `OFF`, score -3.33, closed P&L -185.97, 2 trades | Log 18/19 | Ranking and authorization must be separate. Not proof an order was executed. |
| Presets 3 and 14 ranked `ACTIVE`, score 0, 0 trades (scans 127–129) | Log 19 | `ACTIVE` may reflect state history, not current profitability. Require separate performance qualification. |
| Preset 32 history: 116 closed, `pf20=0`, `exp20=-94.82`, streak 10; current summary 10 closed, P&L -572.91, 5 open | Log 18 | Review loss controls, time windows and whether open exposure is protected. Do not assume `pf20`/`exp20` units without code. |
| Preset 33: `best_tf=10min`, 2 closed, P&L -77.06, 0 open | Log 19 | Best among evaluated does not mean safe or profitable. |
| Preset promotions rewrite ledger, e.g. 7→16, 7→14, 14→3 | Log 19 | Verify attribution, immutable trade IDs and position preservation. |
| Reduced sweeps: 1, 3 or 27 presets; median duration 2.18s in log 19 versus 8.48s in log 18 | Logs 18/19 | Mix of workloads differs; cannot claim per-preset speedup. |
| `workers=12`, `persistent_spawn_pool`, `cache_hits=0`, `cache_misses=0` | Logs 18/19 | Instrument actual utilization and cache coverage. |
| Log 17 shows a `worker pool broken - completing serially` event | Log 17 | Verify fallback completes and publishes correct results. |
| `today-filter` removes prior trades while signals CSVs may remain populated | Log 17 | Clarify distinction between historical trades, today's trades, signal rows and executable orders. |

**Limitations:** These files are search extracts of application logs, not the entire repository or a complete trade ledger. Counts may overlap between extracts or represent repeated replay scans. Never aggregate them as independent days or unique trades.

## 2. Target architecture

```text
Market feed / historical replay
    ↓ data validation, timestamp/session integrity
Shared OHLCV + indicator cache (per symbol, TF, closed candle)
    ↓
Market context: HTF trend, volatility, sideways/transition regime
    ↓
Signal detector: EMA 9/15 cross, slope/angle, candle pattern
    ↓
Signal stage: DETECTED → SETUP → CONFIRMED / REJECTED
    ↓
Hard gates (data quality, session, direction, candle geometry)
    ↓
Soft confirmations (weighted confidence, no hidden veto)
    ↓
Preset research sweep + timeframe metrics
    ↓
Stability state + performance eligibility + challenger selection
    ↓
Execution authorization: market, position, loss, exposure, freshness
    ↓
ALLOW / WAIT / BLOCK (reason codes)
    ↓
Order adapter (paper/live) + immutable position ledger
    ↓
Reconciliation, exits, metrics, feedback and diagnostics
```

**Independence rule:** Exits, stops and reconciliation must continue even when entries are blocked, a preset is `OFF`, or a worker pool fails.

## 3. P0: Separate ranking, stability, eligibility and authorization

### Files to inspect
- `trading_engine/stability/engine.py`: `_apply_stability_engine_to_results`
- `trading_engine/execution/optimizer.py`: `best`
- `trading_engine/engine/preset_sweep.py`: `_run_all_presets`
- `trading_engine/engine/exec_state.py`: `_write_backtest_execution_state`
- `trading_engine/engine/exec_ledger.py`: `_merge_ledger`

### Data contract

```python
from dataclasses import dataclass, field
from enum import Enum

class Eligibility(str, Enum):
    ELIGIBLE = 'ELIGIBLE'
    OBSERVE = 'OBSERVE'
    OFF = 'OFF'
    INSUFFICIENT = 'INSUFFICIENT'

@dataclass(frozen=True)
class Decision:
    run_id: str
    symbol: str
    candle_close_ts: str
    preset_id: int | None
    timeframe: str | None
    signal_id: str | None
    side: str | None
    signal_stage: str
    ranked_winner_id: int | None
    stability_status: str
    performance_eligibility: Eligibility
    risk_approved: bool
    action: str  # ALLOW, WAIT, BLOCK
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
```

### Invariants
1. A ranked winner can exist with `OFF` or `OBSERVE`; that is a **reporting** result only.
2. `ALLOW` requires `CONFIRMED` signal, `ACTIVE` stability, `ELIGIBLE` performance, all hard gates, fresh data, and risk approval.
3. Missing, stale, conflicting or insufficient data yields `WAIT`/`BLOCK`, never implicit approval.
4. All rejection decisions retain ranked candidate, metric window, threshold, and reason codes.
5. Do not reinterpret existing `ACTIVE` semantics silently; introduce explicit `performance_eligibility` alongside it.

```python
def authorize(signal, ranked, stability, performance, risk):
    reasons = []
    if signal.stage != 'CONFIRMED': reasons.append('SIGNAL_NOT_CONFIRMED')
    if stability != 'ACTIVE': reasons.append('STABILITY_NOT_ACTIVE')
    if performance != 'ELIGIBLE': reasons.append('PERFORMANCE_NOT_ELIGIBLE')
    if not risk.ok: reasons.extend(risk.reasons)
    return ('ALLOW' if not reasons else 'BLOCK', tuple(reasons))
```

**Tests:** Parametrize all statuses and zero-trade cases; assert no `ALLOW` for `OFF`, `OBSERVE`, insufficient history, stale bars or risk failure. Verify rankings still appear in reports when execution is blocked.

## 4. P0: Loss limits and position lifecycle

Implement **entry-only** circuit breakers; do not stop managing existing positions.

- Suggested initial paper-trading defaults (configurable, not established by logs): risk per trade ≤0.25–0.5% of allocated strategy capital; daily realized + worst-case open loss limit 1–2%; 3 consecutive losses → cooldown; no new entries after kill switch.
- Risk sizing: `qty = floor(allowed_rupee_risk / (abs(entry - stop) * instrument_multiplier + estimated_cost_per_unit))`; validate lot size, margin, tick size, slippage, fees and option liquidity. Reject zero/negative stop distance.
- Enforce max simultaneous positions, max correlated exposure across timeframes/presets, max trades per session, and order-rate limits.
- Every position has an immutable `trade_id`, `entry_preset_id`, `entry_tf`, `entry_signal_id`, `entry_ts`, stop/target, quantity, broker/order IDs, realized P&L and lifecycle state.
- Preset promotion changes **future entry policy**, not ownership of existing positions. Existing stops/exits remain active.
- Reconcile broker positions and fills before enabling live orders; use idempotency keys for retries and replay restarts.
- For NIFTY options, include bid/ask spread, lot size, premium liquidity, expiry, option Greeks when available, and maximum acceptable slippage. Never infer order fills from candle closes alone.

**Tests:** Promotion with open positions; partial fill; rejected order; duplicate callback; restart; missing stop; risk limit reached; same underlying exposed in multiple timeframes; stop/target same bar (conservative fill rule).

## 5. P0/P1: Timeframe optimizer correctness

Current `best()` may log a zero-closed-trade timeframe. Preserve a research `best_available_tf`, but add `qualified_tf` that may be `None`.

- Track per `(preset, symbol, timeframe, evaluation_window)`: closed count, open count, gross/net P&L, fees, slippage, win rate, expectancy, profit factor, drawdown, average R, exposure and last-trade timestamp.
- Treat 0 trades as **undefined** win rate/expectancy/PF, not proof of 0% win rate or 0 P&L superiority.
- Set minimum evidence for **performance promotion**, e.g. ≥20 closed trades in a rolling training window (provisional; tune with walk-forward evaluation). For 0–19, report `INSUFFICIENT`.
- Rank only eligible timeframes for execution; if none qualify, `qualified_tf=None` and `WAIT`.
- Use net expectancy and max drawdown alongside PF; prohibit choosing based solely on profit factor with tiny samples.
- Add tie-breaking that is deterministic and logged; compare TFs over equivalent chronological cutoffs and avoid look-ahead.
- Distinguish historical optimization window from replay-day outcomes; never optimize on future candles relative to the replay timestamp.

**Tests:** All zero trades; one winning trade; all losing trades; open-only positions; ties; missing candles; negative P&L in every TF; walk-forward split and no future leakage.

## 6. P1: Signal stages, gates and early-entry controls

Retain your two-layer model: **execution TF** (EMA 9/15, candle pattern, slope, ADX) and **market context/HTF** (trend, regime, volatility). Do not require every optional confirmation simultaneously.

### Signal state machine
- `DETECTED`: crossover or reversal precursor observed.
- `SETUP`: price/body geometry and candle pattern plausible; log early watch signal.
- `CONFIRMED`: required hard gates pass and minimum soft score is reached at a **closed candle**.
- `REJECTED/EXPIRED`: failure reason, timeout or invalidation; never silently disappear.

### Hard gates versus soft evidence
- **Hard:** valid OHLCV, closed bar, session/expiry validity, no stale HTF values, side consistent with direction, configured candle body placement, risk and spread limits.
- **Soft:** EMA slope strength/acceleration, ADX, volume, HTF alignment, candle-pattern quality, momentum, distance to EMA. Use weighted score with transparent threshold; never allow score to bypass risk gates.
- Configurable body-below/above-EMA percentage: `100%` or `75%` using actual body interval intersection, with zero-body doji handled separately.
- Candle/EMA 'angles' are not invariant to chart scaling. Prefer normalized slope `(EMA[t]-EMA[t-k])/(k*ATR[t])` and `atan` only for a consistent derived display; document denominator and zero-ATR behavior. Use symmetrical buy/sell sign conventions.
- Separate sideways market handling: avoid trend-following entries when regime says sideways unless a dedicated mean-reversion strategy is explicitly qualified.
- Log **first detected time**, confirmed time, rejected reason and bars-to-confirm to quantify early-entry latency and signal starvation.

**Tests:** Bull/bear symmetry, crossover on boundary, 75%/100% body cases, doji, zero ATR, EMA equality, HTF partial bar, duplicate signals and expiry of unconfirmed setup.

## 7. P1: Stability switching and challenger policy

- Define explicit state transitions: `INSUFFICIENT → OBSERVE → ACTIVE → COOLDOWN/OFF`; store timestamps and reason codes.
- Prevent frequent flip-flops using hysteresis: proposed 10–20% improvement in risk-adjusted score, at least 3 completed scans before promotion, and a 15–30 minute cooldown after demotion. These are test parameters, **not** validated trading thresholds.
- Preserve a stable incumbent for cheap scans, but evaluate 2–3 challengers periodically; full sweep after downgrade, regime shift, repeated loss, data change or fixed interval.
- An `OFF` incumbent may remain ranked for diagnostics but must not be sole executable candidate.
- Keep selection state per `(symbol, market regime, session)` where appropriate; never share replay-day state with live trading accidentally.
- Avoid future leakage from persistent stability state: replay must load a snapshot valid at or before the replay timestamp.

**Tests:** 7↔16 flip-flop; OFF incumbent; no eligible challenger; promotion with open trade; restart and snapshot rollback; replay reproducibility.

## 8. P1: Ledger and state persistence

- Make the execution ledger append-only (events: `SIGNAL`, `ORDER_SUBMITTED`, `FILL`, `STOP_UPDATED`, `EXIT`, `CANCEL`, `RECONCILED`). Materialize current state from events.
- Atomic state writes: temp file + fsync + rename, versioned schema, checksum and replay-run ID; preserve last-good snapshot.
- Separate `ranked_winner`, `selected_preset`, `authorized_preset`, and `position_owner_preset` fields.
- If a promotion triggers a ledger rewrite, assert identical trade IDs, open quantities and realized P&L before/after; fail safely and alert on mismatch.
- Archive state with unique `(run_id, scan_id, timestamp)`; never overwrite unrelated replay sessions.
- Reconcile `signals`, `closed trades`, `open positions`, and `execution_state` counts with defined semantics; do not assume `signals_1min.csv rows=30` means 30 executable entries.

## 9. P2: Parallel performance and cache

- Benchmark by **equal workload** (same replay date, same preset set, same TF set, same candle count) before claiming speedups.
- Cache immutable OHLCV/resampled bars and shared indicators using keys `(symbol, tf, last_closed_ts, data_revision, indicator_params)`; preset-specific outputs use a separate config hash.
- Precompute EMA9/15, ATR, ADX and HTF context once per unique key. Invalidate on corrected data, new closed candle or config change.
- Keep `persistent_spawn_pool` if it outperforms serial on representative work; record `pool_init_ms`, queue wait, worker compute, serialization, fallback count and task errors.
- On broken pool: log exception + affected preset IDs; run serial fallback only for unfinished tasks, then verify complete result set before publishing. Avoid duplicate writes or partial winner promotion.
- Use bounded worker count, memory budget and timeouts; 12 configured workers is not evidence of 12 useful parallel workers.
- Instrument cache hits/misses **at each cache layer**; existing zeros could mean bypass or absent instrumentation.
- Target acceptance (provisional): full 27-preset sweep p95 <10 seconds on the same machine/workload; reduced sweep p95 <3 seconds, with no missing results. Adjust after baseline.

## 10. P2: Structured observability and diagnostics

Emit one JSON decision event per `(run_id, scan_id, preset, tf, candle_close_ts)`:

```json
{
  "run_id": "replay_20261228_091500", "scan_id": 129,
  "preset_id": 14, "timeframe": "1min", "symbol": "NIFTY",
  "signal_stage": "DETECTED", "hard_gates": {}, "soft_score": null,
  "stability_status": "ACTIVE", "performance_eligibility": "INSUFFICIENT",
  "ranked_winner": true, "authorized": false,
  "decision": "BLOCK", "reason_codes": ["INSUFFICIENT_CLOSED_TRADES"],
  "historical_window_end": null, "closed_trades": 0,
  "cache_layer": "indicators", "worker_id": null
}
```

The JSON above is a **schema example**, not an actual observed signal. Add exact source timestamps, config hash, optimizer score components, rank/eligibility reason, trade ID and execution result in implementation.

Dashboard panels: (1) detected/setup/confirmed/rejected funnel by TF; (2) rejection reasons; (3) eligible vs ranked presets; (4) P&L and drawdown by original preset; (5) state transitions; (6) worker/cache latency; (7) replay-vs-live parity.

## 11. Rollout sequence and acceptance criteria

| Phase | Change | Exit criteria |
|---|---|---|
| 0. Baseline | Freeze current config; capture replay outputs and source revision | Reproducible baseline and metric definitions documented |
| 1. Safety | Independent eligibility gate; entry-only kill switches | No new entry for OFF/OBSERVE/INSUFFICIENT; exits still work |
| 2. Persistence | Immutable trade ownership; atomic state; reconciliation | Promotions preserve open positions and P&L exactly |
| 3. Optimizer | Qualified timeframe separate from best available | Zero-trade/negative-only cases never auto-authorize |
| 4. Signal flow | DETECTED/SETUP/CONFIRMED; gates/score | Every candidate has explicit disposition and timestamps |
| 5. Stability | Hysteresis, cooldown, challenger sweeps | No flip-flop on unchanged inputs; replay deterministic |
| 6. Performance | Shared cache, instrumented worker fallback | Complete results; measured p50/p95 gains at equal workload |
| 7. Release | Shadow → paper → small controlled live | No state divergence, orphan orders or unexplained authorizations |

### Mandatory automated test suites

1. **Unit:** eligibility matrix, risk sizing, timeframe qualification, slope normalization, candle geometry, regime gate.
2. **Integration:** sweep → ranking → decision → ledger → exports; worker failure; restart; duplicate events.
3. **Replay regression:** same historical candles/config produce identical signals, fills, decisions and final state; no future data.
4. **Adversarial:** zero trades, all losses, missing prices, stale candles, sudden regime change, market gaps, broker rejection, crash during promotion.
5. **Performance:** serial versus 4/8/12 workers, warm/cold cache, 1/3/27 presets, p50/p95 and peak RAM.

## 12. Developer implementation checklist

- [ ] Read and map actual function signatures and callers in the five priority modules.
- [ ] Confirm definitions of `ACTIVE`, `OBSERVE`, `OFF`, `pf20`, `exp20`, `closed_trades`, and `best_tf`.
- [ ] Add versioned decision/eligibility types without breaking existing CSV consumers.
- [ ] Put authorization at a **single** order-entry boundary; ensure every path uses it.
- [ ] Keep position exits independent of authorization.
- [ ] Preserve position owner on preset switch; add reconciliation assertions.
- [ ] Separate best-available TF from qualified TF.
- [ ] Make hard gates and soft score configurable per preset/TF with visible reasons.
- [ ] Add stability hysteresis and challenger refresh.
- [ ] Add structured metrics, worker exception traces and cache-layer counters.
- [ ] Test with all three supplied replay excerpts and a complete source-data replay.
- [ ] Release behind flags: `decision_gate_v2`, `qualified_tf_v2`, `ledger_v2`, `stability_hysteresis_v2`, `shared_indicator_cache_v2`.
- [ ] Provide immediate rollback to previous read-only ranking/reporting behavior; never roll back by deleting live trade history.

## 13. Explicit non-goals and cautions

- Do not claim logs prove real broker orders, broker fills or a specific root-cause bug.
- Do not treat repeated scan rankings as independent performance observations.
- Do not loosen every signal filter to solve starvation; measure the rejection funnel first.
- Do not promote a preset merely because it has the highest score or `ACTIVE` label.
- Do not optimize on the replay day's future outcomes.
- Do not change multiple entry/risk rules simultaneously without an A/B replay and regression baseline.

**Definition of done:** Every proposed entry is traceable from closed candle to signal, gates, stability, performance, risk and order decision; no blocked preset can open a trade; existing positions survive preset switches; replay results are reproducible; and performance improvements are measured on equivalent workloads.
