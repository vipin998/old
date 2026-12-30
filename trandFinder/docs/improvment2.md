# improvment2.md — Review of improvment1.md: Corrected Implementation Plan

**Project:** trandFinder, EMA 9/15 strategy  
**Status:** Implemented behind default-off flags / shadow per `docs/improvment_implimentation.md` Phases 0–5 (see `indentified_logger.md`). Legacy defaults and the Phase 0 CSV contract are unchanged; activation of any behaviour/quality flag still requires the Phase 5 activation matrix and rollback parity check (flag off + Phase 0 snapshot + `tests/regression/test_live_session_equivalence.py`).  
**Basis:** User-supplied `improvment1.md` repository findings and subsequent technical review. Source files and line numbers have **not** been independently opened in this review. Verify against the checked-out commit before modifying production code. *(Historical review note preserved; implementation status reflects the later Phases 0–5 work.)*

## Executive verdict

`improvment1.md` substantially improves the original plan by identifying existing `early_entry.py`, `monitoring/shadow.py`, `incremental_indicators.py`, `funnel.py`, `signal_suppressor.py`, `config/schema.json` and regression tests. Retain its 18 PatternDetector backlog items, but incorporate the **seven corrections below** before implementation. The goal is to observe early opportunities without accidentally enabling unsafe entries or changing legacy decisions.

## 1. P0 — EARLY must not bypass the existing hard chop veto

**Issue in improvment1.md B.2:** It suggests a stage-aware EARLY policy could lift chop veto, while B.3 says hard gates cannot be bypassed. Those statements conflict.

**Correction:** Distinguish `candidate_detected`, `candidate_eligible` and `signal_executable`. Record early evidence even if a veto blocks execution. Under the existing hard-chop policy, `chop_veto=True` always produces `signal=0`, including for EARLY.

Illustrative example (based on the reported default chop thresholds):

```text
EMA direction: BUY
ADX: 17
EMA gap: 0.20 ATR
chop_veto: True
candidate_direction: +1
signal_stage: EARLY
signal_executable: False
signal_block_reason: CHOP_VETO
signal: 0
```

A future alternative early-entry chop policy requires its own explicit configuration, risk controls, tests and out-of-sample approval; it must not silently override `chop_veto_enabled`.

**Acceptance:** No EARLY, CONFIRMED or STRONG candidate can execute when a configured hard veto is active. Candidates and reasons remain visible in diagnostics.

## 2. P0 — Keep per-bar signal stages independent of EarlyEntryState

**Issue in improvment1.md B.2:** The proposed one-to-one mapping of provisional EARLY to `TRIGGERED`, completed EARLY to `READY`, and CONFIRMED to `CONFIRMED` is not guaranteed by the existing state machine. A lifecycle state is not a setup-quality classification.

**Correction:** Maintain separate fields:

```python
df['early_entry_state']  # Existing event lifecycle: WATCH/READY/TRIGGERED/CONFIRMED/REJECTED/EXPIRED
df['signal_stage']       # Proposed per-candidate quality: EARLY/CONFIRMED/STRONG/REJECTED/NO_SIGNAL
```

Possible combinations include `TRIGGERED + EARLY` and `CONFIRMED + STRONG`; they are not inherently inconsistent. Do not add `STRONG` to the existing state-machine enum merely to match the classifier.

**Invariants:**
- Forming-bar preview may produce provisional evidence but never a confirmed executable entry.
- The event machine alone controls event transitions and deterministic event IDs.
- The stage classifier evaluates each candidate using only currently available completed-bar data for executable decisions.
- Document/test allowed combinations, invalid transitions, expiration and rejection separately.

**Acceptance:** Existing `tests/unit/test_section18_early_entry.py` and `tests/unit/test_early_entry_mode.py` pass, with new tests for stage/state combinations.

## 3. P0 — Expose raw candidates before EntryAssembler restrictions

**Issue in improvment1.md B.4:** It places the new decision engine after `EntryAssembler`, but the existing assembler reportedly already applies regime routing, chop veto, lunch restrictions and trend-entry restrictions. Suppressed opportunities would disappear before classification.

**Correction:** Split the assembler logically while preserving its legacy `apply()` behavior:

```python
class EntryAssembler:
    def generate_candidates(self, df, config):
        # Raw method-specific candidates; do not apply policy vetoes here.
        ...

    def apply_entry_restrictions(self, df, candidates, config):
        # Existing regime/chop/lunch/trend restrictions; record veto reasons.
        ...

    def apply(self, df, config):
        # Compatibility path: preserve existing ordering and output semantics.
        candidates = self.generate_candidates(df, config)
        return self.apply_entry_restrictions(df, candidates, config)
```

This is an interface sketch, not verified drop-in code. Confirm the real method signatures, masks and side effects before refactoring.

**Target flow:**

```text
Market data / bar-availability validation
  -> IndicatorEngine
  -> PatternDetector (raw evidence + legacy filtered labels)
  -> Raw candidate generation (per entry method)
  -> Context evidence (HTF, regime, ADX/DI, chop, ORB as-of)
  -> PatternEligibilityEvaluator (new, method-specific)
  -> SignalDecisionEngine (new, candidate stage + reasons)
  -> Existing restrictions and EntryGates (hard vetoes)
  -> SignalBuilder (cooldown, blocklist, final fields)
  -> SignalSuppressor (forming/partial bars)
  -> Risk/execution controls
  -> Final executable decision and audit
```

Keep the existing `Funnel`, `SweepContext`, trace diagnostics and `monitoring/shadow.py`. The production legacy path must remain unchanged with feature flags disabled. Never treat risk checks as belonging to `entry_gates.py` if they currently live in `risk/` or execution.

**Acceptance:** Raw candidates can be observed even when legacy restrictions veto them; legacy final signals and order parameters remain identical in compatibility mode.

## 4. P1 — Classify each entry method separately, then arbitrate

**Issue:** One candle may simultaneously trigger a candle pattern, EMA crossover and breakout. A single per-bar `signal_stage` hides which method generated which evidence.

**Correction:** Maintain a bounded per-bar collection of method-specific candidates. Suggested contract:

```python
from dataclasses import dataclass, field

@dataclass
class EntryCandidate:
    candidate_id: str
    direction: int                 # -1 or +1
    method: str                    # CANDLE_PATTERN, EMA_CROSSOVER, PULLBACK, BREAKOUT, STRONG_TREND, ...
    stage: str = 'NO_SIGNAL'
    eligible: bool = False
    rejection_reasons: list[str] = field(default_factory=list)
```

Illustrative arbitration:
1. Generate candidates per instrument/timeframe/completed bar and method.
2. Evaluate pattern/method-specific eligibility and context independently.
3. Apply hard gates to all candidates.
4. Select among eligible candidates using a **documented, deterministic, backtested** method priority. Do not automatically assume STRONG outranks every other method.
5. Preserve nonselected candidates with `NOT_SELECTED` and their evidence.
6. Emit at most one final directional entry per instrument/bar unless the existing execution model explicitly supports multiple entries.

**Acceptance:** Simultaneous triggers have stable candidate IDs, deterministic selection and no duplicate orders; pattern-free methods continue to work.

## 5. P0 — Fix ORB availability using actual candle completion timestamps

**Issue:** According to `improvment1.md`, `src/trading_engine/indicators/regime.py:221-234` broadcasts the completed 09:15–09:30 opening range onto earlier bars. Merely adding `orb_available_at` does not fix it unless timestamps consistently mean bar start or end.

**Correction:** Define `bar_start`, `bar_end`, `decision_timestamp` and `feature_available_at`. The final ORB is available only after all required opening-range data is complete:

```python
orb_is_available = (
    (decision_timestamp >= orb_available_at)
    & orb_window_complete
)
orb_high_visible = orb_high_final.where(orb_is_available)
orb_low_visible = orb_low_final.where(orb_is_available)
```

The example is conceptual; construct timestamp-aware Series indexed identically to the target DataFrame. For right-labelled bars, do not assume the label means the start. Verify time zone, resampling boundary, late/missing feed data and whether the current bar is completed. Do not allow a partial ORB to masquerade as the final ORB.

**Tests:** 09:20 and 09:25 cannot see the completed 09:30 ORB; the first decision after actual ORB completion can; 3-minute/5-minute resampling and missing opening candles are covered. Also lock in the existing HTF/HTF2 lag protections with regression tests instead of rebuilding them.

## 6. P0 — Replace `or default` with type- and field-aware validators

**Issue in improvment1.md B.5:** A single `nonnegative_float` helper cannot correctly validate integer lookbacks, boolean flags or strictly positive values. Zero must mean disabled **only where documented**.

**Correction:** Use typed helpers or schema-backed validation:

```python
def get_nonnegative_float(config, key, default): ...
def get_positive_float(config, key, default): ...
def get_positive_int(config, key, default): ...
def get_nonnegative_int(config, key, default): ...
def get_boolean(config, key, default): ...
```

| Field | Validation intent |
|---|---|
| `pattern_position_atr_mult` | Finite nonnegative float; 0 disables |
| `big_body_multiplier` | Finite positive float; compare >1 for typical Big Body behavior |
| `risk_reward_ratio` | Finite positive float |
| `slope_acceleration_lookback` | Positive integer |
| `cooldown_bars` | Nonnegative integer |
| `chop_veto_enabled` | Boolean |

Audit all identified `or default` usages in `ema.py`, `trend_filters.py`, `entry_assembler.py` and `pattern_detector.py`, but change only after documenting each parameter's intended zero semantics. Update `config/schema.json` fields, bounds, defaults and cross-parameter rules; avoid duplicate keys such as `pin_min_range_atr` versus existing `min_range_atr_mult` and `strict_chop_veto` versus `chop_veto_enabled`.

**Acceptance:** `0`, `None`, negative, NaN, infinity, wrong type and valid boundary cases have explicit tests for every changed field.

## 7. P1 — Reuse shadow infrastructure with candidate-level diagnostics

**Issue:** Comparing only `legacy_signal` and `proposed_signal` identifies disagreements but not their causes.

**Correction:** Extend/reuse `src/trading_engine/monitoring/shadow.py` and existing `Funnel` snapshots to record, per candidate:

```text
candidate_id, instrument, timeframe, bar_end, entry_method,
candidate_direction, raw_pattern, pattern_eligible,
execution_alignment, htf_alignment, regime_alignment,
chop_veto, market_state, early_entry_state, signal_stage,
hard_gate_passed, signal_executable, legacy_signal,
proposed_signal, signal_block_reason, feature_available_at
```

Derive stable IDs from instrument, timeframe, completed-bar timestamp, direction and method (plus a stable disambiguator when needed). Do not regenerate event IDs nondeterministically. Reuse JSONL summaries where supported. Make new `signals_<tf>.csv` columns additive and document/version their meaning for downstream consumers.

**Acceptance:** Every proposed-vs-legacy difference is attributable to a pattern, eligibility, context, veto, stage or arbitration decision.

## 8. PatternDetector backlog: retain all 18, adjust rollout priority

### Correct immediately / instrument safely (P0)
1. Fix zero-swallowing `or default` config reads, with field-aware validation.
2. Preserve `bullish_pattern_raw`/`bearish_pattern_raw` before legacy clearing.
3. Count actual rejected patterns, not all extended/ATR-invalid bars.
4. Reuse/extend existing `data_ohlc_consistency_check`; mark invalid candles.
5. Treat missing/zero ATR as invalid for ATR-dependent eligibility.
6. Fix ORB look-ahead (separate from PatternDetector but required for trustworthy replay).

### Add behind flags, evaluate separately (P1/P2)
7. Big Body historical baseline using `body.shift(1).rolling(10, min_periods=10).mean()`.
8. Big Body close-location and optional ATR-body threshold.
9. Pin Bar minimum range/ATR and rejection-wick quality.
10. Engulfing strength ratio and configurable strict overshoot.
11. Engulfing context without mixing HTF/regime into raw pattern detection.
12. Configurable candle-body position above/below EMA 9 and EMA 15.
13. EMA extension evidence using close/body distances in ATR units.
14. ATR-normalized candle strength and range metrics.
15. Preserve simultaneous pattern matches while retaining legacy priority.
16. Configurable same-session engulfing; legacy behavior unchanged.
17. Per-direction, multi-reason rejection diagnostics.
18. Separate raw detection, method-specific eligibility and final trade decision.

**Special caution:** Do not apply a global 75% body-above-both-EMAs rule to all bullish setups. Pullback/reversal candidates can legitimately start below EMA 9. Body-position requirements belong to entry-method-specific eligibility policies.

## 9. Revised implementation phases

| Phase | Work | Live behavior |
|---|---|---|
| 0 | Snapshot config, code, deterministic NIFTY replay; verify schema, timestamp conventions and existing tests | Unchanged |
| 1 | Fix ORB as-of, config semantics, OHLC/ATR guards; add raw pattern evidence and accurate counts | Changes isolated behind flags where needed |
| 2 | Expose raw per-method candidates before assembler restrictions; retain legacy `apply()` path | Unchanged |
| 3 | Add independent per-candidate stages and retain existing EarlyEntryState lifecycle | Shadow only |
| 4 | Reuse `ShadowModeComparator`/Funnel; add candidate-level audit and deterministic arbitration | Shadow only |
| 5 | Test each Pin/Engulfing/Big Body/EMA-position rule independently | Disabled by default |
| 6 | Compare replay and chronological out-of-sample option-level performance, including spread/slippage/fees/taxes | No activation until validated |
| 7 | Enable confirmed/strong changes gradually; consider EARLY only with separately approved policy | Feature-flagged, rollback ready |

**Default flags:** `pattern_detector_v2_enabled=False`, `signal_decision_engine_enabled=False`, `early_entries_enabled=False` (reconcile with existing Section 18 configuration before adding), `pattern_quality_filters_enabled=False`. New keys must be registered in `config/schema.json`; reuse existing keys where semantics overlap.

## 10. Tests mapped to the existing repository

| Requirement | Test location |
|---|---|
| Legacy signal/stop/target parity with new flags off | `tests/regression/test_live_session_equivalence.py` |
| Existing early-entry lifecycle, forming preview, deterministic IDs | `tests/unit/test_section18_early_entry.py`, `tests/unit/test_early_entry_mode.py` |
| HTF neutral/opposite/missing behavior and lag | `tests/unit/test_htf_confirm.py` |
| Forming-bar suppression and no provisional execution | `tests/unit/test_forming_bars.py` |
| Candle geometry, pin/engulf/big body, invalid OHLC | `tests/unit/test_candles.py`, `tests/unit/test_candle_components.py` |
| Raw/filtered pattern labels, rejection counts, multi-match | `tests/integration/test_pattern_trace.py` |
| ORB as-of and cross-timeframe feature availability | New `tests/unit/test_feature_availability.py` |
| Config zero/None/NaN/type boundaries | New `tests/unit/test_pattern_detector_config.py` and schema tests |
| Stage/state independence, arbitration, hard veto invariants | Extend early-entry tests plus new decision-engine unit tests |
| Replay/live equivalence and signal suppressor | `tests/regression/test_live_session_equivalence.py`, `tests/integration/test_historical_same_flow.py` |
| Candidate-level shadow comparison | Existing monitoring/shadow tests plus new candidate comparison cases |

## 11. Final acceptance criteria

- [ ] All six raw pattern flags/labels survive filtering; legacy filtered labels remain compatible.
- [ ] Invalid OHLC/ATR and incomplete candles cannot create executable entries.
- [ ] ORB/HTF/regime features are available strictly as-of each decision timestamp.
- [ ] EARLY signals never bypass configured hard chop, session, cooldown or risk restrictions.
- [ ] Per-candidate `signal_stage` and event `early_entry_state` remain separate and consistent.
- [ ] Multiple entry methods are evaluated independently and arbitrated deterministically.
- [ ] New config fields are schema-validated; existing config keys are reused where possible.
- [ ] Shadow logs explain every difference from legacy decisions.
- [ ] With new features disabled, legacy signal output and execution parameters are reproducible on valid baseline data, except explicitly approved correctness fixes.
- [ ] Any live-enabled change passes replay, regression and chronological out-of-sample testing with realistic NIFTY options execution costs.

## Final recommendation

**Do not rewrite PatternDetector or the early-entry state machine.** Preserve raw candle evidence, expose candidates before restrictive policy masks, keep lifecycle and signal quality separate, and run the new decision logic in shadow mode using existing infrastructure. Fix ORB timing and configuration correctness before interpreting backtest improvements. Enable trading changes only after proving legacy parity and measurable out-of-sample benefit.
