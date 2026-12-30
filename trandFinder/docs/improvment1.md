# improvment1.md — Validation of improvment.md + Corrected Implementation Plan

> **Implementation status (Phases 0–5):** Implemented behind default-off flags
> / shadow in `trandFinder` per `docs/improvment_implimentation.md`; see
> `indentified_logger.md` for the change log and updated
> `docs/pattern_detector.md`, `docs/SignalController.md`,
> `docs/ARCHITECTURE.md`. Approved P0 fixes landed (typed zero-safe config
> getters, P0-03 sequential rejection counts, P0-04 invalid-OHLC no-pattern,
> P0-15 invalid-ATR no-pattern, ORB as-of, HTF lag regression). Legacy
> behaviour remains the default; rollback = flag off + restore Phase 0
> snapshot + re-run `tests/regression/test_live_session_equivalence.py`.

**Purpose:** This document validates `docs/improvment.md` against the actual repository
(`src/trading_engine/...`) and produces a corrected, code-referenced plan.
Every claim below is annotated with the file/line it was checked against.
Repository state checked: `trandFinder` at the time of writing.

---

## Part A — Validation verdict

### A.1 Claims in improvment.md that are CONFIRMED correct

| improvment.md claim | Verified against | Verdict |
|---|---|---|
| P0-01: `float(getattr(config, 'pattern_position_atr_mult', 2.0) or 2.0)` turns explicit `0` into `2.0`; docs example uses 1.5 while code fallback is 2.0 | `src/trading_engine/strategies/pattern_detector.py:57`; `docs/pattern_detector.md:342` (1.5 example); `config/schema.json:42` (min 0.0) | ✓ Confirmed |
| P0-01 note: `big_body_multiplier` uses the same `or` pattern | `pattern_detector.py:30` | ✓ Confirmed |
| P0-02: extended/ATR-floor bars have their labels destroyed (`= ""`) | `pattern_detector.py:62-64, 70-71` | ✓ Confirmed |
| P0-03: rejection counts count bars, not patterns | `pattern_detector.py:65` (`(_bull_extended | _bear_extended).sum()`), `:72` (`(~_atr_ok).sum()`) | ✓ Confirmed |
| P1-05: Big Body baseline `body.rolling(10, min_periods=1).mean()` includes the current candle | `pattern_detector.py:35` | ✓ Confirmed. Example math verified: 9 previous bodies of 2 + current body 10 → legacy mean 2.8, ratio 3.57; historical mean 2.0, ratio 5.0 |
| P1-09: engulfing uses `<=`/`>=` and accepts ties | `pattern_detector.py:44-45` | ✓ Confirmed |
| P1-16: `pbear = bear.shift(1)` compares across sessions; no session guard exists | `pattern_detector.py:39-40` | ✓ Confirmed |
| P0-15: with the ATR floor disabled, NaN ATR makes extension comparisons false → pattern survives | `pattern_detector.py:24-28, 60-64` | ✓ Confirmed |
| §1: `HIGH_VOLATILITY` overrides directional market-state labels | `src/trading_engine/indicators/regime.py:182-198` (HIGH_VOLATILITY takes precedence in `np.select`) | ✓ Confirmed |
| §1/§3: a blanket `TRANSITION → suppress ALL entries` rule exists | `src/trading_engine/strategies/entry_gates.py:144-156` — BUT it is config-gated behind `market_state_gate.enabled` | ⚠ Partial: exists, but is optional, not unconditional |
| §1: pipeline order `IndicatorEngine → PatternDetector → TrendFilters → EntryAssembler → EntryGates → SignalBuilder` | `src/trading_engine/strategies/ema.py:121, 177, 184-186, 271` | ✓ Confirmed |
| §3/§8: output fields `signal`, `entry_price`, `stop_loss`, `target`, `pattern`, `signal_reason` | `src/trading_engine/strategies/signal_builder.py:34-40` | ✓ Confirmed |
| §4 migration caveat: `TrendFilters` precedes `EntryAssembler` | `ema.py:184-185` | ✓ Confirmed |
| §1: HTF/ORB/merge-timing look-ahead risk | HTF lag exists (`src/trading_engine/execution/optimizer_tf.py:237-258`, `htf_backtest_live_parity`); ORB broadcast leak is REAL (`regime.py:221-234`: full-day ORB range merged onto bars before ORB completion) | ⚠ Partial: HTF already protected; ORB not |

### A.2 Claims in improvment.md that are WRONG or CONTRADICT the code

1. **Status line "Proposed, not implemented" is stale.** The repository already
   contains significant related machinery that improvment.md never mentions:
   - `src/trading_engine/strategies/early_entry.py` — event-driven early-entry
     state machine (`EarlyEntryState`: WATCH / READY / TRIGGERED / CONFIRMED /
     REJECTED / EXPIRED) with deterministic event IDs and provisional-bar preview.
   - `src/trading_engine/monitoring/shadow.py` — `ShadowModeComparator`, the exact
     "shadow decision engine" improvment.md Phase 2 proposes to build.
   - `src/trading_engine/strategies/incremental_indicators.py` — confirmed-state
     indicators updated only from completed candles + `preview()` for forming bars.
   - `src/trading_engine/strategies/funnel.py` — per-stage survivor snapshots and
     trace masks (already does "record transitions between stages").
   - `src/trading_engine/strategies/signal_suppressor.py` — clears signal columns
     for forming bars / partial sessions.
   - Tests: `tests/unit/test_section18_early_entry.py`,
     `tests/unit/test_section18_monitoring.py`,
     `tests/integration/test_pattern_trace.py`.

2. **The motivating NIFTY case misstates the code's actual behavior.** The case says
   "ADX 17 and rising … chop veto false." In the code the chop veto is
   `chop_veto_enabled=True` by default and blocks entries when
   `regime_valid & (adx < max) & (|gap_atr| < max)`
   (`entry_assembler.py:244-268`), with defaults `regime_exec_adx_chop_max = 20.0`
   and `regime_exec_gap_atr_chop = 0.30`. ADX 17 with a small EMA gap **is**
   chop-vetoed by default; the case can only be true with a config override or
   |gap_atr| ≥ 0.30. The example must be rewritten with the real defaults.

3. **"HTF alignment, ADX and regime are sometimes treated as interchangeable
   mandatory gates" is imprecise.** In the code they are distinct mechanisms:
   - HTF alignment: binary masks in `TrendFilters` (`trend_filters.py:112-120`,
     `require_htf_alignment`/`require_htf2_alignment`).
   - ADX: only appears as the **chop veto** inside the regime engine
     (`entry_assembler.py:244-268`); there is no ADX strength gate anywhere.
   - Regime: router (blocks counter-regime only, `entry_assembler.py:234-237`),
     valid-entry gate (`regime_require_valid_entry`), scalp-only-in-range, lunch
     block, and the five-state `market_state_gate` in `EntryGates`.
   The doc should describe these three separately instead of lumping them.

4. **"Missing secondary HTF must be handled explicitly, not silently equated with
   bearish" is wrong about the current behavior.** `optimizer_tf.py:214, 229`
   fills missing HTF with `0`, and the gates test `== 1` / `== -1`
   (`trend_filters.py:114-119`), so a missing/neutral HTF blocks **both**
   directions (conservative), it is not equated with bearish. The improvement is
   still valid (make the block explicit and auditable), but the characterization
   must be corrected.

5. **§4 "File responsibilities" uses truncated paths and misattributes
   responsibilities.** Real paths are under `src/trading_engine/...`.
   Responsibilities that are wrong today:
   - `entry_gates.py` does **not** implement risk/exposure limits. Risk lives in
     the `risk/` module and the backtest execution path; cooldown/blocklist live
     in `signal_builder.py:113-170`; forming/partial-session suppression lives in
     `signal_suppressor.py`.
   - `ema.py` today orchestrates a **single** pipeline; "both branches under
     feature flags" does not exist yet and must be built, not assumed.

6. **§4 architecture omits existing pipeline components.** The real chain is
   `EMAStrategy → IndicatorEngine → PatternDetector → Funnel snapshots →
   TrendFilters → EntryAssembler (incl. regime engine) → EntryGates →
   SignalBuilder → SignalSuppressor`, threaded through `SweepContext`
   (`sweep_context.py`) with `trace_diagnostics.py` in trace mode. A corrected
   architecture must place the new pieces relative to these.

7. **§6 config proposal ignores `config/schema.json`.** Every new key must be
   added to `schema.json` `fields` (+ `cross_parameter_rules` where applicable)
   or config validation will reject/ignore it. Several proposed keys duplicate
   existing ones:
   - `pin_min_range_atr` duplicates existing `min_range_atr_mult` (schema.json).
   - `strict_chop_veto` duplicates existing `chop_veto_enabled`
     (`entry_assembler.py:245`, default True).
   - `early_entries_enabled` must be reconciled with the existing Section 18
     early-entry configuration (`confirmation_entry_mode`, `confirmation_timeout`,
     `live_forming_bar_alert_range_mult` in schema.json).
   - `cooldown` is already configurable (`cooldown_bars`, `cooldown_enabled`,
     `min_bars_between_trades`).

8. **§2 proposed stage name `NONE` is confusing** — Python's `None` is used
   pervasively in this codebase (`EarlyEntryEvent.previous_state: None` in
   `early_entry.py:47`). Use `NO_SIGNAL`.

9. **§2 proposed `CONFIRMED` collides with the existing `EarlyEntryState.CONFIRMED`**
   (`early_entry.py:31-37`). The new per-bar stage model and the existing
   event-driven state machine must be mapped explicitly (see Part B §2) or future
   maintainers will confuse "per-bar stage CONFIRMED" with "state-machine
   CONFIRMED".

10. **§2 illustrative ADX thresholds conflict with the existing chop veto.**
    Proposed EARLY `ADX >= 15` / CONFIRMED `ADX >= 22` / STRONG `ADX >= 25` sit on
    top of a default veto that blocks `ADX < 20` in chop. Either the chop veto must
    become stage-aware (EARLY policy may lift it under independent risk limits) or
    the thresholds must be raised/separated per engine. The doc must state which.

11. **P0-04 ignores the existing OHLC consistency check.**
    `data_ohlc_consistency_check` already exists (`market_data/dhan_rest.py:205`,
    `models/backtest_config.py:1048`). The improvement is to **extend** it into the
    detector path, not to introduce a parallel validation.

12. **P0-01's bug class is wider than stated.** The `or default` idiom that swallows
    `0` appears across the codebase: `ema.py:101` (`nan_guard_min_warmup_mult or 2`),
    `ema.py:110` (`min_slope_degrees or 30`), `ema.py:117` (`risk_reward_ratio or 2`),
    `trend_filters.py` (`min_slope_atr`, `trend_strength_mult`, `absolute_min_slope`,
    `slope_acceleration_lookback`), `entry_assembler.py` (many `or` defaults). Fix
    with one shared helper, not a one-off.

### A.3 What improvment.md is MISSING (must be added)

1. Cross-references to sibling docs that already describe overlapping design:
   - `docs/pattern_detector.md` (documents the same detector incl. the 1.5/2.0
     disagreement; improvment.md duplicates its content instead of extending it).
   - `docs/SignalController.md` (defines the five-state `market_state` that
     `regime.py` implements — the §2 stage model overlaps this design).
   - `docs/ARCHITECTURE.md` (pipeline + live/replay parity) and `docs/AUDIT.md`.
2. Reuse plan for existing infrastructure: `Funnel` (per-stage survivor tracking),
   `monitoring/shadow.py` (shadow comparison + JSONL), `incremental_indicators.py`
   `preview()` (provisional bars), `signal_suppressor.py` (forming/partial clearing).
3. `config/schema.json` update step for every new config key.
4. Mapping of §8 acceptance tests to the existing test files they must extend:
   `tests/unit/test_section18_early_entry.py`, `tests/unit/test_early_entry_mode.py`,
   `tests/unit/test_htf_confirm.py`, `tests/unit/test_forming_bars.py`,
   `tests/unit/test_candles.py` / `test_candle_components.py`,
   `tests/integration/test_pattern_trace.py`,
   `tests/regression/test_live_session_equivalence.py` (the legacy-parity baseline).
5. A concrete as-of fix for the ORB broadcast leak (`regime.py:221-234`): the
   full-day ORB range is merged onto bars that close **before** `orb_end`, so
   `orb_position` at 09:20 already knows the 09:30-completed range. Needs
   `orb_available_at` masking or an as-of ORB computed per bar.
6. CSV-consumer compatibility: new columns (`candidate_direction`, `signal_stage`,
   `signal_executable`, …) are written to `signals_<tf>.csv` which downstream
   analysis reads; additive columns must be documented/versioned.

---

## Part B — Corrected implementation plan

> Scope unchanged: EMA 9/15 execution strategy, candle patterns, HTF/regime
> interaction, live/replay parity. All thresholds below remain experimental and
> must be validated out-of-sample before any live use.

### B.1 What is actually wrong with the current interaction (corrected)

The pipeline is
`EMAStrategy → IndicatorEngine → PatternDetector → Funnel snapshots → TrendFilters →
EntryAssembler (incl. regime engine: router, chop veto, lunch block, trend-engine
entries) → EntryGates (direction, NaN-ATR, daily bias, market-state, session, chop) →
SignalBuilder → SignalSuppressor (forming/partial clearing)`.

Verified defects:

1. **Evidence destruction.** `PatternDetector` overwrites pattern labels on EMA
   extension or ATR floor (`pattern_detector.py:62-64, 70-71`) before any later
   stage can use them; a candidate removed here cannot be recovered downstream.
2. **Blanket optional vetoes can kill early candidates.** With
   `market_state_gate.enabled`, `TRANSITION` suppresses all entries
   (`entry_gates.py:152-156`); the default chop veto blocks `ADX < 20 & |gap| < 0.30`
   (`entry_assembler.py:244-268`); `require_htf_alignment` treats neutral/missing
   HTF (0) as a block for both directions (`trend_filters.py:114-119`). These are
   valid hard vetoes for CONFIRMED trading, but today there is no EARLY stage where
   they can be recorded instead of silently destroying the candidate.
3. **HTF/ADX/regime evidence is conflated in prose but in code they are separate**
   (see A.2.3). Keep them separate in the new design.
4. **`HIGH_VOLATILITY` masks direction** (`regime.py:182-198`) — the state must be
   recorded with the underlying direction, not instead of it.
5. **ORB broadcast look-ahead is real** (`regime.py:221-234`); HTF lag is already
   guarded (`optimizer_tf.py:237-258`). The plan must fix ORB as-of and verify HTF
   lag coverage, not re-invent HTF lag.
6. **Pattern-free methods already have their own evidence** (crossover slope,
   pullback distance, breakout levels, pattern-free strength/extension/momentum in
   `entry_assembler.py:55-200`) — the improvement is to formalize that evidence as
   method-specific eligibility, not to invent it from scratch.

### B.2 Signal stages — corrected and reconciled with Section 18

Per-bar classification (new, `SignalDecisionEngine`):

| Stage | Definition | Execution policy |
|---|---|---|
| `EARLY` | Execution momentum/pattern valid; HTF/regime/chop not yet confirming; no hard conflict | Candidate only; executable only under a separate validated early-entry policy with independent risk limits |
| `CONFIRMED` | Execution valid, primary HTF and regime aligned, momentum confirmed, chop veto satisfied | Standard entry if all hard gates pass |
| `STRONG` | Execution valid, primary+secondary HTF aligned, regime aligned, stronger momentum | Continuation/strong-trend entry if all hard gates pass |
| `REJECTED` | Hard veto, contradictory context under configured policy, or insufficient evidence | No executable signal; direction + evidence + reason retained |
| `NO_SIGNAL` | No candidate | No signal |

**Mapping to the existing event-driven machine** (`early_entry.py`) — required so the
two do not collide:

| New per-bar stage | EarlyEntryState counterpart |
|---|---|
| `EARLY` (provisional, forming bar) | `TRIGGERED` (never `CONFIRMED` until a completed candle confirms) |
| `EARLY` (completed bar, not yet confirmed) | `READY` |
| `CONFIRMED` | `CONFIRMED` |
| `STRONG` | no counterpart today — either extend the state machine with `STRONG` or keep STRONG as a per-bar property only |
| `REJECTED` | `REJECTED` |
| (timeout) | `EXPIRED` |

Decision examples (corrected against real defaults — `chop_veto_enabled=True`,
`regime_exec_adx_chop_max=20`, `regime_exec_gap_atr_chop=0.30`,
`market_state_gate` disabled in legacy mode):

| Execution | HTF1 | market_state | Chop veto (ADX/gap) | Proposed stage |
|---|---|---|---|---|
| Bullish | Bullish | STRONG_UPTREND | False (ADX ≥ 20 or gap ≥ 0.30) | CONFIRMED, or STRONG with HTF2/strength |
| Bullish | Neutral | TRANSITION | False | EARLY candidate (blocked by market_state gate in legacy mode; executable only via early policy) |
| Bullish | Neutral | TRANSITION | True (ADX 17, gap 0.20) | EARLY candidate with `chop_veto` recorded as its soft-evidence reason |
| Bullish | Bearish | STRONG_DOWNTREND | False | REJECTED under strict conflict policy |
| Bullish | Bullish | SIDEWAYS | False | Range-scalp candidate only if a dedicated policy exists |
| Bullish | Bullish | STRONG_UPTREND | True | REJECTED if chop veto configured hard (current default) |
| Bearish | Bearish | STRONG_DOWNTREND | False | CONFIRMED/STRONG |

Thresholds (experimental, must reconcile with chop veto — see A.2.10): either make
the chop veto stage-aware (EARLY policy may lift it under its own risk limits) or
raise stage thresholds above the veto (`CONFIRMED: ADX >= 22`, `STRONG: ADX >= 25`,
EARLY kept below 20 but **never** executable while the veto is active).

### B.3 Hard gates vs soft confirmations (unchanged, with corrections)

- **Hard gates (must block execution):** forming/incomplete candle
  (`utils/guards.py:241 identify_forming_bars`, `signal_suppressor.py`), invalid
  OHLC (extend `data_ohlc_consistency_check`), insufficient warmup
  (`ema.py:123-149`), missing/invalid ATR (`entry_gates.py:104-108`), session
  window (`entry_gates.py:181-197`), hard chop veto (config-gated, current
  default on), risk/exposure limits (`risk/` module), cooldown
  (`signal_builder.py:142-170`). Never bypassed for EARLY.
- **Soft evidence:** HTF trend/strength, regime direction, ADX level/change, DI
  spread, EMA slope/acceleration, candle strength, body position, EMA extension,
  ORB position (as-of-corrected). Neutral/missing context ≠ opposite direction.
- Keep `candidate_direction`, `signal_stage`, `signal_executable`,
  `signal_block_reason`, `entry_method` and final `signal` separate. `REJECTED`
  retains direction and evidence with final `signal=0`. New CSV columns must be
  additive and versioned for downstream consumers.

### B.4 Corrected architecture (real paths, existing components kept)

```text
Market data / completed-bar timestamps
  → Data quality + availability validation (extend data_ohlc_consistency_check)
  → IndicatorEngine (EMA, ATR, slopes, ADX, geometry)
  → PatternDetector (raw labels, all matching flags)          [src/trading_engine/strategies/pattern_detector.py]
  → EntryAssembler (raw candidates by entry method)           [src/trading_engine/strategies/entry_assembler.py]
  → ContextEvidence (HTF, regime, market_state, chop, ORB-as-of)
  → PatternEligibilityEvaluator (NEW)  [src/trading_engine/strategies/pattern_eligibility.py]
  → SignalDecisionEngine (NEW)         [src/trading_engine/strategies/signal_decision_engine.py]
  → EntryGates (hard session/chop/state gates)                [src/trading_engine/strategies/entry_gates.py]
  → SignalBuilder (final signal, price plan, reasons, cooldown) [src/trading_engine/strategies/signal_builder.py]
  → SignalSuppressor (forming/partial clearing)               [src/trading_engine/strategies/signal_suppressor.py]
  → Audit / CSV / replay (reuse Funnel + monitoring/shadow.py)
```

File responsibilities (corrected):

- `src/trading_engine/strategies/pattern_detector.py`: raw six pattern flags and
  labels; legacy filtered columns during migration; fixed counts; OHLC guard.
- `src/trading_engine/strategies/pattern_eligibility.py` (new): ATR/extension and
  method-specific eligibility (reuses the method checks already in
  `entry_assembler.py`).
- `src/trading_engine/strategies/trend_filters.py`: expose alignment evidence
  separately from strict legacy masks; keep `up/down` masks unchanged in legacy mode.
- `src/trading_engine/strategies/entry_assembler.py`: raw candidates with method and
  direction; keep the existing regime engine (router/chop/lunch/trend-engine) — it
  must be able to report its vetoes as reasons instead of only deleting masks.
- `src/trading_engine/strategies/signal_decision_engine.py` (new): classify
  EARLY/CONFIRMED/STRONG/REJECTED/NO_SIGNAL; record conflicts; map to
  `EarlyEntryState` (B.2 table).
- `src/trading_engine/strategies/entry_gates.py`: hard vetoes and session policy
  only (no risk — risk stays in `risk/`).
- `src/trading_engine/strategies/signal_builder.py`: final signal and complete
  reason fields; cooldown/blocklist stay here.
- `src/trading_engine/strategies/early_entry.py`: extend, do not replace — add
  `STRONG` only if needed; keep event IDs deterministic.
- `src/trading_engine/monitoring/shadow.py`: reuse `ShadowModeComparator` for the
  Phase-2 shadow run.
- `src/trading_engine/execution/optimizer_tf.py`: keep `htf_backtest_live_parity`
  lag; add a test proving htf/htf2 columns are shifted before any gate reads them.
- `src/trading_engine/indicators/regime.py`: fix the ORB broadcast (B.3/A.3.5);
  record underlying direction alongside `HIGH_VOLATILITY`.

### B.5 PatternDetector — the 18 items, re-validated (keep all, with these fixes)

Keep P0-01 … P0-18 essentially as written (all verified against code — see A.1),
with these corrections:

- **P0-01 (widened):** apply a shared `utils/guards.nonnegative_float(config, key,
  default)` (or equivalent) to **all** `or default` config reads, at minimum:
  `pattern_position_atr_mult`, `big_body_multiplier`, `min_slope_degrees`,
  `risk_reward_ratio`, `nan_guard_min_warmup_mult`, `min_slope_atr`,
  `trend_strength_mult`, `absolute_min_slope`, `slope_acceleration_lookback`.
  Acceptance: explicit `0` means disabled exactly where docs say so; negative/NaN
  fail fast; schema min/max updated to match.
- **P0-04 (extended):** reuse `data_ohlc_consistency_check` rather than adding a
  second validator; add `INVALID_OHLC` as a rejection reason in the detector path.
- **P1-05:** keep the historical baseline fix; state clearly that legacy behavior
  stays behind a flag so `test_live_session_equivalence.py` keeps passing.
- **P1-16:** default `engulfing_same_session_only=True` for the new mode; legacy
  mode unchanged.
- **P0-18:** the sentence "avoid allowing a pattern-free method to bypass mandatory
  safety gates" is already the current behavior (gates run for all methods) — the
  plan item is to preserve it while adding per-method eligibility evidence.

### B.6 Configuration proposal — reconciled with schema.json

New keys (each must be added to `config/schema.json` `fields`, and any
cross-parameter rule to `cross_parameter_rules`):

```python
pattern_detector_v2_enabled   = False
signal_decision_engine_enabled = False
early_entries_enabled         = False   # must be reconciled with Section 18 early-entry config
pattern_quality_filters_enabled = False
pattern_diagnostics_enabled   = True
preserve_raw_patterns         = True
strict_htf_conflict_veto      = True
big_body_lookback             = 10
big_body_min_history          = 10
pin_min_range_atr             = 0.25   # OR reuse existing min_range_atr_mult — pick one, remove the duplicate
engulf_min_body_ratio         = 1.2
engulf_strict                 = False
engulfing_same_session_only   = True
bull_close_location_min       = 0.75
bear_close_location_max       = 0.25
body_position_enabled         = False
buy_body_above_ema_pct        = 75
sell_body_below_ema_pct       = 75
body_position_ema_mode        = 'BOTH_EMAS'
```

Reused existing keys (do not re-add): `pattern_position_atr_mult` (choose the
canonical default; code fallback is 2.0, docs example 1.5 — pick one and update
both `pattern_detector.md` and the code), `big_body_multiplier`, `min_atr_filter`,
`chop_veto_enabled`, `regime_exec_adx_chop_max` / `regime_adx_chop_max`,
`cooldown_bars`, `min_bars_between_trades`, `min_range_atr_mult`.

### B.7 Implementation phases — corrected to reuse existing machinery

**Phase 0 — Baseline and contracts**
1. Snapshot config + code; export deterministic `signals_<tf>.csv` for
   representative NIFTY sessions and timeframes (existing harness:
   `exports/live_feed_<date>/run_*_all_presets`).
2. Record per-bar raw/filtered patterns, entry masks, signal, stops, targets,
   reasons; assert against `tests/regression/test_live_session_equivalence.py`.
3. Define the canonical bar timestamp convention; fix the ORB broadcast as-of
   (`regime.py:221-234`); verify `htf_lag_bars` covers every `htf*/htf2*` column
   read by any gate (it does today — add a regression test to lock it).

**Phase 1 — Additive instrumentation (no live decision changes)**
1. Add raw labels, all six flags, geometry, rejection-reason columns; keep legacy
   filtered `bullish_pattern`/`bearish_pattern` bit-identical for the legacy path.
2. Fix diagnostic counts (P0-03); flag invalid OHLC/ATR; isolate behavior-changing
   fixes behind flags.
3. Add `config/schema.json` entries for every new key.
4. Extend `tests/integration/test_pattern_trace.py` to assert the new columns.

**Phase 2 — Shadow decision engine (REUSE `monitoring/shadow.py`)**
1. Add raw candidates + method labels without bypassing legacy `TrendFilters`.
2. Evaluate EARLY/CONFIRMED/STRONG/REJECTED/NO_SIGNAL in parallel; map each to
   `EarlyEntryState` (B.2) so the state machine and the per-bar classifier agree.
3. Write `legacy_signal`, `candidate_direction`, `signal_stage`, `proposed_signal`,
   `signal_executable`, `signal_block_reason`, `entry_method`, `feature_available_at`
   through `ShadowModeComparator` (JSONL + summary already implemented).
4. Keep `signal_decision_engine_enabled=False`, `early_entries_enabled=False`.

**Phase 3 — Controlled eligibility improvements**
1. Test the historical Big Body baseline, Pin Bar range/close quality, engulfing
   strength, session-aware engulfing, and body-position rules **individually**.
2. Measure pattern frequency, candidate→signal conversion, false signals, delay,
   per-regime performance; choose thresholds on training data, validate
   chronologically out-of-sample with realistic option bid-ask/slippage/fees/taxes.
3. Re-run `test_live_session_equivalence.py` after every flag flip.

**Phase 4 — Activation and rollback**
1. Enable the decision engine only after shadow parity + risk checks; early entries
   off initially; keep `early_entry.py`'s rule that a provisional trigger is never
   `CONFIRMED` until a completed candle confirms.
2. Enable CONFIRMED/STRONG logic by timeframe and entry method with a rollback flag.
3. Consider EARLY execution only if its separate out-of-sample expectancy and
   drawdown justify it.
4. Monitor live-vs-replay differences, feature staleness, rejection distributions,
   risk-limit violations; roll back on any parity failure.

### B.8 Acceptance tests — mapped to existing test files

| Requirement | Extend existing file |
|---|---|
| `pattern_position_atr_mult=0` disables; invalid config raises | new `tests/unit/test_pattern_detector_config.py` (schema: `config/schema.json`) |
| No pattern from invalid OHLC; no ATR-dependent decision with NaN/zero ATR | `tests/unit/test_candles.py`, `tests/unit/test_candle_components.py` |
| Doji, zero range, first bar, insufficient history, duplicated timestamps | `tests/unit/test_pattern_detector_config.py` (new) |
| Engulfing ties, strict overshoot, cross-session policy | `tests/unit/test_candles.py` (new cases) |
| Simultaneous flags retained; legacy label priority unchanged | `tests/integration/test_pattern_trace.py`, `tests/regression/test_live_session_equivalence.py` |
| Position threshold boundary 74.99/75/100%; both EMA modes | new unit tests |
| Rejection counts = removed labels; multi-reason flags | `tests/integration/test_pattern_trace.py` (new cases) |
| Pattern-free crossover/pullback/breakout/trend methods under legacy mode | `tests/regression/test_live_session_equivalence.py` |
| Every executable signal passes closed-bar/warmup/session/chop/risk checks | `tests/unit/test_forming_bars.py`, `tests/unit/test_early_entry_mode.py` |
| Neutral vs opposing HTF; missing HTF explicit | `tests/unit/test_htf_confirm.py` |
| No HTF/ORB/regime future data before completion timestamp | new `tests/unit/test_feature_availability.py` |
| Output fields unchanged when features disabled | `tests/regression/test_live_session_equivalence.py` |
| Replay/live agreement on identical completed bars | `tests/regression/test_live_session_equivalence.py`, `tests/integration/test_historical_same_flow.py` |
| Stage ↔ EarlyEntryState mapping | `tests/unit/test_section18_early_entry.py` |

### B.9 Priority checklist (updated)

- [ ] **P0** Shared `nonnegative_float` for all `or default` config reads; fix zero/NaN handling; update schema.json.
- [ ] **P0** Validate OHLC (extend existing check) and preserve raw patterns.
- [ ] **P0** Correct rejection accounting; fix the ORB broadcast look-ahead; lock HTF lag with a test.
- [ ] **P0** Add shadow-mode candidate/final-signal separation reusing `monitoring/shadow.py`.
- [ ] **P0** Map new stages to `EarlyEntryState`; reconcile stage thresholds with the chop veto defaults.
- [ ] **P1** Historical Big Body baseline + candle quality metrics.
- [ ] **P1** Pin Bar and Engulfing optional quality/context checks.
- [ ] **P1** Configurable EMA 9/15 body positioning and extension evidence.
- [ ] **P1** EARLY/CONFIRMED/STRONG classification with hard gates.
- [ ] **P1** Update sibling docs (`pattern_detector.md`, `SignalController.md`, `ARCHITECTURE.md`) to reference this plan.
- [ ] **P2** Chronological out-of-sample evaluation of each change.
- [ ] **P2** Enable only validated policies with feature flags and rollback.

### B.10 Definition of done

The refactor is complete when: raw pattern evidence is never lost; every rejection
reason is auditable; hard gates cannot be bypassed by any entry method (including
EARLY); legacy behavior is bit-reproducible with new features disabled (proven by
`test_live_session_equivalence.py`); HTF/regime/**ORB** data is strictly
available-as-of each bar; the new per-bar stages and the existing
`EarlyEntryState` machine agree on every transition; and any enabled new entry
policy has passed realistic replay and out-of-sample testing with option-level
economics.
