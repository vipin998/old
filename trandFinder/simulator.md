# Simulator — Synthetic Candle/Scenario Test Harness

> **Implementation status:** Implemented in
> `src/trading_engine/simulator/` (`spec.py`, `calendar.py`,
> `sources.py`, `generator.py`, `features.py`, `oracles.py`, `anchors.py`,
> `runner.py`, `catalog.py`, `report.py`, built-in YAML scenarios under
> `scenarios/`), with tests in `tests/simulator/` and CLI in
> `scripts/run_simulator.py`.
>
> ```powershell
> .venv\Scripts\python.exe scripts\run_simulator.py --list
> .venv\Scripts\python.exe scripts\run_simulator.py --scenario all
> .venv\Scripts\python.exe scripts\run_simulator.py --scenario orb_1m_blind_then_visible --out exports\simulator\orb
> .venv\Scripts\python.exe -m pytest tests/simulator -q
> ```
>
> The sections below remain the design reference; implemented behavior follows
> this specification (with the programmatic grid scenarios in `catalog.py`).

**Purpose:** Replay data is real but sparse: it cannot reliably contain every
pattern rejection reason, every hard-veto combination, an ORB feed gap, a
forming-bar preview, or every arbitration/cooldown case. Replay proves
*realism*; a deterministic **scenario simulator** proves *coverage and
contracts*.

This document defines a simulator that generates synthetic OHLCV candles,
injects exact edge cases, runs the real `trading_engine` code on them, and
asserts known oracles. It complements (does not replace) replay/regression
tests.

---

## 1. What the simulator must prove

1. **Legacy parity:** with new flags off, generated sessions still produce
   the legacy signal path (only approved additive columns differ).
2. **Branch coverage:** every pattern filter reason, ORB as-of state, stage,
   hard veto, arbitration outcome, eligibility filter and audit lifecycle has
   at least one deterministic scenario.
3. **No look-ahead:** bar `t` decisions are identical whether the future data
   exists, is removed, or is replaced with garbage (prefix invariance).
4. **Determinism:** same scenario + seed + config => byte-identical CSV/JSONL
   outputs and audit IDs.
5. **Replay/live consistency:** feeding bars incrementally in a live-style
   loop gives the same per-bar decisions as running the whole frame at once.
6. **Flag isolation:** toggling a flag only changes the columns/behaviour it
   owns; rollback flags restore the legacy snapshot.

---

## 2. Design principles

- **Generate raw OHLCV, let production code compute indicators** whenever
  testing the real pipeline (`IndicatorEngine`, `PatternDetector`,
  `compute_regime_features`, `EntryAssembler`, `SignalDecisionEngine`).
- **Also support a "feature table" mode** where scenario rows specify exact
  `ema_fast`, `ema_slow`, `atr`, `exec_adx`, `htf_trend`, `htf2_trend`,
  `regime_*`, `market_state`, `chop_veto`, raw labels, etc. This makes
  DecisionEngine/eligibility scenarios exact instead of trying to reverse-
  engineer an ADX of 23 from a price walk.
- **Every expected value has an independent oracle** (a small reference
  formula in the simulator, not a call back into the same production branch
  being tested).
- **Pluggable data sources:** pure synthetic candles, real historical candles
  (CSV/DataFrame/warm-up fixtures/recorded exports), or hybrid real history
  with synthetic overlays and injected faults.
- **Scenario = data + config + execution point + assertions + coverage tags.**
- **Pure deterministic data generation:** fixed seed, IST timezone, no wall
  clock, right-labelled bar timestamps, stable column order.
- **Scenarios are first-class files** (`YAML`/`JSON` or Python builders) so
  adding a new edge case is a data change plus an assertion, not a new
  framework.

---

## 3. Proposed layout (inside `trandFinder`)

**Decision:** keep the simulator inside `trandFinder`, not as a separate
top-level project like `optionChain`. It needs the engine package, the same
`.venv`, config/schema, fixtures and pytest setup. `optionChain` is a separate
product/app with its own bridge/API; the simulator is a development/test tool
for `trandFinder`.

```text
src/trading_engine/simulator/       # reusable generator/runner package
  __init__.py
  spec.py          # ScenarioSpec, SegmentSpec, InjectionSpec, Expectation
  calendar.py      # IST sessions, right-labelled timestamps, gaps/holidays
  sources.py       # HistoricalSource / HybridSource / source normalization
  generator.py     # CandleGenerator: path models + pattern snippets + bars
  features.py      # FeaturePack: attach exact indicator/gate columns
  anchors.py       # synthetic HTF (5m/15m/1d) anchors + merge/lag harness
  oracles.py       # independent pattern/ORB/stage/decision reference helpers
  runner.py        # ScenarioRunner: build -> run -> collect -> assert
  catalog.py       # named scenarios/grids/fuzzers with coverage tags
  report.py        # JSON + Markdown + JUnit summaries, artifact writer
  scenarios/       # YAML scenario definitions (or tests/simulator/scenarios/)
    pattern_guards.yaml
    orb_asof.yaml
    decision_hard_vetoes.yaml
    eligibility.yaml
    full_session.yaml
    audit_runtime.yaml
    historical_hybrid.yaml

tests/simulator/                    # pytest entry points
  test_simulator_core.py
  test_simulator_patterns.py
  test_simulator_features.py
  test_simulator_decision.py
  test_simulator_sessions.py
  test_simulator_historical.py

scripts/run_simulator.py            # thin CLI wrapper around the package
```

CLI entry: `scripts/run_simulator.py --scenario <id-or-file> --seed <n>
--out exports/simulator/<run-id>`.

Only extract a top-level `simulator/` project later if the tool must serve
multiple repositories/products independently; that would require its own
packaging/venv and would add import coupling for no benefit today.

---

## 4. Scenario model

```python
@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    description: str
    seed: int = 7
    timeframe: str = "1min"          # 1min / 3min / 5min / 15min
    mode: str = "raw"                # raw | feature | pipeline | runtime
    sessions: list[SessionSpec]      # date range / open-close / gaps
    source: DataSourceSpec           # synthetic | historical | hybrid
    segments: list[SegmentSpec]      # trend / range / shock / explicit bars
    injections: list[InjectionSpec]  # bad OHLC, NaN ATR, missing bar, veto flags
    config: dict                     # BacktestConfig overrides only
    execution: dict                  # EMAStrategy / PatternDetector / ORB / runtime call
    expect: list[Expectation]        # predicate + params + message
    covers: list[str]                # requirement tags, e.g. "pattern.ATR_ZERO"
    artifacts: list[str]             # signals.csv, candidate_audit.jsonl, ...
```

Example YAML (`tests/simulator/scenarios/orb_asof.yaml`):

```yaml
- id: orb_1m_blind_then_visible
  description: "09:20/09:25 must be blind; first 09:30 label sees final ORB"
  timeframe: "1min"
  mode: "pipeline"
  sessions:
    - date: "2026-01-05"
      open_label: "09:15"
      bars: 26
  segments:
    - type: linear
      start_price: 100.0
      slope: 0.2
      volatility: 0.1
  config:
    orb_asof_enabled: true
    orb_start_time: "09:15"
    orb_end_time: "09:30"
  expect:
    - {predicate: orb_available, at: "09:20", equals: false}
    - {predicate: orb_available, at: "09:25", equals: false}
    - {predicate: orb_available, at: "09:30", equals: true}
    - {predicate: orb_high_equals_oracle_window_max, at: "09:30", equals: true}
    - {predicate: orb_high_non_nan, at: "09:20", equals: false}
  covers: ["orb.asof.blind", "orb.asof.first_visible"]

- id: orb_3m_missing_opening_bucket
  description: "Missing 09:18 bucket makes the whole day ORB incomplete"
  timeframe: "3min"
  mode: "pipeline"
  sessions:
    - date: "2026-01-05"
      labels: ["09:21", "09:24", "09:27", "09:30", "09:33"]
  expect:
    - {predicate: orb_window_complete_all, equals: false}
    - {predicate: orb_available_all, equals: false}
    - {predicate: orb_high_all_nan, equals: true}
  covers: ["orb.gap.incomplete"]
```

---

## 5. Candle generator

### 5.1 Timestamps and sessions

- All timestamps are **IST-aware, right-labelled** (the label is the bar
  completion time), matching `candles/multi_timeframe.py::bucket_label` and
  `resample(closed="right", label="right")`.
- `SessionSpec` defines trading dates, session open/close labels, optional
  gaps (missing labels), half-days and holidays. The generator never silently
  fills a missing bucket.
- A timeframe is expressed in minutes (`1`, `3`, `5`, `15`, ...). For ORB
  oracles, compute bucket membership exactly as the independent oracle:
  `orb_bucket_mask = (label_time > orb_start) & (label_time <= orb_end)` and
  `expected_buckets = ceil((orb_end - orb_start) / tf_minutes)`.
- For live-style prefix tests, emit bars one at a time through the same
  incremental state path rather than only as a batch DataFrame.

### 5.2 Path segments

Each segment produces a deterministic price path over `n` bars:

| Segment | Use / shape |
|---|---|
| `linear(drift, volatility)` | steady trend / strong ADX for `STRONG_UPTREND`/`DOWNTREND` |
| `mean_revert(center, band)` | range/chop/low ADX and high chop ratio |
| `pullback(depth, recovery)` | pullback entry scenarios, trend resumption |
| `vol_spike(atr_mult)` | `HIGH_VOLATILITY`/ATR-percentile scenarios |
| `gap(percent)` | session-open gaps and cross-session engulfing |
| `flat(n)` | ATR squeeze / zero-range / no-signal scenarios |
| `explicit_bars([...])` | exact OHLC bars for pattern geometry |
| `pattern_snippet(kind, size)` | inject Pin/Engulfing/Big Body (bull/bear) at a chosen index |

Each bar is built from `(open, high, low, close, volume)` with OHLC geometry
enforced by construction:
`high >= max(open, close) >= min(open, close) >= low` and `high >= low`.
Rounding/tick size is configurable (e.g. NIFTY 0.05) so comparisons are
realistic.

### 5.3 Pattern snippets

Snippets construct exact, readable candles:

```python
# Bullish pin: body=1, lower wick=5, upper wick=0.2, volume optional
(open=100.0, high=101.2, low=95.0, close=101.0)

# Bullish engulfing: previous bearish (101→100), current (99.5→103)
prev = (open=101.0, high=102.0, low=99.0, close=100.0)
curr = (open=99.5, high=103.5, low=98.5, close=103.0)

# Big body: body >= 1.5 * rolling(10) mean body
```

The snippet builder can place a motif into a path with either continuous
open (`prev.close`) or a gap (`session_open_gap`), enabling both in-session
and cross-session engulfing scenarios.

### 5.4 Injections (deliberate faults)

`InjectionSpec` operates after normal bar construction and records what was
intentionally corrupted:

```yaml
injections:
  - {type: invalid_ohlc, at: 27, kind: high_below_close}
  - {type: invalid_ohlc, at: 28, kind: low_above_min}
  - {type: nonfinite, column: atr, at: 29, value: nan}
  - {type: zero_atr, at: 30}
  - {type: negative_atr, at: 31}
  - {type: nan_ema_fast, at: 32}
  - {type: drop_bar, label: "09:20"}
  - {type: column_flag, column: chop_veto, at: 33, value: true}
  - {type: feature_column, values: {is_forming: true, ...}}
```

Supported fault classes:

- **OHLC:** NaN/inf close/open/high/low; `high < max(open, close)`;
  `low > min(open, close)`; `high < low`.
- **ATR/EMA:** NaN / inf / negative / zero ATR; NaN EMA fast/slow.
- **Sentiment/context columns:** `is_forming`, `is_partial_session`,
  `is_warmup`, `chop_veto`, `risk_blocked`/`risk_veto`/`risk_ok`,
  `market_state`, `regime_valid`, `exec_adx`, `htf_trend`, `htf2_trend`,
  `ema_fast`, `ema_slow`, `close`, etc.
- **Structure:** missing ORB bucket, missing session day, timestamps that
  cross a session boundary, duplicate timestamps (for ID disambiguation).
- Every injection must be declared in the scenario `expect` block so a test
  can never silently pass because an injection wasn't applied.

### 5.5 Feature table mode

For `mode: "feature"` (unit-level DecisionEngine/eligibility tests), the
generator emits a DataFrame with explicit feature values instead of relying
on indicator computation:

```yaml
rows:
  - datetime: "2026-01-05 10:00:00+05:30"
    open: 100.0, high: 101.0, low: 99.0, close: 100.5, atr: 1.0
    ema_fast: 105.0, ema_slow: 100.0
    exec_adx: 23.0, htf_trend: 1, htf2_trend: 1
    regime_dir: 1, regime_valid: true, market_state: "STRONG_UPTREND"
    bullish_pattern_raw: "Bullish Pin Bar"
```

This is the preferred way to test the exact decision matrix (`ADX` 17/23/26 x
HTF/regime alignment x hard veto) without fighting a price generator. Raw
mode still runs the real `PatternDetector` on the same OHLC rows where
needed.

### 5.6 HTF anchors and ORB helpers

- `anchors.build()` creates synthetic 5m/15m/1d anchor frames with changing
  values per timestamp; a `run_optimizer_merge()` helper runs the real
  `OptimizerTfMixin._run_optimizer_tfs` with a recording strategy to verify
  every `htf*` / `htf2*` column is shifted before gates read it.
- `orbs.py` independent oracle computes expected ORB high/low, completeness,
  and availability from declared sessions; compare to `_add_session_features`
  output.

### 5.7 Historical and hybrid data sources (real candles + synthetic overlays)

The simulator must support real historical data as a first-class source, not
only generated candles.

```python
@dataclass(frozen=True)
class DataSourceSpec:
    mode: str = "synthetic"          # synthetic | historical | hybrid
    path: str | None = None          # CSV/JSON/Parquet path or fixture name
    fixture: str | None = None       # e.g. "warmup_1m.csv"
    columns: dict | None = None      # source column -> canonical column map
    start: str | None = None
    end: str | None = None
    sessions: list[str] | None = None
    label_mode: str = "as_is"        # as_is | right_relabel (explicit only)
    validate_ohlc: bool = True       # validate, never rewrite prices
    resample: str | None = None      # optional resample (right/right)
    max_rows: int | None = None
```

Three source modes in `sources.py`:

1. **`HistoricalSource`**
   - Loads a real `pandas.DataFrame` directly, or a CSV/Parquet from:
     `tests/fixtures/warmup_1m.csv`, session export directories
     (`bars_1m.csv`, warm-up CSVs, `signals_<tf>.csv` base columns), or any
     user-provided historical file.
   - Normalizes to canonical columns (`datetime, open, high, low, close,
     volume`) and IST tz-aware datetimes; sorts and removes duplicate
     timestamps only when explicitly requested (`dedupe=True`).
   - Keeps the historical data immutable; all filtering/injections operate on
     a copy.
   - Records its timestamp convention. Canonical engine convention is
     right-labelled IST; if a source is suspected to be left-labelled, require
     an explicit `label_mode`/relabel option rather than silently guessing.
   - Validates OHLC and reports/retains invalid bars (so historical data can
     itself exercise `INVALID_OHLC` handling without modifying the source).

2. **`HybridSource`**
   - Starts from real historical bars, then overlays:
     - **fault injections** (invalid OHLC/ATR, forming/chop/risk flags, drop
       an ORB bucket, force a cross-session engulfing at a date boundary),
     - **pattern snippets** at chosen timestamps/dates,
     - **feature column overrides** for decision/eligibility scenarios,
     - optional **synthetic tail** (e.g. real 10-day warm-up history followed
       by a generated live session).
   - Real history gives realistic indicator warm-up, volatility, session gaps
     and surrounding context; the overlay forces a specific branch to be
     tested.

3. **`ReplayHistoricalSource`** (optional)
   - Feeds recorded historical tick CSVs through the existing
     `HistoricalTickSource` / `Daily` replay path when testing the
     tick-to-bar-to-runtime flow, as a companion to bar-level simulation.

Historical scenario examples:

```yaml
- id: historical_warmup_plus_synthetic_live
  source:
    mode: hybrid
    fixture: "warmup_1m.csv"
    start: "2026-12-14"
    end: "2026-12-18"
    synthetic_tail:
      sessions: 1
      bars: 375
      segments: [{type: linear, start_price: 25500.0, slope: 0.4, volatility: 0.2}]
  config:
    signal_decision_engine_enabled: true
    shadow_output_dir: "exports/simulator/hybrid_live"
  expect:
    - {predicate: prefix_invariance, equals: true}
    - {predicate: no_future_leak, equals: true}
    - {predicate: audit_one_line_per_candidate, equals: true}
  covers: ["sim.hybrid.warmup", "sim.prefix.lookahead"]

- id: historical_pattern_guard_injection
  source:
    mode: historical
    fixture: "warmup_1m.csv"
    start: "2026-12-15"
    end: "2026-12-15"
  config:
    pattern_position_atr_mult: 0
  injections:
    - {type: invalid_ohlc, at_label: "2026-12-15 10:00:00+05:30", kind: high_below_close}
    - {type: nonfinite, column: atr, at_label: "2026-12-15 10:05:00+05:30", value: nan}
  expect:
    - {predicate: ohlc_valid, at_label: "2026-12-15 10:00:00+05:30", equals: false}
    - {predicate: reason_contains, at_label: "2026-12-15 10:05:00+05:30",
       side: bull, value: "ATR_NOT_READY"}
  covers: ["pattern.ohlc.invalid", "pattern.atr.invalid", "pattern.zero.disable"]
```

Notes:

- Historical files are **never modified**; the runner writes copies/reports
  under `exports/simulator/...`.
- For historical sources, scenarios should assert **properties/oracles**
  (e.g. ORB as-of invariants, no look-ahead, legacy parity with known
  snapshots, expected stage rules on inspected rows) rather than a fixed
  synthetic expected array, unless the row values are pinned.
- If real historical data lacks columns needed by a mode, use
  `IndicatorEngine`/`compute_regime_features` to derive them in pipeline mode,
  or explicitly provide them in feature-table mode; missing required columns
  should fail fast with a clear diagnostic, not silently fill zeros.
- Large historical files can be sliced by date/session; only the selected
  slice and hashes are recorded in the report for reproducibility.

### 5.8 Historical scenario families

| Scenario | Source / overlay | Expected |
|---|---|---|
| `historical.legacy_parity` | real session(s) from fixtures/exports, new flags off | legacy columns/signals match recorded/snapshot (approved additive columns excluded), same failure attribution as regression suite |
| `historical.shadow_audit` | same session with `signal_decision_engine_enabled=True` + output dir | legacy `signal` unchanged; diagnostics 8 columns; candidate audit rows valid; shadow summary produced |
| `historical.hybrid_edge_injection` | real day + injected invalid OHLC/ATR/pattern on chosen labels | exact reasons/flags on injected rows; all other rows unchanged vs source baseline |
| `historical.orb_real_day` | real 1m session bars, plus variant dropping one opening bucket | as-of oracle agrees; missing bucket disables day; no future leak |
| `historical.htf_lag` | real 1m bars + real/resampled 5m/15m anchors through optimizer merge | all `htf*`/`htf2*` shifted by lag; gates see no same-bar HTF value |
| `historical.warmup_then_synthetic` | real warm-up history + generated live session | indicator warm-up valid; incremental vs batch decisions equal; no cold-start artifact |
| `historical.tick_replay` (optional) | recorded tick CSV through `HistoricalTickSource` | bars match existing replay contract; runtime processes bars/ticks cleanly |
| `historical.cross_session_v2` | real two-day boundary + injected day-2 engulfing | v2 rejects `CROSS_SESSION`; raw evidence retained; legacy mode unaffected |

---

## 6. Scenario catalog (mapped to implemented changes)

Each row is a family of scenarios; the simulator should generate both a
passing (`eligible`) and failing (`rejected`) variant where applicable.

### 6.1 `PatternDetector` (Phase 1 / 4.2)

| Scenario | Setup | Expected |
|---|---|---|
| `pattern.valid.six` | valid pin/engulfing/big-body bull & bear rows | legacy labels match oracle priority Pin > Engulf > Big Body |
| `pattern.extension.threshold` | close-ema distance at 1.49/1.50/1.51 ATR, `pattern_position_atr_mult=1.5` | near kept, far cleared; `EMA_EXTENSION`; raw survives; 2.0 and 0 variants |
| `pattern.atr.invalid` | NaN / inf / zero / negative ATR with raw pattern | legacy cleared; raw survives; reasons `ATR_NOT_READY` / `ATR_ZERO`; `*_atr_cleared` |
| `pattern.atr.floor` | `min_atr_filter` above/below/equal ATR | below floor cleared + `ATR_BELOW_FLOOR`; zero disables floor but not invalid-ATR guard |
| `pattern.ohlc.invalid` | each OHLC violation on a geometric pattern bar | no raw/legacy label, `*_detected=False`, `INVALID_OHLC` reason where geometry matched, prices unchanged |
| `pattern.multi_reason` | extended + ATR below floor | reason `EMA_EXTENSION|ATR_BELOW_FLOOR`; position-cleared only (sequential counts) |
| `pattern.insufficient_history` | NaN `ema_fast`, valid ATR | `INSUFFICIENT_HISTORY` diagnostic only; legacy label kept |
| `pattern.v2.cross_session` | day1 bearish + day2 bullish engulf; v2 on/off x same-session flag | v2 rejects with `CROSS_SESSION` while raw/flag remain; legacy modes keep label |
| `pattern.v2.same_session` | same-day engulf | accepted under v2 |
| `pattern.flag_matrix` | run same frame with raw/diagnostics flags on/off | both off = exact legacy columns; labels identical across all toggles |
| `pattern.priority` | bar matching Pin+Engulf+Big Body | one label per direction with correct priority |

### 6.2 ORB / HTF availability (Phase 1.6)

| Scenario | Setup | Expected |
|---|---|---|
| `orb.1m` | 1m labels 09:15..09:40 | 09:15/09:20/09:25 blind (`orb_available=False`, NaN features); 09:30 first visible; raw broadcast present |
| `orb.3m` | 3m labels 09:18..09:33 | expected 5 buckets; blind before 09:30; visible at 09:30 |
| `orb.5m` | 5m labels 09:20..09:35 | expected 3 buckets; blind at 09:20/09:25; visible at 09:30 |
| `orb.gap.missing_bucket` | omit opening/middle ORB bucket per TF | `orb_window_complete=False` all day, `orb_available=False`, masked features NaN |
| `orb.asof.no_later_leak` | spike high/low after 09:30 | `orb_high`/`orb_low` at/after 09:30 unchanged by post-ORB bars |
| `orb.replay_vs_live` | full frame vs incremental prefixes | decision-relevant columns agree at every prefix; after 09:30 raw agrees too |
| `orb.legacy_off` | `orb_asof_enabled=False` | old immediate broadcast preserved; new columns absent |
| `htf.lag_columns` | changing 5m/15m anchors merged via optimizer | first bar neutral defaults; bar i+1 equals anchor row i for all six `htf*`/`htf2*` columns |

### 6.3 Raw candidates / assembler / gates (Phase 2)

| Scenario | Setup | Expected |
|---|---|---|
| `raw.prefilter_visible` | price path where TrendFilters/HTF/slope would block but raw EMA+pattern exist | with `raw_candidates_enabled`/shadow: `ctx.raw_long/raw_short/raw_methods` populated; legacy `ctx.up/down/long_entry/short_entry` unchanged |
| `raw.methods` | injected crossover, pullback, breakout, pattern-free patterns | each `raw_methods` key maps to correct bars; `TREND_ENGINE=NOT_EVALUATED` phase 2 status |
| `raw.flag_off` | all flags off | raw masks all false, no effect on legacy signal columns |
| `assembler.split_parity` | compare split `EntryAssembler.apply` result to direct expected masks/signals | legacy masks identical; `veto_reasons`/`veto_conditions` populated for chop/router/lunch/scalp/require-valid |
| `gates.counts` | session + chop + market-state gate configurations | funnel counts and suppression identical with expected blocked bars |

### 6.4 `SignalDecisionEngine` (Phase 3)

| Scenario | Setup | Expected |
|---|---|---|
| `decision.stage.matrix` | grid ADX 14/15/22/25/26 x HTF {-1,0,1} x HTF2 {-1,0,1} x regime valid/dir x 5 market states | expected stage from independent oracle; chop caps CONFIRMED/STRONG to EARLY; boundaries exact |
| `decision.early.policy` | ADX 15–21 candidates, `early_entries_enabled` off/on | stage EARLY; executable only with both early flags; block `EARLY_ENTRY_DISABLED` otherwise |
| `decision.hard_veto.*` | one scenario per veto class (forming, partial, warmup, risk columns, session window, opening bell, chop column/ctx, regime router long/short, require valid, scalp-only, lunch, invalid OHLC/ATR, market transition, sideways for pattern-free/trend, blocked pattern, direction disabled) x stage EARLY/CONFIRMED/STRONG | every candidate `signal_executable=False`, `proposed_signal=0`, block reason contains code, rejection_reasons contains code; non-chop hard-only vetoes keep evidence stage; chop caps stage |
| `decision.arbitration` | 2–3 candidates same bar: methods with different priority, executable vs non-executable, shuffled order, rejected/ineligible candidate | one winner per bar; deterministic `(priority, candidate_id)`; executable preferred; eligible losers become NOT_SELECTED with `evaluated_stage` preserved; ineligible stay rejected |
| `decision.cooldown` | candidates at positions 1,2,4, long+short, cooldown bars 2/3 | per-direction spacing; rejected candidate clears selected/executable; next beyond spacing accepted |
| `decision.diagnostics.off/on` | same candidate with flag off/on | off: no 8 diagnostic columns and `signal` untouched; on: columns correct, `legacy_signal` updated only at finalize, proposed doesn't overwrite `signal` |
| `decision.finalize.shadow` | flag on + `shadow_output_dir` | `candidate_audit.jsonl` field set/order 21, `shadow_comparison.jsonl`/`shadow_summary.json` written, final signal unchanged |
| `decision.stage_state.join` | strong candidate + early lifecycle events | TRIGGERED+EARLY and CONFIRMED+STRONG joins preserve both; `EarlyEntryState` has no STRONG; provisional preview never executable |
| `decision.funnel.snaps` | one bar per stage | `stage_early/confirmed/strong/rejected` snap masks reflect selected representative rows |

### 6.5 Pattern eligibility filters (Phase 4)

| Scenario | Setup | Expected |
|---|---|---|
| `eligibility.master_off` | filters configured failing but master off | candidate eligible, no evidence columns, no rejection reasons added |
| `eligibility.big_body.history` | previous 5 bodies 1.0, current body 1.2 / 2.0 | ratio 1.2 rejected `BIG_BODY_HISTORICAL_BASELINE`, 2.0 accepted |
| `eligibility.big_body.location` | bull/bear close at boundary ±0.01, body ATR below/at min | exact threshold pass/fail reasons; bear mirror |
| `eligibility.pin` | valid vs bad wick pin; ATR large; `min_range_atr_mult` 0 vs >0 | `PIN_BAR_WICK_QUALITY`, `PIN_BAR_RANGE_ATR`, zero disables range |
| `eligibility.engulf` | ratio 1.19/1.20, strict overshoot pass/fail, cross-session | exact reason codes; flag off variants |
| `eligibility.body_position` | bull/bear body vs EMA fast/slow; 4 modes; method PULLBACK/TREND_ENGINE/PATTERN_FREE | mode pass/fail; exemptions apply only to named methods |
| `eligibility.ema_extension` | bull/bear body-low/high distance ±1.5 ATR; method exemptions; ext mult 0 | reason only when evidence enabled and over threshold |
| `eligibility.random.properties` | seeded random OHLC/filter configs | independent oracle agrees on eligible/reasons; no NaN crashes; master off invariant |

### 6.6 Candidate audit / Section 18 (Phase 2/3)

| Scenario | Setup | Expected |
|---|---|---|
| `audit.fields` | one candidate through `SignalDecisionEngine.write_candidate_audit` | exactly 21 fields in §7 order; JSON-serializable; feature_available_at default |
| `audit.ids` | same candidate twice + direction aliases (`1`,`LONG`,`+1`) + collision | deterministic `CAND-` sha256 prefix; aliases same id; disambiguator changes id; never `EE-` |
| `audit.runtime.lifecycle` | synthetic WATCH->READY->TRIGGERED->CONFIRMED events | one line per candidate; stable first-event `bar_end` and `CAND-` id; non-terminal pending; terminal selective flush; in-flight candidates not duplicated |
| `audit.runtime.rejected` | REJECTED/EXPIRED terminal | stage REJECTED, executable false, proposed 0, block reason event reason, pattern_eligible/hard_gate false |
| `audit.runtime.provisional` | TRIGGERED with `completed_candle=False` | pending until flush; audit record executable false, stage EARLY, proposed 0, block `EARLY_NOT_CONFIRMED` |
| `audit.join` | events before/after bar_end, naive/aware timestamps, wrong direction/TF, explicit state | latest event <= bar_end matching direction/TF; explicit state preserved; timezone normalized |

### 6.7 Export contract (Phase 3.7)

| Scenario | Setup | Expected |
|---|---|---|
| `export.additive` | run pipeline with all new flags on to produce signals CSV | all additive columns present; legacy core columns intact; `strip_component_prefixes` leaves names unchanged; known prefixed columns still strip |
| `export.consumers` | run snapshot through `output_reporting`, `today_filter`, `state_population`, `live_feed_helpers`, `sweep_finalize` | values identical to expected; no errors; additive columns preserved/filtered correctly |

### 6.8 Full pipeline / session scenarios

Generate complete normal trading sessions (1m bars, 09:16–15:30 labels; plus
multi-day 5m/15m sessions for HTF tests) with phase segments:

1. **Opening bell** (09:16–09:29): patterns exist but blocked by opening bell
   (unless env override tested).
2. **Trend open** (09:30–11:00): strong up/down trend, valid HTF alignment,
   ADX > 22 → expect `CONFIRMED`/`STRONG`.
3. **Lunch chop** (11:30–13:15): low ADX/range → chop veto + `SIDEWAYS` /
   `TRANSITION`; no executable candidates.
4. **Afternoon pullback** (13:15–14:30): raw pullback candidate blocked by
   trend filters but visible in `ctx.raw_methods`; eligibility filters
   exercised.
5. **Close trend** (14:30–15:30): another confirmed candidate with cooldown.
6. **Partial day / gap day** variants; one day with a missing ORB bucket.

Run each full-session scenario in three modes:

- **Batch replay** (`EMAStrategy.generate_signals(df, config)` once).
- **Incremental live-style** (feed prefixes/bar-by-bar loop, matching live
  path semantics; compare decision columns per bar).
- **Flag matrix**: legacy flags off vs `signal_decision_engine_enabled` vs
  all quality flags on; compare only the columns each mode owns.

Assertions:
- deterministic golden output hash for fixed seed/config;
- all new flags off reproduces legacy snapshot (approved additive columns
  excluded);
- every candidate in audit has acceptable 21 fields and one row per
  candidate;
- funnel stage counts are non-increasing across stages and match candidate
  states;
- no future leak (corrupt future bars/HTF values and verify rows before the
  corruption are unchanged).

---

## 7. Oracles and invariants

Implement reference helpers in `oracles.py` independent of production code:

```python
def expected_pattern_label(prev, curr) -> dict: ...   # Pin/Engulf/Big Body + priority
def expected_pattern_reasons(bar, config) -> set[str]: ...
def expected_orb(session_bars, cfg) -> DataFrame: ...  # independent bucket oracle
def expected_stage(row, cfg) -> tuple[str, bool, list[str]]: ...
```

Cross-cutting invariants checked on every generated batch:

- **OHLC valid** unless an `invalid_ohlc` injection was declared.
- **Timestamp monotonicity/unique**; timestamps are IST-aware and right-labelled.
- **No look-ahead:** for each cut `k`, running on `df.iloc[:k]` must produce
  identical decisions for rows `< k` as running on the full frame (for
  causal components; ORB/HTF prefix checks as specified).
- **Legacy/additive separation:** legacy labels/signals computed with flags
  off equal those computed with additive-only flags `preserve_raw_patterns`/
  `pattern_diagnostics_enabled` on (only extra columns differ).
- **JSON/CSV serialization:** all outputs are finite or explicit null,
  field order is stable, no NaN serialized as invalid JSON.
- **Determinism:** run twice with the same seed/config, compare bytes of
  artifacts.

---

## 8. Runner, CLI, and pytest integration

### Programmatic API

```python
from trading_engine.simulator.spec import ScenarioSpec
from trading_engine.simulator.runner import ScenarioRunner

runner = ScenarioRunner(artifacts_dir=tmp_path)
result = runner.run(ScenarioSpec.from_yaml("tests/simulator/scenarios/orb_asof.yaml")[0])
assert result.passed, result.explain_failure()
assert result.observations["orb_available"]["09:30"] is True
```

### Pytest integration

```python
import pytest
from trading_engine.simulator.catalog import iter_scenarios

@pytest.mark.parametrize(
    "scenario",
    list(iter_scenarios()),
    ids=lambda s: s.id,
)
def test_simulator_scenarios(scenario, tmp_path):
    result = run_and_assert(scenario, artifacts_dir=tmp_path)
    assert result.passed, result.explain_failure()
```

For randomized/property tests, parametrize over seeds (e.g. 200 seeds in
fast CI, 2,000 in nightly) and assert invariants + oracle agreement rather
than fixed expected arrays.

### CLI

```powershell
.venv\Scripts\python.exe scripts\run_simulator.py `
  --scenario orb_asof `
  --seed 7 `
  --config-config path\to\overrides.json `
  --out exports\simulator\run_20260105_orb
```

Exit non-zero on any failed expectation; write:

```text
<out>/
  report.md
  report.json
  scenario.yaml
  config.json
  signals_1min.csv
  candidate_audit.jsonl
  shadow_summary.json
  failure.diff.txt
```

CI gates:

- `pytest tests/simulator -q` must pass deterministically.
- Coverage catalog: every `covers` tag in the required list (one per changed
  branch/invariant in §6) must be claimed by at least one passing scenario;
  fail if a requirement has zero scenarios.
- Full run keeps existing `pytest` baseline unchanged (no new failures).

---

## 9. Suggested build order (small, incremental)

1. **Core + Pattern/ORB scenarios (fastest value):**
   - `spec.py`, `calendar.py`, `generator.py` (explicit bars + linear/range +
     pattern snippets + fault injections), `oracles.py` for patterns/ORB.
   - Encode §6.1 and §6.2 as YAML; run through `PatternDetector` and
     `_add_session_features`.
2. **Feature-table + DecisionEngine/Eligibility:**
   - Add `features.py` and `runner.py` modes; encode §6.4 stage grid, hard
     veto matrix, arbitration/cooldown, §6.5 filters; run
     `SignalDecisionEngine.evaluate/finalize` and
     `PatternEligibilityEvaluator.evaluate` directly with `SweepContext`.
3. **Full pipeline sessions + audit/runtime/export:**
   - Add session builder (multi-day, gaps, phases), HTF anchor merge harness,
     synthetic runtime events; encode §6.3, §6.6–6.8.
   - Add `sources.py` with `HistoricalSource` (fixtures/exports CSV/DataFrame)
     and `HybridSource` overlays; encode §5.8 historical scenarios (legacy
     parity, hybrid edge injection, real ORB day/gap, warm-up + synthetic tail).
   - Wire `EMAStrategy.generate_signals`, `OptimizerTfMixin` with a recording
     strategy, `Section18Runtime` audit flow, export consumers.
4. **Fuzz/metamorphic + reports:** random property scenarios for
   pattern/filter/decision invariants, prefix/look-ahead checks, coverage
   tag gate, CLI and nightly mode.

---

## 10. How to use scenarios when a change is made

- Any code change to a pipeline component adds/updates scenario(s) under the
  matching §6 family and tags `covers`.
- Run the focused simulator family first, then full `pytest` + replay
  regression (`tests/regression/test_live_session_equivalence.py`).
- If a change introduces a new config key or veto code, add:
  1. a feature-table scenario proving the branch,
  2. a legacy-off parity scenario,
  3. a property/invariant test if thresholds can vary.
- If a scenario fails, inspect the generated `failure.diff.txt` and
  `signals_1min.csv`; the seed + config snapshot reproduces the failure
  exactly.

---

## 11. Limitations / relationship to replay

- Synthetic candles do **not** reproduce real market microstructure, order
  book, option pricing, bid-ask spread, or exact indicator float behavior.
  Use replay/recorded fixtures for realistic distribution checks and
  `test_live_session_equivalence.py` for parity; use the simulator for
  exhaustive branch coverage, adversarial inputs, regression locks, and
  deterministic debugging.
- For realism-sensitive metrics (win rate/PF/expectancy/MAE/MFE with option
  costs), run the simulator's full-session scenarios through the existing
  backtester/analyzer with realistic cost config, then validate on replayed
  and out-of-sample market sessions before enabling any flag.
- Do not enable live behaviour flags based on simulator passing alone; the
  Phase 5 activation matrix (shadow parity, zero regression diffs,
  out-of-sample validation, rollback flag test) remains the gate.
