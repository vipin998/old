# trandFinder Error Log: Root-Cause Analysis and Implementation Fixes

**Source:** `errors.log` (events dated 2026-12-24 through 2026-12-28).  
**Scope:** Error remediation and verification, not proof that these errors remain in the latest build.  
**Priority:** Fix correctness failures before changing trading thresholds or running live orders.

## 1. Findings and priority

| Priority | Error family | Occurrences in supplied log | Direct evidence |
|---|---|---:|---|
| P0 | `ValueError: [NAN-GUARD] Insufficient data` | 2,719 | 2,048 at 17 bars and 671 at 18 bars; 30 bars required |
| P0 | `TypeError: '>=' not supported between float and str` | 22 | `exit_trailing.py` comparing `profit_pct >= trail_after` |
| P1 | Logging queue overflow | 1,795 warnings | `drop_newest`, queue capacity 10,000; diagnostic records dropped |
| P1 | `FileNotFoundError` | 1 | `signals_15min.csv` missing during replay export |
| P1 | `PermissionError` | 1 | `signals_1h.csv` access denied |

Counts refer to exception messages or warnings, not independent failures or unique scans. The error log is historical; confirm whether fixes are already deployed.

## 2. P0: Indicator warmup failure

### Symptom

```text
ValueError: [NAN-GUARD] Insufficient data: 17 bars < 30 required
(max indicator period 15 x 2 warmup multiplier).
```

### Likely cause
The optimizer runs a timeframe before it has enough *valid, completed* candles for its configured indicator periods. A replay session may have plenty of 1-minute bars but too few 15-minute or hourly bars. Missing/NaN candles can reduce usable history further.

### Implement

1. Centralize warmup requirements in the indicator configuration, not duplicated constants.
2. Before scheduling each `(symbol, timeframe, preset)`, count valid completed bars available **as of the replay cursor**.
3. Compute `required_bars = max_indicator_period * warmup_multiplier` (currently logged as `15 * 2 = 30`), then include any extra lookback required by crossover, slope, ADX smoothing, HTF context and pattern windows.
4. If short, load earlier history without reading future candles. If unavailable, return `INSUFFICIENT_DATA`, not a traceback.
5. Do not mark the timeframe as zero-profit or rankable merely because it failed. If all fail, return `NO_VALID_TIMEFRAME` and block new entries while continuing existing-position management.
6. Emit one aggregated warning per scan/timeframe and counters for skipped tasks.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class WarmupResult:
    ok: bool
    available: int
    required: int
    reason: str | None = None

def check_warmup(bars, required: int) -> WarmupResult:
    if required <= 0:
        raise ValueError('required must be positive')
    valid = [b for b in bars if b.is_closed and b.is_valid]
    count = len(valid)
    return WarmupResult(count >= required, count, required,
                        None if count >= required else 'INSUFFICIENT_DATA')
```

The example assumes candle objects expose `is_closed` and `is_valid`; adapt to the actual data model.

**Acceptance tests:** 17/18/29 bars skip cleanly; 30 valid bars proceed if all indicators are finite; NaN/gapped bars are excluded; HTF warmup is independent; no future leakage; all-invalid scan blocks entry without crashing.

## 3. P0: Trailing-stop type mismatch

### Symptom and source

```text
File: trading_engine/execution/exit_trailing.py
if profit_pct >= trail_after:
TypeError: '>=' not supported between instances of 'float' and 'str'
```

The error propagates through `backtest_exits.py`, `backtester.py` and `optimizer_tf.py` and causes timeframe optimization failures.

### Implement

- Locate every source of `trail_after` (default config, preset overrides, CLI/environment, JSON/YAML and UI inputs).
- Convert to one numeric type at the **configuration boundary**, then validate finite values and the documented units.
- Decide whether `profit_pct=2.0` means 2% or whether `0.02` means 2%; do not silently mix conventions.
- Validate `trail_after`, trailing distance, trigger and stop relationship for every preset before worker submission.
- On invalid config, mark that preset `CONFIG_INVALID` and prevent new entries. Existing positions must still have a safe exit path.

```python
import math

def parse_trail_after(raw) -> float:
    if isinstance(raw, bool):
        raise ValueError('trail_after must be numeric')
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid trail_after: {raw!r}') from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError('trail_after must be finite and nonnegative')
    return value
```

**Do not** impose an arbitrary upper bound until the configuration's percentage convention is verified. Prefer a typed configuration model and reject malformed values at startup.

**Acceptance tests:** `"2.0"`, `2.0`, `0`, `None`, `"bad"`, `NaN`, infinity and boolean; verify both buy/sell trailing-stop triggers, intrabar ordering and actual exit P&L.

## 4. P1: Logging queue overflow

### Symptom

```text
log queue overflow: 2275 record(s) dropped
critical_dropped=0, policy=drop_newest, queue_size=10000
```

The application is producing records faster than the queue listener can consume them. Dropped DEBUG records can hide the chain of events behind a missing trade or a state mismatch. `critical_dropped=0` in the cited warnings does not establish that every critical event is durably persisted.

### Implement

1. Replace per-candle/per-preset DEBUG spam with aggregated counters (e.g. `warmup_skips`, `signals_rejected`, `csv_rows_written`).
2. Add rate limiting or deduplication for repeated identical warnings; log first, periodic summary and final count.
3. Keep a **separate reliable sink** for execution/audit events, ERROR and CRITICAL. Never depend solely on a best-effort queue for trade lifecycle history.
4. Instrument queue depth, enqueue wait, listener throughput, dropped-by-level, file write latency and rotation.
5. Verify listener shutdown drains the queue; flush audit events before confirming an execution-state commit.
6. Consider bounded blocking for critical records with a fail-safe alert; do not indefinitely block the trading loop.
7. Increase queue capacity only after reducing log volume and measuring throughput.

**Acceptance tests:** Stress 27-preset full sweeps and 12-worker execution; assert zero lost audit events, bounded memory, visible drop counters, successful shutdown flush and acceptable scan latency.

## 5. P1: Missing CSV export

**Observed:** `FileNotFoundError` for `signals_15min.csv` in a replay output directory.

### Implement

- Create run/preset directories before parallel work begins.
- Use a unique, immutable run directory or per-task temporary filename to prevent workers from overwriting one another.
- Write temp CSV in the destination directory, flush/close, then `os.replace` atomically.
- Publish an export manifest only after all required files exist; include expected and actual row counts, hashes, preset, timeframe and scan ID.
- When a file is optional, record `NOT_GENERATED` explicitly; do not read a nonexistent path as though it were an empty valid result.
- If a required export fails, mark the scan `PARTIAL/FAILED` and do not promote a winner based on incomplete data.

**Tests:** Missing directory, parallel writers, interrupted write, optional empty CSV, manifest mismatch and replay restart.

## 6. P1: Permission denied writing/reading CSV

**Observed:** `PermissionError` involving `signals_1h.csv`.

### Implement

- Check whether Excel, antivirus, a reader or another worker holds the file open on Windows.
- Use per-run immutable output directories and atomic replace instead of modifying a file being read.
- Apply bounded retry with jitter to transient sharing violations (example: 3 attempts at 100, 300 and 900 ms); do not retry permanent access-control failures indefinitely.
- Log the exact path, operation, Windows error code, attempt number and owning task; check directory permissions and path length.
- On final failure, preserve the previous good file, mark the export failed and block dependent publication.

**Tests:** Simulated sharing violation, permanent ACL denial, simultaneous readers/writers, retry exhaustion and no partial CSV exposure.

## 7. Error handling contract

Use typed outcomes instead of converting exceptions into zero-trade optimizer results:

```python
from enum import Enum

class TaskStatus(str, Enum):
    OK = 'OK'
    INSUFFICIENT_DATA = 'INSUFFICIENT_DATA'
    CONFIG_INVALID = 'CONFIG_INVALID'
    EXPORT_FAILED = 'EXPORT_FAILED'
    COMPUTE_FAILED = 'COMPUTE_FAILED'

# Each timeframe result should include:
# status, preset_id, timeframe, valid_bar_count, required_bar_count,
# closed_trade_count (nullable on failure), error_code, traceback_id.
```

Rules:
- Failed/insufficient timeframes are **not** eligible for optimizer ranking or execution.
- A partial sweep must explicitly identify missing presets/timeframes.
- Do not silently substitute `pnl=0`, `wr=0%`, or an arbitrary `best_tf` for a failed task.
- Never suppress stop/exit management because entry optimization fails.

## 8. Suggested code change locations

| Module | Work |
|---|---|
| `trading_engine/execution/optimizer_tf.py` | Warmup preflight, typed task failure, failure propagation |
| `trading_engine/execution/exit_trailing.py` | Numeric trailing threshold and unit validation |
| `trading_engine/execution/backtest_exits.py` | Safe exit exception handling, no silent continuation |
| `trading_engine/execution/backtester.py` | Validate config before simulation and preserve failure status |
| `trading_engine/risk/presets.py` | Normalize preset overrides to typed values |
| `trading_engine/monitoring/logging_config.py` | Queue backpressure, aggregation, audit sink, drop metrics |
| `trading_engine/storage/session.py` | Atomic CSV exports, manifest and retry policy |
| `trading_engine/engine/preset_sweep.py` | Skip invalid tasks, no promotion on incomplete sweep |
| `trading_engine/execution/optimizer.py` | Exclude failed/insufficient TFs from executable ranking |

Module names are based on log traces and prior excerpts; confirm actual file signatures in the repository.

## 9. Deployment sequence

| Phase | Change | Exit criteria |
|---|---|---|
| 0 | Baseline and version pin | Capture current config, code revision, error totals and replay inputs |
| 1 | Trailing-stop typing | No float/string comparison errors across all presets |
| 2 | Warmup preflight | No repeated insufficient-data tracebacks; valid skip outcomes |
| 3 | Optimizer failure handling | No failed TF selected or promoted; exits continue |
| 4 | CSV atomicity | No missing/partial required exports under concurrency |
| 5 | Logging reliability | Zero lost audit events under stress; queue metrics visible |
| 6 | Replay regression | Deterministic signals, trades, P&L and state at identical cursor/config |
| 7 | Shadow/paper rollout | No unexplained state mismatch, phantom close or unauthorized entry |

## 10. Developer checklist

- [ ] Reproduce each error on the historical code revision.
- [ ] Add configuration type/unit validation for every preset.
- [ ] Validate timeframe warmup before submitting work to worker pool.
- [ ] Preserve `INSUFFICIENT_DATA` rather than treating it as zero performance.
- [ ] Verify optimizer and stability engine ignore failed task results.
- [ ] Ensure exits and reconciliation continue after entry-side failures.
- [ ] Introduce atomic CSV export and run-scoped paths.
- [ ] Add bounded retry for transient Windows file sharing.
- [ ] Add reliable audit sink and log-drop counters.
- [ ] Run regression tests with 1/3/27 presets and 1/4/8/12 workers.
- [ ] Verify fixes on a fresh replay using identical historical inputs.
- [ ] Confirm zero critical errors and no unexplained trade-state differences before live rollout.

## 11. Definition of done

1. All config values are typed, finite and unit-consistent before strategy execution.
2. No optimizer task starts without required completed historical candles.
3. Failed timeframes never masquerade as valid zero-trade results.
4. Audit events survive logging backpressure.
5. Required exports are complete, atomic and validated.
6. Existing positions remain protected if optimization, export or logging fails.
7. A fresh replay confirms error resolution without future-data leakage or changes to trade attribution.

**Caution:** The supplied `errors.log` ends with older errors and does not establish that they still occur in the newest replay. Verify fixes against current code and fresh logs before removing safety gates.
