# Centralized Logging

Everything about logging is controlled from **one file**:
`config/logging.yaml`. No Python code changes are needed to enable/disable
or raise/lower logging for any module or individual file, to redirect
destinations, or to change levels — at startup **and while the application
is running** (the file is watched; changes apply within seconds).

Implementation: `src/trading_engine/monitoring/logging_config.py`
(the project's `core/` module — this package uses `monitoring/`).

## Using loggers in code

Every Python file uses the standard pattern — no per-file configuration:

```python
import logging

logger = logging.getLogger(__name__)
```

The centralized system is initialized **once** at application startup
(`trading_engine.main` calls `configure_logging_from_file()`); never call
`logging.basicConfig` or attach handlers in application code.

## Configuration reference

```yaml
logging:
  enabled: true            # global master switch (false = no app logging)
  default_level: INFO      # global default level

  modules:                 # package-level control
    trading_engine.market_data:
      enabled: true
      level: INFO

  files:                   # individual Python file control
    trading_engine.market_data.feed_client:
      enabled: true
      level: DEBUG

  outputs:                 # destinations, independently controlled
    console:  { enabled: true,  level: WARNING }
    file:     { enabled: true,  level: DEBUG,  path: logs/application.log,
                max_bytes: 10MB, backups: 5 }
    error_file: { enabled: true, level: ERROR, path: logs/errors.log,
                  max_bytes: 5MB, backups: 3 }
```

### File rotation

`max_bytes` (integer bytes or shorthand `512KB` / `10MB` / `1GB`) makes the
destination a **rotating** file: when it reaches the limit it rolls to
`<file>.1`, then `.2`, … keeping `backups` rotated files (the oldest is
overwritten). Omit `max_bytes` to let the file grow forever.

With the shipped defaults, `logs/application.log` rolls over at **10 MB**
and keeps 5 rotated files; `logs/errors.log` rolls at 5 MB keeping 3.

  queue:
    max_size: 10000
    overflow: drop_newest  # or drop_oldest

  redaction:
    enabled: true
    patterns: []           # optional extra regex patterns

  reload:
    interval_sec: 2        # 0 disables the file watcher
```

### Levels

`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, `OFF`.
> In YAML, quote `"OFF"` — YAML 1.1 parses a bare `OFF` as boolean `false`.

### Shorthand forms

```yaml
modules:
  market_data: DEBUG      # level shorthand
  database: false         # disabled shorthand
  risk_management:
    enabled: true
    level: INFO
```

### Name matching

Keys match loggers by **longest prefix**:

* exact — `trading_engine.market_data` matches itself,
* prefix — `trading_engine.market_data` matches
  `trading_engine.market_data.websocket`,
* package-relative suffix — `market_data.websocket` matches
  `trading_engine.market_data.websocket`.

Only loggers inside the `trading_engine` namespace are governed;
third-party libraries keep their own logging (global `enabled: false`
never disables them, and their records never enter the engine's queue).

### Priority / override rules

```
file entry  >  module entry  >  global default
```

1. An **exact file configuration always overrides its parent package
   configuration — including when the parent package is disabled**.
   Example: `trading_engine.market_data` is disabled but
   `trading_engine.market_data.feed_client` is enabled → only that file logs.
2. A file entry that specifies only a level (`level: DEBUG`) implicitly
   enables the file.
3. A module entry overrides the global default level.
4. `OFF` (or `enabled: false`) at any layer wins over all broader layers
   except a more specific file entry.
5. Each destination (`console`, `file`, `error_file`) has its own level:
   a record is written to a destination only when its severity is at or
   above that destination's level, independently of the other destinations.

## Dynamic reload

* The configuration file is polled every `reload.interval_sec` seconds.
* Reload is **atomic**: the new configuration is fully parsed and validated
  first; on any error the previous working configuration stays active and
  the failure is logged.
* Existing logger references remain valid — logger objects are never
  replaced, their levels/enabled flags are updated in place under a lock.
* Handler sets are rebuilt from the configuration on every apply, so
  reloading can never create duplicate handlers.
* Programmatic reload: `trading_engine.monitoring.logging_config.reload_logging()`.

## Step-by-step flow tracing

Every log record carries a **trace ID** in brackets that correlates the
whole execution unit across classes:

```
2026-12-21 20:24:55 DEBUG [live_20261222_015454#1] trading_engine.market_data.live_repository fetch_intraday:127 [repo] fetch_intraday ...
```

* `startup` — application startup (config, logging init)
* `live_<YYYYMMDD>_<HHMMSS>` — one live session (warm-up, feed, market check)
* `live_<...>#<n>` — backtest iteration n inside that session (every record
  of the sweep, across every class and worker thread)

Follow one iteration end-to-end:

```powershell
Select-String "live_20261222_015454#1" logs\application.log
```

The trace ID is propagated automatically via `trace_scope()` (contextvars +
thread-local + a shared scope stack, so worker threads inherit it — Python
3.14 no longer propagates contextvars into new threads). Use it in your own
code with:

```python
from trading_engine.monitoring.logging_config import trace_scope

with trace_scope("my_custom_unit"):
    logger.info("correlated with my_custom_unit")
```

## Per-bar pattern decisions (opt-in)

Enable the per-bar pattern trace to see every candle-pattern bar and what
happened to it:

```powershell
$env:TRADING_ENGINE_TRACE_PATTERNS = "1"
python run_answers.py quick_Live_answers.txt
Remove-Item Env:TRADING_ENGINE_TRACE_PATTERNS
```

```powershell
Select-String "\[strategy\] pattern:" logs\application.log
```

```
[strategy] pattern: 1min 2026-12-14 11:32:00+05:30 Bearish Big Body -> SIGNAL SELL entry=25866.20 sl=25878.50 tp=25847.75
[strategy] pattern: 1min 2026-12-15 09:23:00+05:30 Bearish Big Body -> blocked (opening-bell)
[strategy] pattern: 1min 2026-12-14 09:19:00+05:30 Bearish Big Body -> blocked (warmup)
[strategy] pattern: 1min 2026-12-14 10:56:00+05:30 Bullish Pin Bar -> blocked (entry-filter)
```

Block reasons: `warmup` (indicator warm-up), `forming-bar` (incomplete bar),
`opening-bell` (09:15–09:30), `blocked-pattern` (config blocklist),
`longs-disabled` / `shorts-disabled`, `entry-filter` (trend/volume/window/
chop/regime gates). This trace is **off by default** — a full sweep holds
tens of thousands of candidate bars.

Trace prefixes per class:

| Prefix | Source | Content |
|---|---|---|
| `[flow]` | `engine.live_engine`, `prompts.input` | config collection, guards, warm-up, market-open check, feed client, session loop, trigger fired, preset sweep, stability ranking, execution-state writes |
| `[feed]` | `market_data.feed_client` | WebSocket connect/disconnect/reconnect, tick counters |
| `[dhan]` | `market_data.dhan_rest` | REST fetches and retries |
| `[repo]` | `market_data.live_repository` | configure, warm-up, fetch, reconciliation |
| `[store]` / `[bar]` | `candles.store` / `candles.builder` | warm-up set, appended bars, finalized OHLCV bars |
| `[driver]` | `monitoring.driver` | feed client lifecycle, polls |
| `[strategy]` | `strategies.ema` | signal generation + buy/sell counts |
| `[dag]` / `[regime]` | `indicators.*` | indicator/regime computations |
| `[backtest]` | `execution.backtester` | every trade OPENED/CLOSED (entry, SL/TP, reason, pnl) |
| `[analyzer]` | `execution.analyzer` | per-timeframe metrics |
| `[tf]` | `execution.optimizer` | per-timeframe optimize |
| `[presets]` | `risk.presets` | per-preset overrides |
| `[stability]` | `stability.engine` | ranking + winner verdict |
| `[validate]` | `utils.validation` | config validation results |
| `[session]` | `storage.session` | CSV writes |
| `[file_io]` | `storage.file_io` | file-lock retries |
| `[settings]` | `config.settings` | env-file loading (names only) |

The `[flow]` trace is **on by default** in `config/logging.yaml`
(`trading_engine.engine.live_engine: level: DEBUG`). For the full trace
including per-timeframe and per-bar lines, uncomment the corresponding
entries in the `files:` section, or run with:

```powershell
$env:TRADING_ENGINE_TRACE = "1"     # DEBUG for the whole engine (no file edit)
python run_answers.py quick_Live_answers.txt
Remove-Item Env:TRADING_ENGINE_TRACE
```

Follow the flow in real time:

```powershell
Get-Content logs\application.log -Wait -Tail 50        # follow
Select-String "\[flow\]" logs\application.log          # just the pipeline
```

## Performance model (live trading)

* Records are handed to a **bounded queue** (`QueueHandler`) — no formatting
  or I/O happens on the trading thread.
* A single **QueueListener** thread formats and writes everything.
* Message formatting is **lazy** (never call `str.format`/f-strings just to
  pass a string to the logger — pass arguments):
  ```python
  logger.debug("tick ltp=%s qty=%s", ltp, qty)          # good
  logger.debug(f"tick ltp={ltp} qty={qty}")             # avoid (cost paid even when dropped)
  ```
* Guard expensive work with `if logger.isEnabledFor(logging.DEBUG):`.
* The queue is bounded (`queue.max_size`) with an explicit overflow policy;
  dropped records are **counted** and reported (throttled). `drop_newest`
  never drops `CRITICAL` records — if necessary it evicts the oldest
  non-critical record instead.
* Don't log every market tick — log lifecycle events and aggregates
  (see the default `candles: WARNING` module level).
* `shutdown_logging()` (registered via `atexit`) drains the queue, flushes
  and closes handlers.

## Security (redaction)

`redaction.enabled: true` masks, on **every** destination, before writing:

* `key = value` secrets (`access_token`, `api_key`, `password`, `secret`,
  `authorization`, …),
* JWT tokens (`eyJ…`),
* `Bearer …` / `Basic …` authorization values,
* any extra regex patterns configured under `redaction.patterns`.

Never log credentials at all; redaction is the last line of defense.

## Programmatic API

```python
from trading_engine.monitoring.logging_config import (
    configure_logging_from_file, reload_logging, shutdown_logging,
    flush_logging, get_logging_status, get_logging_config,
)

configure_logging_from_file()          # config/logging.yaml (or TRADING_ENGINE_LOGGING_CONFIG)
get_logging_status()                   # active config + queue statistics
reload_logging()                       # True when applied, False when rejected
flush_logging(timeout=5.0)             # wait for the queue to drain
shutdown_logging()                     # flush + close + restore prior state
```
