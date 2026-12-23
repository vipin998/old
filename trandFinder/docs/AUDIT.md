# Audit of the original project

Standards violations found while inspecting
`C:\Users\ADMIN\old\ema_backtesting_framework` (the FIRST ACTION of the
extraction brief). The original project was left unchanged; every issue below
is either fixed in the new project or documented as accepted ported legacy
behaviour with a reason.

## 1. Security

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| S1 | **Real credentials committed** — `.env` and `.env.example` contain a live `DHAN_ACCESS_TOKEN` and `DHAN_CLIENT_ID`. | `.env`, `.env.example` | Fixed: new project ships placeholder-only `.env.example`; `.env` is git-ignored. Rotate the exposed token. |
| S2 | `eval()` of expression strings from config templates (`validation_rules`, `conditional_targets`). Sandboxed (`{"__builtins__": {}}`) but not airtight, and dormant for the canonical template. | `src/services/config_validator.py:199,229` | Kept for behavioural parity with `# nosec B307` justification; documented here. Templates are local, trusted inputs — treat any third-party template as code. |
| S3 | Retry-jitter uses the Mersenne-Twister `random` (fine for jitter, flagged by bandit). | `dhan_repository.py:510` | Kept with `# nosec B311` (non-cryptographic use). |
| S4 | Order execution disabled by default — OK (`EXECUTION_MODE=paper`); the live-feed path places no orders at all. | `.env.example` | Preserved in the new project. |
| S5 | Broad `except Exception` in many loop bodies (live feed client, bar store, execution-state writes). Defensive at integration boundaries, but they also swallow bugs. | e.g. `live_feed_client.py`, `application.py` | Accepted as ported legacy behaviour (feed resilience); noted for incremental hardening. |

## 2. Type safety

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| T1 | ~90% of the codebase has no type annotations (or `Any`-equivalent dicts). | across `src/` | New code fully typed + mypy-checked; ported modules typed at boundaries, strict mypy scoped to new code (documented in `pyproject.toml`). |
| T2 | `BacktestConfig` uses untyped `dict` fields for nested configuration (volume filter, partial exits, targets) instead of dataclasses/TypedDicts. | `backtest_config.py` | Preserved for behaviour; a typed settings layer (TOML loader) sits in front. |
| T3 | `replay_now: object = None` — object-typed config field. | `backtest_config.py` | Replay is out of scope; field retained for compatibility. |

## 3. Architecture / coupling

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| A1 | `application.py` (~3,400 lines) mixes orchestration, live feed, replay, scanner, execution-state persistence, ranking and reporting. | `src/application.py` | Extracted into `engine/live_engine.py` (~2,500 lines, live-only); a full split into smaller components is tracked as future work. |
| A2 | `services/__init__.py` eagerly imports every service — importing any one pulls in the optimizer, trade executor and replay clock. | `src/services/__init__.py` | Fixed: per-package slim `__init__` files with explicit exports. |
| A3 | Config collection, presets and feature overrides mixed in one `ui/input_handler.py` (~1,400 lines). | `src/ui/input_handler.py` | Split into `prompts/input.py` (flow) and `risk/presets.py` (RR presets + overrides). |
| A4 | Business logic reaches through to broker SDK types (`dhanhq` imports at module level of repositories). | `dhan_repository.py`, `live_feed_client.py` | Preserved: the market-data layer already isolates the SDK behind repositories; an explicit Protocol boundary is tracked as future work. |
| A5 | Dead code: `_winner_passes_edge_gate`, `_exec_state_clear_stale_open`, orphaned modules (`dtype_guard.py`, `rate_limiter.py`). | `application.py`, `services/`, `repositories/` | Removed from the extraction (not part of the live path). |

## 4. Error handling & logging

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| E1 | `print()`-based logging everywhere; no structured logger, no log levels. | across `src/` | New `monitoring/logging.py` (stdlib logging, UTC, levels) for the entry points; the engine's `live_feed_run.log` contract is preserved. |
| E2 | Silent `except Exception: pass` in several paths (holiday loading, cleanup, summary writes). | `application.py`, `ist_timezone.py` | Preserved where it protects the live feed (a CSV write must never kill the feed); noted. |
| E3 | `except Exception` + `continue` loops over trade CSVs treat corrupt rows as skippable — resilience by design, but no per-row error accounting. | `application.py` | Preserved; documented. |

## 5. Configuration

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| C1 | No declarative config format — only interactive prompts + env vars; JSON templates lack runtime schema enforcement beyond a hand-rolled validator. | `ui/input_handler.py`, `config/*.json` | TOML config added (`config/live.toml.example`) with fail-loud validation; answers-file flow preserved verbatim. |
| C2 | Template path resolution is CWD-relative, so the Quick-Live answers (`max_target_template.json`) silently resolve to "File not found" and skip the advanced targets. | `input_handler.py:639-673` | **Preserved exactly** in the answers flow (documented in `docs/CONFIGURATION.md`); TOML mode fails loudly instead. |
| C3 | Secrets read from `.env`, `.env.local`, `.env.sample`, **`.env.example`** — reading the example file at runtime invites committing values there. | `config/dhan_config.py` | New project reads `.env`/`.env.local` only (`config/settings.py`), plus real environment variables. |

## 6. Testing

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| U1 | No equivalence/regression harness comparing outputs to recorded sessions. | (absent) | Added: `tests/regression/` (recorded 2026-12-21 session) + `scripts/verify_equivalence.py` (original vs extracted engine). |
| U2 | No config-parsing tests, no answers-file contract test, no candle-aggregation tests. | (absent) | Added in `tests/unit/` and `tests/integration/`. |
| U3 | Tests rely on live network access (no recorded-data fixtures). | `tests/` (original) | New suite is fully offline on recorded fixtures. |

## 7. Documentation & tooling

| # | Finding | Location | Resolution |
|---|---------|----------|------------|
| D1 | No ruff/mypy/bandit/pytest-cov/pre-commit configuration. | (absent) | Added in `pyproject.toml` + `.pre-commit-config.yaml`; all gates run clean (bandit: no Medium/High; pip-audit: no known vulnerabilities in runtime deps). |
| D2 | Docstrings inconsistent across modules (some Google-style, many bare). | across `src/` | New modules follow Google-style docstrings; ported modules kept as-is. |

## Residual accepted legacy behaviour (ported by design)

1. Bare `except Exception` guards around feed/CSV/ledger I/O (a persistence
   failure must never stop the live feed).
2. `try/except/continue` when scanning comparison/trades CSVs (skip corrupt
   rows rather than crash the sweep).
3. CWD-relative template resolution in the answers flow.
4. Untyped internal dicts in `BacktestConfig`.
5. The sandboxed `eval` for config-template validation expressions
   (dormant for the canonical template; local trusted input only).
