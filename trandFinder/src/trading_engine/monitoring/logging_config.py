"""Centralized logging configuration engine for the live trading application.

Everything is controlled from one file (``config/logging.yaml`` by default) —
no Python code changes are needed to enable/disable or raise/lower logging
for any module or individual file. See ``docs/LOGGING.md``.

Design highlights:

* **Priority**: individual file > package > global default, with
  longest-prefix matching. An exact file entry overrides its parent package,
  including when the parent package is disabled.
* **Async pipeline**: records are handed to a bounded queue by a
  ``QueueHandler`` (no formatting in the calling/trading thread) and written
  by a single ``QueueListener`` thread. Overflow policy is explicit and
  dropped records are counted — CRITICAL records are never silently lost.
* **Dynamic reload**: the config file is watched (polling) and re-applied
  atomically; a broken config is rejected and the previous working config
  stays active. Existing logger references remain valid (levels are applied
  in place; logger objects are never replaced).
* **Automatic logger configuration**: a ``logging.Logger`` subclass applies
  the effective namespace settings the moment a logger is created, so rules
  also cover loggers instantiated after startup.
* **Redaction**: a formatting filter masks credentials (tokens, keys,
  passwords, authorization headers, JWTs) on every destination.
* **Duplicate-handler prevention**: handler sets are rebuilt from the config
  on every apply; re-applying never stacks handlers.

Public API::

    configure_logging_from_file(path=None, watch=True, verbose=False)
    reload_logging() -> bool
    shutdown_logging()
    flush_logging(timeout: float = 5.0)
    get_logging_status() -> dict
    get_logging_config() -> LoggingConfig | None

Usage in application files::

    import logging

    logger = logging.getLogger(__name__)
"""

from __future__ import annotations

import atexit
import collections
import contextvars
import logging
import logging.handlers  # noqa: F401 - RotatingFileHandler lives in the submodule
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:  # PyYAML is the selected format (see pyproject.toml).
    import yaml
except ImportError:  # pragma: no cover - the dependency is declared in pyproject
    yaml = None

DEFAULT_CONFIG_PATH = "config/logging.yaml"
ENV_CONFIG_PATH = "TRADING_ENGINE_LOGGING_CONFIG"


def _ist_converter(epoch: float) -> time.struct_time:
    """struct_time for epoch seconds as IST wall clock (Asia/Kolkata, UTC+05:30).

    stdlib ``logging.Formatter`` calls ``converter(record.created)``; shifting
    the epoch by the fixed IST offset keeps log timestamps in Indian market
    time regardless of the host machine's timezone. The offset is imported
    lazily from ``trading_engine.utils.timezone`` (single source of truth)
    without pulling its pandas/numpy imports into logging startup.
    """
    from trading_engine.utils.timezone import IST_OFFSET

    return time.gmtime(epoch + IST_OFFSET.total_seconds())


def _project_root() -> Path:
    """Project root: this file lives at src/trading_engine/monitoring/logging_config.py."""
    return Path(__file__).resolve().parents[3]


def _resolve_output_path(path: str) -> Path:
    """Resolve a configured output path against the project root.

    Relative paths (``logs/application.log``) always land under the project
    root, independent of the working directory the engine was started from.
    """
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return _project_root() / resolved

OFF_LEVEL = logging.CRITICAL + 10  # internal "disabled" marker
_LEVEL_NAMES: Dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
    "OFF": OFF_LEVEL,
}

# Built-in redaction patterns (always active when redaction is enabled).
# Order matters: header-style patterns run before key=value patterns so a
# value like "Bearer <token>" is never partially consumed.
_BUILTIN_REDACTION_PATTERNS: Tuple[str, ...] = (
    # Authorization: Bearer <token> / auth = Basic <value>
    r"(?i)(\b(?:authorization|auth)\s*[=:]\s*"
    r"(?:(?:bearer|basic|token)\s+)?)[A-Za-z0-9._~+/=\-]{8,}",
    # key = value secrets
    r"(?i)(\b(?:access[_-]?token|api[_-]?key|apikey|client[_-]?secret|"
    r"password|passwd|secret|dhan[_-]?access[_-]?token)"
    r"\s*[=:]\s*)[^\s,;\"']+",
    # JSON Web Tokens (header.payload.signature)
    r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b",
    # bare scheme values (Bearer / Basic / token ...)
    r"(?i)(\b(?:bearer|basic|token)\s+)[A-Za-z0-9._~+/=\-]{8,}",
)


class LoggingConfigError(ValueError):
    """Raised when the logging configuration is missing or invalid."""


# Application loggers are the trading_engine package (and its submodules).
# Everything else is third-party and is NEVER governed by the centralized
# configuration (global disable must not disable unrelated libraries).
def _is_application_logger(name: str) -> bool:
    return name == "trading_engine" or name.startswith("trading_engine.")


def _is_pytest_capture_handler(handler: logging.Handler) -> bool:
    """True for pytest's internal capture handlers (must survive shutdown)."""
    return handler.__class__.__module__.startswith("_pytest")


# ===========================================================================
# Configuration model
# ===========================================================================


@dataclass(frozen=True)
class NamespaceControl:
    """Enabled/level control for one module or file namespace.

    ``enabled`` / ``level`` are ``None`` when unspecified, meaning "inherit
    from the next configuration layer".
    """

    enabled: Optional[bool] = None
    level: Optional[int] = None  # None = inherit; OFF_LEVEL = disabled

    @property
    def is_off(self) -> bool:
        return self.enabled is False or self.level == OFF_LEVEL


@dataclass(frozen=True)
class OutputSpec:
    """One logging destination."""

    name: str
    enabled: bool
    level: int
    path: Optional[str] = None  # None for the console
    max_bytes: Optional[int] = None  # None = no rotation (grows forever)
    backup_count: int = 5  # how many rotated *.1/*.2/... files to keep


@dataclass(frozen=True)
class LoggingConfig:
    """Immutable snapshot of the complete logging configuration."""

    enabled: bool
    default_level: int
    modules: Tuple[Tuple[str, NamespaceControl], ...] = ()
    files: Tuple[Tuple[str, NamespaceControl], ...] = ()
    outputs: Tuple[OutputSpec, ...] = ()
    queue_max_size: int = 10000
    overflow_policy: str = "drop_newest"  # drop_newest | drop_oldest
    redaction_enabled: bool = True
    redaction_patterns: Tuple[str, ...] = ()
    reload_interval_sec: float = 2.0


def _default_outputs() -> Tuple[OutputSpec, ...]:
    return (
        OutputSpec("console", True, logging.WARNING),
        OutputSpec("file", True, logging.DEBUG, "logs/application.log"),
        OutputSpec("error_file", True, logging.ERROR, "logs/errors.log"),
    )


DEFAULT_LOGGING_CONFIG = LoggingConfig(
    enabled=True,
    default_level=logging.INFO,
    outputs=_default_outputs(),
    queue_max_size=10000,
    overflow_policy="drop_newest",
    redaction_enabled=True,
)


# ===========================================================================
# Configuration parsing
# ===========================================================================


def _as_bool(value, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes", "on", "1", "enabled"):
            return True
        if low in ("false", "no", "off", "0", "disabled"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    raise LoggingConfigError(f"{where}: invalid enabled value {value!r}")


def _as_level(value, where: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        if value in (logging.NOTSET, logging.DEBUG, logging.INFO, logging.WARNING,
                     logging.ERROR, logging.CRITICAL):
            return value
    if isinstance(value, str):
        key = value.strip().upper()
        if key in _LEVEL_NAMES:
            return _LEVEL_NAMES[key]
    raise LoggingConfigError(
        f"{where}: invalid level {value!r} "
        f"(expected DEBUG|INFO|WARNING|ERROR|CRITICAL|OFF; quote 'OFF' in "
        f"YAML because YAML 1.1 parses bare OFF as the boolean false)"
    )


def _parse_control(raw, where: str) -> NamespaceControl:
    """Accept a mapping, a shorthand level string, or a shorthand bool."""
    if raw is None or raw == "":
        return NamespaceControl()
    if isinstance(raw, bool):
        return NamespaceControl(enabled=raw)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return NamespaceControl(level=_as_level(int(raw), where))
    if isinstance(raw, str):
        key = raw.strip().upper()
        if key in _LEVEL_NAMES:
            return NamespaceControl(level=_LEVEL_NAMES[key])
        low = raw.strip().lower()
        if low in ("true", "false", "yes", "no", "on", "1", "0", "enabled", "disabled"):
            return NamespaceControl(enabled=_as_bool(raw, where))
        raise LoggingConfigError(
            f"{where}: invalid shorthand {raw!r} "
            f"(expected a level name or true/false)"
        )
    if isinstance(raw, dict):
        control = NamespaceControl()
        if "enabled" in raw:
            control = replace(control, enabled=_as_bool(raw["enabled"], where))
        if "level" in raw:
            control = replace(control, level=_as_level(raw["level"], where))
        return control
    raise LoggingConfigError(f"{where}: unsupported control value {raw!r}")


def _parse_namespaces(raw, where: str) -> Tuple[Tuple[str, NamespaceControl], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise LoggingConfigError(f"{where}: must be a mapping")
    entries = []
    for key, value in raw.items():
        name = str(key).strip()
        if not name:
            raise LoggingConfigError(f"{where}: empty namespace key")
        entries.append((name, _parse_control(value, f"{where}.{name}")))
    return tuple(entries)


def _as_size(value, where: str) -> Optional[int]:
    """Parse a byte size (int) or a shorthand string (10MB / 512KB / 1GB)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise LoggingConfigError(f"{where}: must be a byte size")
    if isinstance(value, int):
        if value <= 0:
            raise LoggingConfigError(f"{where}: must be > 0")
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(B|KB|MB|GB)?\s*", value.upper())
        if not match:
            raise LoggingConfigError(f"{where}: invalid size {value!r} (e.g. 10MB)")
        number = float(match.group(1))
        unit = match.group(2) or "B"
        multiplier = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[unit]
        return int(number * multiplier)
    raise LoggingConfigError(f"{where}: invalid size {value!r}")


def _parse_output(name: str, raw, where: str) -> OutputSpec:
    if isinstance(raw, bool):
        return OutputSpec(name=name, enabled=raw, level=logging.NOTSET)
    if not isinstance(raw, dict):
        raise LoggingConfigError(f"{where}: must be a mapping")
    enabled = _as_bool(raw.get("enabled", True), f"{where}.enabled")
    level = _as_level(raw.get("level", logging.DEBUG), f"{where}.level")
    path = raw.get("path")
    if path is not None:
        path = str(path)
        if not path:
            raise LoggingConfigError(f"{where}.path must not be empty")
    max_bytes = _as_size(raw.get("max_bytes"), f"{where}.max_bytes")
    backup_count = int(raw.get("backups", 5))
    if backup_count < 1:
        raise LoggingConfigError(f"{where}.backups must be >= 1")
    return OutputSpec(
        name=name,
        enabled=enabled,
        level=level,
        path=path,
        max_bytes=max_bytes,
        backup_count=backup_count,
    )


def parse_logging_config(data) -> LoggingConfig:
    """Build a validated :class:`LoggingConfig` from parsed YAML data.

    Raises:
        LoggingConfigError: on any structural or value error. Callers use
            this to reject a bad configuration before it is applied.
    """
    if not isinstance(data, dict):
        raise LoggingConfigError("top level must be a mapping")
    root = data.get("logging", data)
    if not isinstance(root, dict):
        raise LoggingConfigError("'logging' section must be a mapping")

    enabled = _as_bool(root.get("enabled", True), "logging.enabled")
    default_level = _as_level(
        root.get("default_level", "INFO"), "logging.default_level"
    )

    modules = _parse_namespaces(root.get("modules"), "logging.modules")
    files = _parse_namespaces(root.get("files"), "logging.files")

    outputs_raw = root.get("outputs")
    outputs = []
    if outputs_raw is not None:
        if not isinstance(outputs_raw, dict):
            raise LoggingConfigError("logging.outputs must be a mapping")
        for name, raw in outputs_raw.items():
            outputs.append(_parse_output(str(name), raw, f"logging.outputs.{name}"))
    if not outputs:
        outputs = list(_default_outputs())
    if any(o.name == "console" and o.path for o in outputs):
        raise LoggingConfigError("logging.outputs.console must not define 'path'")

    queue_raw = root.get("queue") or {}
    if not isinstance(queue_raw, dict):
        raise LoggingConfigError("logging.queue must be a mapping")
    queue_max_size = int(queue_raw.get("max_size", 10000))
    if queue_max_size < 10:
        raise LoggingConfigError("logging.queue.max_size must be >= 10")
    overflow_policy = str(queue_raw.get("overflow", "drop_newest")).strip().lower()
    if overflow_policy not in ("drop_newest", "drop_oldest"):
        raise LoggingConfigError(
            f"logging.queue.overflow must be drop_newest or drop_oldest, "
            f"got {overflow_policy!r}"
        )

    redaction_raw = root.get("redaction") or {}
    if not isinstance(redaction_raw, dict):
        raise LoggingConfigError("logging.redaction must be a mapping")
    redaction_enabled = _as_bool(
        redaction_raw.get("enabled", True), "logging.redaction.enabled"
    )
    patterns = []
    for pattern in redaction_raw.get("patterns") or []:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise LoggingConfigError(
                f"logging.redaction.patterns: invalid regex {pattern!r}: {exc}"
            ) from exc
        patterns.append(pattern)

    reload_raw = root.get("reload") or {}
    if not isinstance(reload_raw, dict):
        raise LoggingConfigError("logging.reload must be a mapping")
    try:
        reload_interval_sec = float(reload_raw.get("interval_sec", 2.0))
    except (TypeError, ValueError) as exc:
        raise LoggingConfigError("logging.reload.interval_sec must be a number") from exc
    if reload_interval_sec < 0:
        raise LoggingConfigError("logging.reload.interval_sec must be >= 0")

    return LoggingConfig(
        enabled=enabled,
        default_level=default_level,
        modules=modules,
        files=files,
        outputs=tuple(outputs),
        queue_max_size=queue_max_size,
        overflow_policy=overflow_policy,
        redaction_enabled=redaction_enabled,
        redaction_patterns=tuple(patterns),
        reload_interval_sec=reload_interval_sec,
    )


def load_logging_config(path: str) -> LoggingConfig:
    """Load and validate the logging configuration from a YAML file.

    Output paths are resolved against the current working directory (run the
    application from the project root), matching the shipped configuration's
    ``logs/...`` paths.
    """
    if yaml is None:
        raise LoggingConfigError(
            "PyYAML is required for configuration files; "
            "install the project with '.[dev]' or 'pyyaml'"
        )
    config_path = Path(path)
    if not config_path.is_file():
        raise LoggingConfigError(f"logging config file not found: {path}")
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise LoggingConfigError(f"cannot parse {path}: {exc}") from exc
    if data is None:
        raise LoggingConfigError(f"logging config file is empty: {path}")
    return parse_logging_config(data)


# ===========================================================================
# Namespace matching and level resolution
# ===========================================================================


def _match_kind(key: str, name: str) -> int:
    """Return the match specificity rank (0 = no match).

    3 = exact, 2 = dotted prefix, 1 = dotted suffix (package-relative name).
    """
    if name == key:
        return 3
    if name.startswith(key + "."):
        return 2
    if name.endswith("." + key):
        return 1
    return 0


def _best_match(controls: Sequence[Tuple[str, NamespaceControl]], name: str):
    """Return the control of the most specific matching key, or None."""
    best_control = None
    best_score = -1
    best_kind = 0
    for key, control in controls:
        kind = _match_kind(key, name)
        if kind == 0:
            continue
        score = (len(key), kind)
        if score > (best_score, best_kind):
            best_score, best_kind = len(key), kind
            best_control = control
    return best_control


# ===========================================================================
# Queue with bounded size and explicit overflow policy
# ===========================================================================


class BoundedLogQueue:
    """Thread-safe FIFO of log records with a maximum size.

    Overflow policy:

    * ``drop_newest``: the incoming record is discarded — except CRITICAL
      records, which evict the oldest non-critical record so critical errors
      are never silently lost.
    * ``drop_oldest``: the oldest record is evicted to make room.

    Dropped records are counted (``dropped_total`` / ``dropped_critical``).
    """

    def __init__(self, maxsize: int, policy: str = "drop_newest") -> None:
        self._deque: collections.deque = collections.deque()
        self._condition = threading.Condition()
        self._maxsize = max(10, int(maxsize))
        self._policy = policy
        self.dropped_total = 0
        self.dropped_critical = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def set_policy(self, policy: str) -> None:
        with self._condition:
            self._policy = policy

    def qsize(self) -> int:
        with self._condition:
            return len(self._deque)

    def put_nowait(self, record) -> bool:
        """Enqueue a record; return False when it was dropped."""
        with self._condition:
            if len(self._deque) < self._maxsize:
                self._deque.append(record)
                self._condition.notify()
                return True

            critical = getattr(record, "levelno", 0) >= logging.CRITICAL
            if self._policy == "drop_oldest":
                self._deque.popleft()
                self.dropped_total += 1
                self._deque.append(record)
                self._condition.notify()
                return True

            # drop_newest: preserve CRITICAL records when possible.
            if critical:
                for index, existing in enumerate(self._deque):
                    if getattr(existing, "levelno", 0) < logging.CRITICAL:
                        del self._deque[index]
                        self.dropped_total += 1
                        self._deque.append(record)
                        self._condition.notify()
                        return True
                # The queue is entirely CRITICAL records: count, never hide.
                self.dropped_critical += 1
            self.dropped_total += 1
            return False

    def get(self, timeout: Optional[float] = None):
        """Pop the oldest record, blocking until one is available."""
        with self._condition:
            while not self._deque:
                self._condition.wait(timeout)
                if timeout is not None and not self._deque:
                    return None
            return self._deque.popleft()

    def put_sentinel(self, sentinel: object) -> None:
        """Append the shutdown sentinel bypassing the overflow policy."""
        with self._condition:
            self._deque.append(sentinel)
            self._condition.notify()

    def drain(self) -> List:
        """Pop every pending record (shutdown flush)."""
        with self._condition:
            pending = list(self._deque)
            self._deque.clear()
            return pending


# ===========================================================================
# Redaction
# ===========================================================================


class RedactingFormatter(logging.Formatter):
    """Formatter that masks secrets in the final formatted message."""

    def __init__(
        self,
        fmt: Optional[str] = None,
        datefmt: Optional[str] = None,
        extra_patterns: Sequence[str] = (),
        enabled: bool = True,
    ) -> None:
        super().__init__(fmt, datefmt)
        self._enabled = enabled
        self._patterns: List[re.Pattern] = [
            re.compile(pattern)
            for pattern in (*_BUILTIN_REDACTION_PATTERNS, *extra_patterns)
        ]

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if not self._enabled:
            return message

        def _redact(match: "re.Match[str]") -> str:
            prefix = match.group(1) or ""
            return f"{prefix}***"

        for pattern in self._patterns:
            message = pattern.sub(_redact, message)
        return message


# ===========================================================================
# Async pipeline: QueueHandler (no formatting on the hot path) + listener
# ===========================================================================


class _FastQueueHandler(logging.Handler):
    """QueueHandler variant that does NOT format in the calling thread.

    Formatting is deferred to the listener thread so live market-data
    threads never pay formatting cost. Only application records enter the
    pipeline; third-party records are left to their own handlers.
    """

    def __init__(self, queue: BoundedLogQueue) -> None:
        super().__init__()
        self.queue = queue

    def filter(self, record: logging.LogRecord) -> bool:
        # Run the configured filter chain first (TraceIdFilter stamps the
        # trace ID here, on the emitting thread), then the namespace gate.
        if not super().filter(record):
            return False
        return _is_application_logger(record.name)

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        # Deliberately no self.format(): formatting happens in the listener.
        return record

    def enqueue(self, record: logging.LogRecord) -> None:
        self.queue.put_nowait(record)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.enqueue(self.prepare(record))
        except Exception:  # a broken record must never break the app thread
            self.handleError(record)


class _QueueListener(threading.Thread):
    """Drains the bounded queue and writes records to the active handlers."""

    _SENTINEL = object()

    def __init__(self, queue: BoundedLogQueue) -> None:
        super().__init__(name="TradingEngineLogListener", daemon=True)
        self.queue = queue
        self._handlers: List[logging.Handler] = []
        self._handlers_lock = threading.Lock()
        self._last_drop_report = 0.0
        self._last_drop_count = 0

    # -- handler management (thread-safe) -----------------------------------
    def set_handlers(self, handlers: Sequence[logging.Handler]) -> None:
        with self._handlers_lock:
            self._handlers = list(handlers)

    def _snapshot_handlers(self) -> List[logging.Handler]:
        with self._handlers_lock:
            return list(self._handlers)

    # -- lifecycle ----------------------------------------------------------
    def stop(self, timeout: float = 10.0) -> None:
        """Drain the queue, then stop. Never called twice on one instance."""
        self.queue.put_sentinel(self._SENTINEL)
        self.join(timeout=timeout)

    def run(self) -> None:
        while True:
            record = self.queue.get()
            if record is self._SENTINEL:
                break
            for handler in self._snapshot_handlers():
                # Enforce the output level explicitly: handler.handle() does
                # not apply handler.level (that check lives in the caller's
                # callHandlers(), which the queue bypasses).
                if record.levelno < handler.level:
                    continue
                try:
                    handler.handle(record)
                except Exception:  # one broken handler must not stop the rest
                    continue
            self._report_drops()

    def _report_drops(self) -> None:
        """Throttled warning when records were dropped (never silent)."""
        dropped = self.queue.dropped_total
        if dropped == self._last_drop_count:
            return
        now = time.monotonic()
        if now - self._last_drop_report < 5.0:
            return
        self._last_drop_count = dropped
        self._last_drop_report = now
        record = logging.LogRecord(
            name="trading_engine.monitoring.logging_config",
            level=logging.WARNING,
            pathname=__file__,
            lineno=0,
            funcName="report_drops",
            msg=(
                "log queue overflow: %d record(s) dropped "
                "(critical_dropped=%d, policy=%s, queue_size=%d)"
            ),
            args=(dropped, self.queue.dropped_critical,
                  getattr(self.queue, "_policy", "?"), self.queue.maxsize),
            exc_info=None,
        )
        record.trace_id = current_trace_id()  # formatter requires the attr
        for handler in self._snapshot_handlers():
            try:
                handler.handle(record)
            except Exception:
                continue


# ===========================================================================
# Auto-configuring logger class
# ===========================================================================


class _AutoConfigLogger(logging.Logger):
    """Logger that applies the current namespace rules on creation."""

    def __init__(self, name: str, level: int = logging.NOTSET) -> None:
        super().__init__(name, level)
        controller = _get_controller()
        if controller is not None:
            enabled, effective_level = controller.effective_for(name)
            self.disabled = not enabled
            self.setLevel(effective_level)


# ===========================================================================
# Controller
# ===========================================================================


class LoggingController:
    """Owns the async pipeline and applies configuration snapshots."""

    def __init__(self, config: LoggingConfig) -> None:
        self._lock = threading.RLock()
        self._config = config
        self._queue = BoundedLogQueue(config.queue_max_size, config.overflow_policy)
        self._queue_handler: Optional[_FastQueueHandler] = None
        self._listener: Optional[_QueueListener] = None
        self._handlers: Dict[str, logging.Handler] = {}
        self._formatters: List[RedactingFormatter] = []
        self._watcher: Optional[_ConfigWatcher] = None
        self._watcher_path: Optional[str] = None

        # Snapshot of the pre-existing root state, restored on shutdown.
        # pytest capture handlers are excluded: they belong to the test
        # runner and must survive our shutdown.
        root = logging.getLogger()
        self._saved_root_handlers = [
            h for h in root.handlers if not _is_pytest_capture_handler(h)
        ]
        self._saved_root_level = root.level
        self._saved_root_disabled = root.disabled
        self._saved_logger_class = logging.getLoggerClass()

    # ------------------------------------------------------------------
    # namespace resolution
    # ------------------------------------------------------------------
    def effective_for(self, name: str) -> Tuple[bool, int]:
        """Return (enabled, level) for a logger name (file > module > global).

        Names outside the ``trading_engine`` namespace are third-party and
        are never governed: they get ``(True, NOTSET)`` and keep their own
        logging behaviour.
        """
        if not _is_application_logger(name):
            return True, logging.NOTSET

        config = self._config
        if not config.enabled:
            return False, config.default_level

        enabled = True
        level = config.default_level

        module_control = _best_match(config.modules, name)
        if module_control is not None:
            if module_control.enabled is not None:
                enabled = module_control.enabled
            if module_control.level is not None:
                level = module_control.level
            if module_control.is_off:
                enabled = False

        file_control = _best_match(config.files, name)
        if file_control is not None:
            if file_control.enabled is not None:
                enabled = file_control.enabled
            elif file_control.level is not None:
                # A file entry that only specifies a level explicitly intends
                # to log: it overrides a disabled parent package.
                enabled = True
            if file_control.level is not None:
                level = file_control.level
            if file_control.is_off:
                enabled = False

        return enabled, level

    @property
    def config(self) -> LoggingConfig:
        return self._config

    # ------------------------------------------------------------------
    # pipeline
    # ------------------------------------------------------------------
    def apply(self, config: LoggingConfig) -> None:
        """Atomically swap in a new configuration and re-apply it."""
        with self._lock:
            self._config = config  # atomic reference swap

            root = logging.getLogger()
            root.disabled = not config.enabled
            root.setLevel(config.default_level)

            # Register the auto-configuring logger class once.
            if not issubclass(logging.getLoggerClass(), _AutoConfigLogger):
                logging.setLoggerClass(_AutoConfigLogger)

            # Apply rules to every existing logger in place (references stay
            # valid - logger objects are never replaced).
            for logger in tuple(logging.Logger.manager.loggerDict.values()):
                if isinstance(logger, logging.Logger):
                    enabled, level = self.effective_for(logger.name)
                    logger.disabled = not enabled
                    logger.setLevel(level)

            # Rebuild handler set from the config (no duplicates possible).
            new_handlers: Dict[str, logging.Handler] = {}
            formatters: List[RedactingFormatter] = []
            for spec in config.outputs:
                if not spec.enabled:
                    continue
                old = self._handlers.get(spec.name)
                if old is not None and self._handler_matches(old, spec):
                    handler = old
                else:
                    if old is not None:
                        self._close_handler(old)
                    handler = self._build_handler(spec)
                formatter = RedactingFormatter(
                    fmt="%(asctime)s %(levelname)-8s [%(trace_id)s] %(name)s %(funcName)s:%(lineno)d %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                    extra_patterns=config.redaction_patterns,
                    enabled=config.redaction_enabled,
                )
                formatter.converter = _ist_converter  # IST wall clock (Asia/Kolkata, UTC+05:30)
                handler.setFormatter(formatter)
                handler.setLevel(spec.level)
                formatters.append(formatter)
                new_handlers[spec.name] = handler

            # Close handlers no longer configured.
            for name, handler in self._handlers.items():
                if name not in new_handlers:
                    self._close_handler(handler)
            self._handlers = new_handlers
            self._formatters = formatters

            # Queue policy updates in place (pending records are kept).
            self._queue.set_policy(config.overflow_policy)

            if self._listener is None:
                self._listener = _QueueListener(self._queue)
                self._queue_handler = _FastQueueHandler(self._queue)
                self._queue_handler.setLevel(logging.DEBUG)
                # Stamp trace_id onto every record on the EMITTING thread.
                self._queue_handler.addFilter(TraceIdFilter())
                root.addHandler(self._queue_handler)
                self._listener.start()
            self._listener.set_handlers(list(new_handlers.values()))

            # File watcher: only stopped here (starting is the caller's
            # decision in configure_logging_from_file); a reload never
            # implicitly starts watching.
            if config.reload_interval_sec <= 0:
                self._stop_watcher()

    def set_config_path_for_watch(self, path: str) -> None:
        self._watcher_path = path

    def _start_watcher(self, path: str, interval: float) -> None:
        if (
            self._watcher is not None
            and self._watcher.path == path
            and self._watcher.interval == interval
            and self._watcher.is_alive()
        ):
            return
        self._stop_watcher()
        self._watcher = _ConfigWatcher(path, interval)
        self._watcher.start()

    def _stop_watcher(self) -> None:
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None

    @staticmethod
    def _handler_matches(handler: logging.Handler, spec: OutputSpec) -> bool:
        if spec.path is None:
            return isinstance(handler, logging.StreamHandler)
        if not isinstance(handler, logging.FileHandler):
            return False
        if os.path.abspath(str(handler.baseFilename)) != os.path.abspath(
            str(_resolve_output_path(spec.path))
        ):
            return False
        if spec.max_bytes is not None:
            return (
                isinstance(handler, logging.handlers.RotatingFileHandler)
                and handler.maxBytes == spec.max_bytes
                and handler.backupCount == spec.backup_count
            )
        return not isinstance(handler, logging.handlers.RotatingFileHandler)

    @staticmethod
    def _build_handler(spec: OutputSpec) -> logging.Handler:
        if spec.path is None:
            return logging.StreamHandler(sys.stderr)
        path = _resolve_output_path(spec.path)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        if spec.max_bytes is not None:
            # Size-based rotation: rolls to <file>.1, .2, ... keeping
            # `backup_count` rotated files, then the oldest is overwritten.
            return logging.handlers.RotatingFileHandler(
                str(path),
                maxBytes=spec.max_bytes,
                backupCount=spec.backup_count,
                encoding="utf-8",
            )
        return logging.FileHandler(str(path), encoding="utf-8")

    @staticmethod
    def _close_handler(handler: logging.Handler) -> None:
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until the queue is drained (bounded wait)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.qsize() == 0:
                return True
            time.sleep(0.01)
        return self._queue.qsize() == 0

    def status(self) -> dict:
        config = self._config
        return {
            "enabled": config.enabled,
            "default_level": logging.getLevelName(config.default_level),
            "module_namespaces": [name for name, _ in config.modules],
            "file_namespaces": [name for name, _ in config.files],
            "outputs": [
                {"name": o.name, "enabled": o.enabled,
                 "level": logging.getLevelName(o.level), "path": o.path,
                 "max_bytes": o.max_bytes, "backup_count": o.backup_count}
                for o in config.outputs
            ],
            "queue": {
                "max_size": self._queue.maxsize,
                "policy": self._queue._policy,
                "pending": self._queue.qsize(),
                "dropped_total": self._queue.dropped_total,
                "dropped_critical": self._queue.dropped_critical,
            },
            "watcher_active": bool(
                self._watcher is not None and self._watcher.is_alive()
            ),
        }

    def shutdown(self) -> None:
        """Flush pending records, close handlers, restore prior root state."""
        with self._lock:
            self._stop_watcher()
            listener = self._listener
            if listener is not None:
                listener.stop(timeout=10.0)
                self._listener = None
            if self._queue_handler is not None:
                try:
                    logging.getLogger().removeHandler(self._queue_handler)
                except Exception:
                    pass
                self._queue_handler = None
            for handler in self._handlers.values():
                self._close_handler(handler)
            self._handlers = {}

            # Restore the pre-existing logging state (keeping any pytest
            # capture handlers the test runner attached in the meantime).
            root = logging.getLogger()
            capture_handlers = [
                h for h in root.handlers if _is_pytest_capture_handler(h)
            ]
            root.handlers[:] = self._saved_root_handlers + capture_handlers
            root.setLevel(self._saved_root_level)
            root.disabled = self._saved_root_disabled
            logging.setLoggerClass(self._saved_logger_class)


class _ConfigWatcher(threading.Thread):
    """Polls the configuration file and reloads it on change."""

    def __init__(self, path: str, interval: float) -> None:
        super().__init__(name="TradingEngineLogConfigWatcher", daemon=True)
        self.path = str(path)
        self.interval = float(interval)
        self._stop_event = threading.Event()
        self._mtime: Optional[float] = None
        try:
            self._mtime = os.path.getmtime(self.path)
        except OSError:
            self._mtime = None

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5.0)

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            try:
                mtime = os.path.getmtime(self.path)
            except OSError:
                continue
            if mtime == self._mtime:
                continue
            self._mtime = mtime
            reload_logging()


# ===========================================================================
# Module-level singleton
# ===========================================================================

_controller: Optional[LoggingController] = None
_controller_lock = threading.RLock()
_shutdown_registered = False

# ===========================================================================
# Trace ID: correlates every log record with its execution unit
# ===========================================================================

# Holds the current trace ID (e.g. "live_20261222_0930#42").
#
# Python 3.14 no longer inherits contextvars into new threads, so propagation
# is three-tier:
#   1. thread-local override (set by trace_scope on the current thread),
#   2. a shared, lock-guarded stack of active trace IDs (the session loop is
#      single-threaded per iteration, so worker threads resolve the id of the
#      iteration they were spawned for),
#   3. the contextvar (same-thread nesting and any future asyncio usage).
_trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "trading_engine_trace_id", default="-"
)
_trace_local = threading.local()
_active_trace_stack: List[str] = []
_active_trace_lock = threading.Lock()


class TraceIdFilter(logging.Filter):
    """Stamps each record with the current trace ID at EMIT time.

    Runs on the emitting thread (attached to the queue handler), so the ID
    survives the async queue and is available to the formatter in the
    listener thread.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = current_trace_id()
        return True


class trace_scope:
    """Set the trace ID for the duration of the block (nestable).

    Usage::

        with trace_scope("live_20261222_0930#7"):
            ...  # every log record here carries that trace ID
    """

    def __init__(self, trace_id: str) -> None:
        self._trace_id = trace_id
        self._token: Optional[contextvars.Token] = None
        self._had_local = False
        self._prev_local: Optional[str] = None

    def __enter__(self) -> "trace_scope":
        self._token = _trace_id_var.set(self._trace_id)
        self._had_local = hasattr(_trace_local, "trace_id")
        self._prev_local = getattr(_trace_local, "trace_id", None)
        _trace_local.trace_id = self._trace_id
        with _active_trace_lock:
            _active_trace_stack.append(self._trace_id)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._token is not None:
            _trace_id_var.reset(self._token)
        if self._had_local:
            _trace_local.trace_id = self._prev_local
        elif hasattr(_trace_local, "trace_id"):
            del _trace_local.trace_id
        with _active_trace_lock:
            if _active_trace_stack:
                _active_trace_stack.pop()


def current_trace_id() -> str:
    """Return the active trace ID (or '-' when none is set).

    Order: thread-local override, then the shared active scope stack, then
    the contextvar default.
    """
    local = getattr(_trace_local, "trace_id", None)
    if local:
        return local
    with _active_trace_lock:
        if _active_trace_stack:
            return _active_trace_stack[-1]
    return _trace_id_var.get() or "-"


def _get_controller() -> Optional[LoggingController]:
    with _controller_lock:
        return _controller


# ---------------------------------------------------------------------------
# Routine logging profile (75Seconds §4.4): SWEEP_LOG_PROFILE=routine lowers
# high-volume per-bar/per-preset DEBUG modules to INFO for live AND replay,
# while WARNING/ERROR/exception traces and audit lines stay visible.
# TRADING_ENGINE_TRACE=1 (or SWEEP_LOG_PROFILE=verbose) restores full DEBUG.
# ---------------------------------------------------------------------------
_ROUTINE_PROFILE_MODULES = (
    "trading_engine.strategies",
    "trading_engine.execution",
    "trading_engine.indicators",
    "trading_engine.engine",
    "trading_engine.candles",
    "trading_engine.market_data",
)


def _env_as_bool(value: str) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "y", "on")


def sweep_log_profile_name() -> str:
    raw = os.getenv("SWEEP_LOG_PROFILE", "").strip().lower()
    return "routine" if raw == "routine" else "verbose"


def apply_routine_logging_profile(config: LoggingConfig) -> LoggingConfig:
    """Return ``config`` with routine-profile module levels lowered to INFO.

    Verbose mode (default) returns the config unchanged; only the
    ``SWEEP_LOG_PROFILE=routine`` env overlay mutates levels. Modules not in
    ``_ROUTINE_PROFILE_MODULES`` are untouched.
    """
    if sweep_log_profile_name() != "routine":
        return config
    if os.getenv("TRADING_ENGINE_TRACE", "").strip().lower() in ("1", "true", "yes", "on"):
        return config
    modules = []
    for name, control in config.modules:
        if name in _ROUTINE_PROFILE_MODULES:
            modules.append((name, NamespaceControl(enabled=True, level=logging.INFO)))
        else:
            modules.append((name, control))
    return replace(config, modules=tuple(modules))


def _resolve_config_path(path: Optional[str]) -> str:
    if path:
        return str(path)
    env = os.getenv(ENV_CONFIG_PATH)
    if env:
        return env
    if Path(DEFAULT_CONFIG_PATH).is_file():
        return DEFAULT_CONFIG_PATH
    root_candidate = _project_root() / DEFAULT_CONFIG_PATH
    if root_candidate.is_file():
        return str(root_candidate)
    return DEFAULT_CONFIG_PATH  # missing -> defaults fallback upstream


def configure_logging_from_file(
    path: Optional[str] = None,
    watch: bool = True,
    verbose: bool = False,
    force: bool = False,
    use_defaults: bool = False,
) -> LoggingController:
    """Initialize the centralized logging system (idempotent by default).

    Args:
        path: YAML configuration file (default ``config/logging.yaml`` or
            the ``TRADING_ENGINE_LOGGING_CONFIG`` environment variable).
        watch: When True, reload the file automatically when it changes.
        verbose: Override the global default level to DEBUG.
        force: Re-initialize even when already configured (tests).
        use_defaults: Skip the file entirely and apply the built-in defaults
            (used as a safe fallback when the startup config is invalid).

    Returns:
        The active :class:`LoggingController`.

    Raises:
        LoggingConfigError: When the file is missing/unparsable AND no
            controller is active yet (a failing reload keeps the old config).

    ``TRADING_ENGINE_TRACE=1`` enables full step-by-step flow tracing
    (DEBUG for the whole engine) without editing the YAML file.
    """
    global _controller, _shutdown_registered
    with _controller_lock:
        if _controller is not None:
            if not force:
                return _controller
            _controller.shutdown()
            _controller = None

        if os.getenv("TRADING_ENGINE_TRACE", "").strip().lower() in ("1", "true", "yes", "on"):
            verbose = True

        config_path = _resolve_config_path(path)
        if use_defaults or not os.path.isfile(config_path):
            config = DEFAULT_LOGGING_CONFIG
            watch = False  # nothing to watch
        else:
            config = load_logging_config(config_path)
        if verbose:
            config = replace(config, default_level=logging.DEBUG)
        # Routine profile overlay (live + replay): SWEEP_LOG_PROFILE=routine
        # quiets per-bar/per-preset DEBUG while TRADING_ENGINE_TRACE=1 /
        # verbose restores it. Never applies when ``verbose`` was forced.
        if not verbose:
            config = apply_routine_logging_profile(config)

        controller = LoggingController(config)
        controller.set_config_path_for_watch(config_path)
        controller.apply(config)
        if watch:
            controller._start_watcher(config_path, config.reload_interval_sec)
        _controller = controller

        if not _shutdown_registered:
            atexit.register(shutdown_logging)
            _shutdown_registered = True
        return controller


def reload_logging(path: Optional[str] = None) -> bool:
    """Reload the configuration file; return True when applied.

    A missing/invalid file keeps the previous working configuration active
    (atomic replacement: the new config is fully parsed and validated before
    it is swapped in).
    """
    controller = _get_controller()
    if controller is None:
        try:
            configure_logging_from_file(path)
            return True
        except LoggingConfigError:
            return False
    config_path = path or controller._watcher_path or _resolve_config_path(None)
    try:
        new_config = load_logging_config(config_path)
    except LoggingConfigError as exc:
        logging.getLogger(__name__).error(
            "logging config reload rejected, keeping previous config: %s", exc
        )
        return False
    new_config = apply_routine_logging_profile(new_config)
    controller.apply(new_config)  # atomic swap under the controller lock
    logging.getLogger(__name__).info("logging configuration reloaded from %s", config_path)
    return True


def shutdown_logging() -> None:
    """Flush pending records and restore the pre-configuration state."""
    global _controller
    with _controller_lock:
        controller = _controller
        _controller = None
    if controller is not None:
        controller.shutdown()


def flush_logging(timeout: float = 5.0) -> bool:
    """Wait for pending log records to be written (tests, shutdown)."""
    controller = _get_controller()
    if controller is None:
        return True
    return controller.flush(timeout)


def get_logging_status() -> dict:
    """Snapshot of the active logging configuration and queue state."""
    controller = _get_controller()
    if controller is None:
        return {"configured": False}
    status = controller.status()
    status["configured"] = True
    return status


def get_logging_config() -> Optional[LoggingConfig]:
    """Return the active immutable configuration snapshot (or None)."""
    controller = _get_controller()
    return controller.config if controller is not None else None


__all__ = [
    "LoggingConfig",
    "LoggingConfigError",
    "NamespaceControl",
    "OutputSpec",
    "LoggingController",
    "DEFAULT_LOGGING_CONFIG",
    "DEFAULT_CONFIG_PATH",
    "configure_logging_from_file",
    "reload_logging",
    "shutdown_logging",
    "flush_logging",
    "get_logging_status",
    "get_logging_config",
    "load_logging_config",
    "parse_logging_config",
    "trace_scope",
    "current_trace_id",
]
