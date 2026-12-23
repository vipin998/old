"""Tests for the centralized logging system (trading_engine.monitoring.logging_config).

Covers: global on/off, module on/off, file on/off, override priority
(file > module > global), per-level severity, console/file output control,
dynamic reload, invalid-config rollback, duplicate-handler prevention,
concurrent logging+reload, queue overflow (incl. critical preservation),
and secret redaction.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

import trading_engine.monitoring.logging_config as lc


def write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "logging.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def basic_config(
    enabled: bool = True,
    default_level: str = "INFO",
    modules: str = "",
    files: str = "",
    outputs: str = "",
    queue: str = "",
) -> str:
    return f"""
logging:
  enabled: {str(enabled).lower()}
  default_level: "{default_level}"
  modules:
{modules}
  files:
{files}
  outputs:
{outputs}
  queue:
{queue}
  reload:
    interval_sec: 0
"""


def default_outputs(tmp_path: Path) -> str:
    """Default destination block with absolute (tmp) file paths."""
    app_log = (tmp_path / "app.log").as_posix()
    errors_log = (tmp_path / "errors.log").as_posix()
    return f"""
    console:
      enabled: true
      level: WARNING
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
    error_file:
      enabled: true
      level: ERROR
      path: {errors_log}
"""


@pytest.fixture(autouse=True)
def _teardown_logging():
    """Shut the centralized logging system down after every test so no
    controller, queue handler or listener leaks into the next test."""
    yield
    lc.shutdown_logging()


def configure(tmp_path: Path, body: str, **kwargs):
    lc.shutdown_logging()
    path = write_config(tmp_path, body)
    return lc.configure_logging_from_file(str(path), watch=False, force=True, **kwargs)


def test_global_disabled_silences_everything(tmp_path, caplog) -> None:
    configure(tmp_path, basic_config(enabled=False, outputs=default_outputs(tmp_path)))
    logger = logging.getLogger("trading_engine.market_data.feed_client")
    with caplog.at_level(logging.DEBUG):
        logger.debug("should not appear")
        logger.error("should not appear either")
    assert "should not appear" not in caplog.text
    assert "should not appear either" not in caplog.text


def test_global_disabled_does_not_disable_third_party(tmp_path, caplog) -> None:
    configure(tmp_path, basic_config(enabled=False, outputs=default_outputs(tmp_path)))
    third_party = logging.getLogger("some_library.module")
    with caplog.at_level(logging.INFO):
        third_party.info("third party still logs")
    assert "third party still logs" in caplog.text


def test_module_disabled_blocks_its_loggers(tmp_path, caplog) -> None:
    configure(
        tmp_path,
        basic_config(
            modules="""
    trading_engine.market_data:
      enabled: false
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    blocked = logging.getLogger("trading_engine.market_data.websocket")
    unaffected = logging.getLogger("trading_engine.strategies.ema")
    with caplog.at_level(logging.DEBUG):
        blocked.info("module blocked")
        unaffected.info("module ok")
    assert "module blocked" not in caplog.text
    assert "module ok" in caplog.text


def test_file_disabled_blocks_only_that_file(tmp_path, caplog) -> None:
    configure(
        tmp_path,
        basic_config(
            files="""
    trading_engine.market_data.tick_processor:
      enabled: false
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    blocked = logging.getLogger("trading_engine.market_data.tick_processor")
    sibling = logging.getLogger("trading_engine.market_data.websocket")
    with caplog.at_level(logging.DEBUG):
        blocked.info("file blocked")
        sibling.info("sibling ok")
    assert "file blocked" not in caplog.text
    assert "sibling ok" in caplog.text


def test_file_override_module_level(tmp_path, caplog) -> None:
    configure(
        tmp_path,
        basic_config(
            default_level="WARNING",
            modules="""
    trading_engine.market_data:
      enabled: true
      level: INFO
""",
            files="""
    trading_engine.market_data.websocket:
      enabled: true
      level: DEBUG
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    file_logger = logging.getLogger("trading_engine.market_data.websocket")
    sibling = logging.getLogger("trading_engine.market_data.other")
    with caplog.at_level(logging.DEBUG):
        file_logger.debug("file-level DEBUG")
        sibling.debug("sibling INFO - suppressed")
        sibling.info("sibling INFO - visible")
    assert "file-level DEBUG" in caplog.text
    assert "sibling INFO - suppressed" not in caplog.text
    assert "sibling INFO - visible" in caplog.text


def test_file_override_wins_over_disabled_module(tmp_path, caplog) -> None:
    configure(
        tmp_path,
        basic_config(
            modules="""
    trading_engine.market_data:
      enabled: false
""",
            files="""
    trading_engine.market_data.websocket:
      level: DEBUG
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    file_logger = logging.getLogger("trading_engine.market_data.websocket")
    sibling = logging.getLogger("trading_engine.market_data.other")
    with caplog.at_level(logging.DEBUG):
        file_logger.debug("file explicitly enabled despite disabled module")
        sibling.info("still disabled")
    assert "file explicitly enabled despite disabled module" in caplog.text
    assert "still disabled" not in caplog.text


def test_module_overrides_global(tmp_path, caplog) -> None:
    configure(
        tmp_path,
        basic_config(
            default_level="WARNING",
            modules="""
    trading_engine.strategies:
      enabled: true
      level: DEBUG
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    loud = logging.getLogger("trading_engine.strategies.ema")
    normal = logging.getLogger("trading_engine.other")
    with caplog.at_level(logging.DEBUG):
        loud.debug("module DEBUG over global WARNING")
        normal.debug("global WARNING suppresses this")
    assert "module DEBUG over global WARNING" in caplog.text
    assert "global WARNING suppresses this" not in caplog.text


@pytest.mark.parametrize(
    "level,visible_at,hidden_at",
    [
        ("DEBUG", "debug", ""),
        ("INFO", "info", "debug"),
        ("WARNING", "warning", "info"),
        ("ERROR", "error", "warning"),
        ("CRITICAL", "critical", "error"),
        ("OFF", "", "critical"),
    ],
)
def test_severity_levels(tmp_path, caplog, level, visible_at, hidden_at) -> None:
    configure(
        tmp_path,
        basic_config(
            default_level=level,
            outputs=default_outputs(tmp_path),
        ),
    )
    logger = logging.getLogger("trading_engine.some.module")
    with caplog.at_level(logging.DEBUG):
        logger.debug("debug-message")
        logger.info("info-message")
        logger.warning("warning-message")
        logger.error("error-message")
        logger.critical("critical-message")
    for name in ("debug", "info", "warning", "error", "critical"):
        message = f"{name}-message"
        if name == visible_at:
            assert message in caplog.text, f"{level}: {name} should be visible"
        if name == hidden_at:
            assert message not in caplog.text, f"{level}: {name} should be hidden"


def test_longest_prefix_matching(tmp_path, caplog) -> None:
    configure(
        tmp_path,
        basic_config(
            default_level="WARNING",
            modules="""
    trading_engine:
      enabled: true
      level: INFO
    trading_engine.market_data:
      enabled: true
      level: ERROR
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    deep = logging.getLogger("trading_engine.market_data.websocket")
    shallow = logging.getLogger("trading_engine.strategies.ema")
    with caplog.at_level(logging.DEBUG):
        deep.error("deep ERROR visible")
        deep.info("deep INFO hidden (module level ERROR wins)")
        shallow.info("shallow INFO visible (parent level INFO)")
    assert "deep ERROR visible" in caplog.text
    assert "deep INFO hidden (module level ERROR wins)" not in caplog.text
    assert "shallow INFO visible (parent level INFO)" in caplog.text


def test_package_relative_names_match(tmp_path, caplog) -> None:
    """Short keys like 'market_data.websocket' match the full dotted path."""
    configure(
        tmp_path,
        basic_config(
            default_level="WARNING",
            files="""
    market_data.websocket:
      enabled: true
      level: DEBUG
""",
            outputs=default_outputs(tmp_path),
        ),
    )
    logger = logging.getLogger("trading_engine.market_data.websocket")
    sibling = logging.getLogger("trading_engine.market_data.other")
    with caplog.at_level(logging.DEBUG):
        logger.debug("short key matches")
        sibling.debug("sibling hidden")
    assert "short key matches" in caplog.text
    assert "sibling hidden" not in caplog.text


def test_console_off_but_file_on(tmp_path, capsys) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            outputs=f"""
    console:
      enabled: false
      level: WARNING
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
""",
        ),
    )
    logging.getLogger("trading_engine.test").warning("file-only message")
    assert lc.flush_logging()
    captured = capsys.readouterr()
    assert "file-only message" not in captured.err
    log_file = tmp_path / "app.log"
    assert "file-only message" in log_file.read_text(encoding="utf-8")


def test_file_off_but_console_on(tmp_path, capsys) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            outputs=f"""
    console:
      enabled: true
      level: DEBUG
    file:
      enabled: false
      level: DEBUG
      path: {app_log}
""",
        ),
    )
    logging.getLogger("trading_engine.test").warning("console-only message")
    assert lc.flush_logging()
    assert "console-only message" in capsys.readouterr().err
    assert not (tmp_path / "app.log").exists()


def test_error_file_level(tmp_path) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    errors_log_path = (tmp_path / "errors.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            outputs=f"""
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
    error_file:
      enabled: true
      level: ERROR
      path: {errors_log_path}
""",
        ),
    )
    logging.getLogger("trading_engine.test").warning("warn goes to app only")
    logging.getLogger("trading_engine.test").error("error goes to both")
    assert lc.flush_logging()
    app_log = (tmp_path / "app.log").read_text(encoding="utf-8")
    errors_log = (tmp_path / "errors.log").read_text(encoding="utf-8")
    assert "warn goes to app only" in app_log
    assert "warn goes to app only" not in errors_log
    assert "error goes to both" in app_log
    assert "error goes to both" in errors_log


def test_dynamic_reload_applies_new_level(tmp_path, caplog) -> None:
    path = configure(
        tmp_path,
        basic_config(
            default_level="INFO",
            modules="""
    trading_engine.market_data:
      enabled: true
      level: INFO
""",
            outputs=default_outputs(tmp_path),
        ),
    )._watcher_path
    logger = logging.getLogger("trading_engine.market_data.websocket")
    with caplog.at_level(logging.DEBUG):
        logger.debug("hidden at INFO")
    assert "hidden at INFO" not in caplog.text

    # Change the config file: websocket file -> DEBUG.
    new_body = basic_config(
        default_level="INFO",
        modules="""
    trading_engine.market_data:
      enabled: true
      level: INFO
""",
        files="""
    trading_engine.market_data.websocket:
      enabled: true
      level: DEBUG
""",
        outputs=default_outputs(tmp_path),
    )
    Path(path).write_text(new_body, encoding="utf-8")
    assert lc.reload_logging(path)

    with caplog.at_level(logging.DEBUG):
        logger.debug("visible after reload")
    assert "visible after reload" in caplog.text
    # The logger reference stayed valid throughout (same object usable).


def test_invalid_reload_keeps_previous_config(tmp_path, caplog) -> None:
    path = configure(
        tmp_path,
        basic_config(
            default_level="INFO",
            files="""
    trading_engine.market_data.websocket:
      enabled: true
      level: DEBUG
""",
            outputs=default_outputs(tmp_path),
        ),
    )._watcher_path
    logger = logging.getLogger("trading_engine.market_data.websocket")

    Path(path).write_text("logging:\n  default_level: [not, valid\n", encoding="utf-8")
    assert lc.reload_logging(path) is False  # rejected

    with caplog.at_level(logging.DEBUG):
        logger.debug("previous config still active")
    assert "previous config still active" in caplog.text
    assert lc.get_logging_status()["default_level"] == "INFO"


def test_no_duplicate_handlers_on_reconfigure(tmp_path) -> None:
    path = configure(tmp_path, basic_config(outputs=default_outputs(tmp_path)))._watcher_path
    logger = logging.getLogger("trading_engine.test")
    logger.warning("one")
    assert lc.flush_logging()

    # Reload with the same outputs (repeatedly).
    for _ in range(3):
        assert lc.reload_logging(path)
    logger.warning("two")
    assert lc.flush_logging()

    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert content.count("two\n") == 1  # exactly one write per record
    status = lc.get_logging_status()
    assert len(status["outputs"]) == 3  # handler set rebuilt, never stacked


def test_concurrent_logging_and_reload(tmp_path) -> None:
    path = configure(tmp_path, basic_config(outputs=default_outputs(tmp_path)))._watcher_path
    stop = threading.Event()
    errors: list = []

    def spammer(name: str) -> None:
        logger = logging.getLogger(f"trading_engine.load.{name}")
        try:
            while not stop.is_set():
                logger.debug("tick %s", name)
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=spammer, args=(f"t{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for _ in range(10):
        assert lc.reload_logging(path)
        time.sleep(0.01)
    stop.set()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors
    assert lc.flush_logging()


def test_queue_overflow_counts_drops_but_keeps_critical(tmp_path) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            queue="""
    max_size: 10
    overflow: drop_newest
""",
            outputs=f"""
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
""",
        ),
    )
    logger = logging.getLogger("trading_engine.flood")
    for i in range(200):
        logger.debug("flood %d", i)
    logger.critical("critical survives overflow")
    assert lc.flush_logging()

    status = lc.get_logging_status()
    assert status["queue"]["dropped_total"] > 0
    assert status["queue"]["dropped_critical"] == 0  # criticals never dropped
    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "critical survives overflow" in content


def test_redaction_masks_secrets(tmp_path) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            outputs=f"""
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
""",
        ),
    )
    token = (
        "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzUxMiJ9.eyJpc3MiOiJkaGFuIn0."
        "c2lnbmF0dXJlX3NlY3JldA"
    )
    logging.getLogger("trading_engine.security").info(
        "connecting with access_token=%s and password=hunter2", token
    )
    logging.getLogger("trading_engine.security").info("Authorization: Bearer abcdefghijklmnop")
    assert lc.flush_logging()
    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "hunter2" not in content
    assert "abcdefghijklmnop" not in content
    assert token not in content
    assert "***" in content  # masked, not removed silently


def test_redaction_can_be_disabled(tmp_path) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        f"""
logging:
  enabled: true
  default_level: DEBUG
  redaction:
    enabled: false
  outputs:
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
  reload:
    interval_sec: 0
""",
    )
    logging.getLogger("trading_engine.security").warning("password=visible-when-disabled")
    assert lc.flush_logging()
    assert "visible-when-disabled" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_output_paths_resolve_against_project_root() -> None:
    """Relative log paths must land under the project root, independent of
    the working directory (the same guarantee as the .env lookup)."""
    from trading_engine.monitoring.logging_config import _project_root, _resolve_output_path

    assert _resolve_output_path("logs/application.log") == _project_root() / "logs" / "application.log"
    absolute = Path(__file__).resolve()
    assert _resolve_output_path(str(absolute)) == absolute


def test_parse_rejects_invalid_level(tmp_path) -> None:
    with pytest.raises(lc.LoggingConfigError, match="default_level"):
        lc.parse_logging_config({"logging": {"default_level": "LOUD"}})


def test_parse_rejects_invalid_overflow(tmp_path) -> None:
    with pytest.raises(lc.LoggingConfigError, match="overflow"):
        lc.parse_logging_config(
            {"logging": {"queue": {"overflow": "explode"}}}
        )


def test_parse_rejects_invalid_regex(tmp_path) -> None:
    with pytest.raises(lc.LoggingConfigError, match="invalid regex"):
        lc.parse_logging_config(
            {"logging": {"redaction": {"patterns": ["("]}}}
        )


def test_parse_rejects_invalid_enabled(tmp_path) -> None:
    with pytest.raises(lc.LoggingConfigError, match="enabled"):
        lc.parse_logging_config({"logging": {"enabled": "sometimes"}})


def test_config_watcher_reloads_without_restart(tmp_path) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    body = f"""
logging:
  enabled: true
  default_level: "INFO"
  outputs:
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
  reload:
    interval_sec: 0.1
"""
    path = write_config(tmp_path, body)
    lc.configure_logging_from_file(str(path), watch=True, force=True)
    logger = logging.getLogger("trading_engine.watch.me")
    logger.debug("hidden before edit")
    assert lc.flush_logging()
    assert "hidden before edit" not in (tmp_path / "app.log").read_text(encoding="utf-8")

    # Edit the file - the watcher must pick it up without a restart.
    edited = body.replace('default_level: "INFO"', 'default_level: "DEBUG"')
    time.sleep(0.2)  # ensure the mtime changes
    path.write_text(edited, encoding="utf-8")

    deadline = time.monotonic() + 5.0
    active = lc.get_logging_config()
    while time.monotonic() < deadline:
        if active is not None and active.default_level == logging.DEBUG:
            break
        time.sleep(0.1)
        active = lc.get_logging_config()
    assert active is not None
    assert active.default_level == logging.DEBUG

    logger.debug("visible after auto reload")
    assert lc.flush_logging()
    assert "visible after auto reload" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_trace_id_stamps_records(tmp_path) -> None:
    configure(tmp_path, basic_config(outputs=default_outputs(tmp_path)))
    logger = logging.getLogger("trading_engine.trace")

    with lc.trace_scope("session-abc"):
        with lc.trace_scope("session-abc#7"):
            logger.warning("inside nested scope")
        logger.warning("inside session scope")
    logger.warning("outside any scope")

    assert lc.flush_logging()
    content = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "session-abc#7" in content
    assert "session-abc" in content
    assert "-" in content  # outside-scope records carry the default marker


def test_trace_id_propagates_to_threads(tmp_path) -> None:
    configure(tmp_path, basic_config(outputs=default_outputs(tmp_path)))
    emitted: list[str] = []

    def worker() -> None:
        # Thread created inside the scope inherits the trace ID.
        logging.getLogger("trading_engine.worker").warning("worker record")
        emitted.append(lc.current_trace_id())

    with lc.trace_scope("live_1#3"):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=5)

    assert emitted == ["live_1#3"]
    assert lc.flush_logging()
    assert "live_1#3" in (tmp_path / "app.log").read_text(encoding="utf-8")


def test_trace_scope_restores_previous_id() -> None:
    assert lc.current_trace_id() == "-"
    with lc.trace_scope("outer"):
        assert lc.current_trace_id() == "outer"
        with lc.trace_scope("inner"):
            assert lc.current_trace_id() == "inner"
        assert lc.current_trace_id() == "outer"
    assert lc.current_trace_id() == "-"


def test_size_shorthand_parsing() -> None:
    assert lc._as_size("10MB", "x") == 10 * 1024 * 1024
    assert lc._as_size("512KB", "x") == 512 * 1024
    assert lc._as_size("1GB", "x") == 1024 ** 3
    assert lc._as_size(2048, "x") == 2048
    assert lc._as_size(None, "x") is None
    with pytest.raises(lc.LoggingConfigError, match="invalid size"):
        lc._as_size("huge", "x")
    with pytest.raises(lc.LoggingConfigError, match="must be > 0"):
        lc._as_size(0, "x")


def test_file_rotation_at_configured_size(tmp_path) -> None:
    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            outputs=f"""
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
      max_bytes: 2KB
      backups: 2
""",
        ),
    )
    logger = logging.getLogger("trading_engine.rotation")
    for i in range(300):
        logger.warning("rotation filler line %04d 0123456789 0123456789 0123456789", i)
    assert lc.flush_logging()

    assert (tmp_path / "app.log").exists()
    # 2KB limit with ~300 lines of ~60 bytes must have rotated at least once.
    assert (tmp_path / "app.log.1").exists()
    status = lc.get_logging_status()
    file_output = next(o for o in status["outputs"] if o["name"] == "file")
    assert file_output["max_bytes"] == 2048
    assert file_output["backup_count"] == 2


def test_no_rotation_when_max_bytes_absent(tmp_path) -> None:

    app_log = (tmp_path / "app.log").as_posix()
    configure(
        tmp_path,
        basic_config(
            default_level="DEBUG",
            outputs=f"""
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
""",
        ),
    )
    status = lc.get_logging_status()
    file_output = next(o for o in status["outputs"] if o["name"] == "file")
    assert file_output["max_bytes"] is None  # grows forever unless configured


def test_shutdown_restores_prior_root_state(tmp_path) -> None:
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    configure(tmp_path, basic_config(outputs=default_outputs(tmp_path)))
    assert root.handlers != original_handlers
    lc.shutdown_logging()
    assert root.handlers == original_handlers
    assert lc.get_logging_status() == {"configured": False}
