"""Reliability tests for the centralized logging pipeline (contract section 4).

Covers: the reliable audit sink (zero lost execution/audit events under
queue overflow), dropped-by-level counters, bounded critical handling,
shutdown drain, repeated-warning dedup (first / periodic / final) and the
instrumented metrics surface.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pytest

import trading_engine.monitoring.logging_config as lc


@pytest.fixture(autouse=True)
def _teardown_logging():
    yield
    lc.shutdown_logging()


def _write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "logging.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def _configure(tmp_path: Path, *, queue: str, audit: str = "",
               dedup: str = "", level: str = "DEBUG") -> Path:
    app_log = (tmp_path / "app.log").as_posix()
    body = f"""
logging:
  enabled: true
  default_level: "{level}"
  outputs:
    file:
      enabled: true
      level: DEBUG
      path: {app_log}
  queue:
{queue}
{audit}
{dedup}
  reload:
    interval_sec: 0
"""
    path = _write_config(tmp_path, body)
    lc.configure_logging_from_file(str(path), watch=False, force=True)
    return path


class TestAuditSinkReliability:
    def test_ledger_events_survive_queue_overflow(self, tmp_path):
        audit_log = (tmp_path / "audit.log").as_posix()
        _configure(
            tmp_path,
            queue="    max_size: 10\n    overflow: drop_newest",
            audit=f"""
  audit:
    path: {audit_log}
""",
        )
        logger = logging.getLogger("trading_engine.engine.ledger_events")
        for i in range(200):
            logger.info('[ledger-event] {"event": "TEST", "n": %d}', i)
        assert lc.flush_logging()

        content = (tmp_path / "audit.log").read_text(encoding="utf-8")
        assert content.count('"event": "TEST"') == 200
        status = lc.get_logging_status()
        # The best-effort queue may drop DEBUG/INFO records, but the audit
        # sink must have recorded every event.
        assert "dropped_total" in status["queue"]
        assert status["audit"]["failures"] == 0
        assert Path(status["audit"]["path"]) == Path(audit_log)
        assert status["metrics"]["audit_writes"] >= 200

    def test_error_and_critical_always_reach_audit_sink(self, tmp_path):
        audit_log = (tmp_path / "audit.log").as_posix()
        _configure(
            tmp_path,
            queue="    max_size: 10\n    overflow: drop_newest",
            audit=f"""
  audit:
    path: {audit_log}
""",
        )
        logging.getLogger("trading_engine.load").error("audit-error-marker")
        logging.getLogger("trading_engine.load").critical("audit-critical-marker")
        assert lc.flush_logging()
        content = (tmp_path / "audit.log").read_text(encoding="utf-8")
        assert "audit-error-marker" in content
        assert "audit-critical-marker" in content

    def test_drop_by_level_counters_visible(self, tmp_path):
        _configure(
            tmp_path,
            queue="    max_size: 10\n    overflow: drop_newest",
        )
        logger = logging.getLogger("trading_engine.flood")
        for i in range(500):
            logger.debug("flood %d", i)
        assert lc.flush_logging()
        status = lc.get_logging_status()
        assert status["queue"]["dropped_total"] > 0
        assert status["queue"]["drop_by_level"].get("DEBUG", 0) > 0
        assert "max_depth" in status["queue"]
        metrics = status["metrics"]
        for key in ("enqueue_total", "enqueue_wait_max_sec", "processed_total",
                    "throughput_per_sec", "write_calls",
                    "write_latency_max_sec", "rotation_count"):
            assert key in metrics, key

    def test_critical_survives_full_queue_with_bounded_wait(self, tmp_path):
        _configure(
            tmp_path,
            queue="    max_size: 10\n    overflow: drop_newest\n"
                  "    critical_timeout_sec: 0.2",
        )
        logger = logging.getLogger("trading_engine.flood")
        for i in range(200):
            logger.debug("flood %d", i)
        logger.critical("critical-after-flood-marker")
        assert lc.flush_logging()
        status = lc.get_logging_status()
        assert status["queue"]["dropped_critical"] == 0
        content = (tmp_path / "app.log").read_text(encoding="utf-8")
        assert "critical-after-flood-marker" in content


class TestShutdownDrain:
    def test_shutdown_flushes_pending_records(self, tmp_path):
        _configure(
            tmp_path,
            queue="    max_size: 1000\n    overflow: drop_newest",
        )
        logger = logging.getLogger("trading_engine.drain")
        for i in range(50):
            logger.warning("drain-message-%d", i)
        # No flush call: shutdown alone must drain the queue.
        lc.shutdown_logging()
        content = (tmp_path / "app.log").read_text(encoding="utf-8")
        for i in range(50):
            assert f"drain-message-{i}" in content
        assert lc.get_logging_status() == {"configured": False}


class TestWarningDedup:
    def test_first_periodic_and_final_counts(self, tmp_path):
        _configure(
            tmp_path,
            queue="    max_size: 1000\n    overflow: drop_newest",
            dedup="""
  warn_dedup:
    interval_sec: 0.1
""",
        )
        logger = logging.getLogger("trading_engine.dedup")
        # First burst: 5 identical warnings inside one window.
        for _ in range(5):
            logger.warning("dedup-target warning line")
        # Let the window elapse; the next duplicate emits the periodic summary.
        time.sleep(0.3)
        logger.warning("dedup-target warning line")
        # One more duplicate to leave a pending count for the final summary.
        logger.warning("dedup-target warning line")
        lc.shutdown_logging()

        content = (tmp_path / "app.log").read_text(encoding="utf-8")
        lines = [line for line in content.splitlines()
                 if "dedup-target warning line" in line]
        # Original + periodic summary + final count - never 7 copies.
        assert len(lines) == 3, lines
        assert any("repeated warning x6" in line for line in lines)
        assert any("final: warning repeated x7 total" in line for line in lines)

    def test_corrupt_tracking_entry_recovers(self):
        dedup = lc._WarningDedup(interval=30.0)

        def _record():
            rec = logging.LogRecord(
                name="trading_engine.x", level=logging.WARNING, pathname="x",
                lineno=0, msg="same message", args=(), exc_info=None,
            )
            rec.levelname = "WARNING"
            return rec

        first = _record()
        assert dedup.admit(first) is first
        # Simulate the corrupt state that once crashed the listener thread
        # (an entry without its bookkeeping keys).
        key = dedup._key(first)
        with dedup._lock:
            dedup._keys[key] = {"total": 1, "pending": 0}
        # The next admission must rebuild the entry, never raise.
        assert dedup.admit(_record()) is not None

    def test_dedup_exception_cannot_kill_listener(self, tmp_path):
        _configure(tmp_path, queue="    max_size: 1000\n    overflow: drop_newest")
        controller = lc._get_controller()
        original_admit = controller._listener._dedup.admit

        def boom(record):
            raise RuntimeError("poison dedup")

        controller._listener._dedup.admit = boom
        try:
            logging.getLogger("trading_engine.poison").warning("must-survive")
            assert lc.flush_logging()
            assert controller._listener.is_alive()
            content = (tmp_path / "app.log").read_text(encoding="utf-8")
            assert "must-survive" in content
        finally:
            controller._listener._dedup.admit = original_admit


class TestStressPipeline:
    def test_stress_12_workers_zero_lost_audit_events(self, tmp_path):
        """12 workers x 100 events with a small queue: every audit event
        lands in the reliable sink while the best-effort queue drops.""" 
        audit_log = (tmp_path / "audit.log").as_posix()
        _configure(
            tmp_path,
            queue="    max_size: 50\n    overflow: drop_newest",
            audit=f"""
  audit:
    path: {audit_log}
""",
        )
        errors: list = []

        def worker(worker_id):
            try:
                logger = logging.getLogger("trading_engine.engine.ledger_events")
                spam = logging.getLogger(f"trading_engine.worker{worker_id}")
                for n in range(100):
                    logger.info(
                        '[ledger-event] {"event": "POSITION_CARRIED", '
                        '"worker": %d, "n": %d}', worker_id, n,
                    )
                    spam.debug("noise %d %d", worker_id, n)
            except Exception as exc:  # pragma: no cover - failure reporting
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(w,)) for w in range(12)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        assert errors == []
        assert lc.flush_logging()

        content = (tmp_path / "audit.log").read_text(encoding="utf-8")
        assert content.count('"event": "POSITION_CARRIED"') == 12 * 100
        status = lc.get_logging_status()
        assert "dropped_total" in status["queue"]
        assert status["audit"]["failures"] == 0
        # Bounded memory: the queue never exceeds its configured maximum.
        assert status["queue"]["max_depth"] <= 50

class TestBoundedQueueDropCounters:
    def test_drop_by_level_and_critical_preservation(self):
        queue = lc.BoundedLogQueue(10, policy="drop_newest")

        def _record(level, name):
            rec = logging.LogRecord(
                name="trading_engine.x", level=level, pathname="x", lineno=0,
                msg="m", args=(), exc_info=None,
            )
            rec.levelname = name
            return rec

        for _ in range(50):
            queue.put_nowait(_record(logging.DEBUG, "DEBUG"))
        assert queue.dropped_total == 40
        assert queue.drop_by_level["DEBUG"] == 40
        assert queue.dropped_critical == 0
        assert queue.max_depth <= 10

        # A critical record evicts a non-critical one even when full.
        assert queue.put_nowait(_record(logging.CRITICAL, "CRITICAL")) is True
        assert queue.dropped_critical == 0

    def test_bounded_block_drops_only_after_timeout(self):
        queue = lc.BoundedLogQueue(10, policy="drop_newest")
        criticals = [
            logging.LogRecord(
                name="trading_engine.x", level=logging.CRITICAL, pathname="x",
                lineno=0, msg="c%d" % i, args=(), exc_info=None,
            )
            for i in range(11)
        ]
        for rec in criticals:
            rec.levelname = "CRITICAL"
        for rec in criticals[:10]:
            assert queue.put_bounded(rec, timeout=0.05) is True
        # Queue is entirely CRITICAL: bounded wait expires, record dropped
        # and counted - never blocked forever.
        started = time.monotonic()
        assert queue.put_bounded(criticals[10], timeout=0.05) is False
        assert time.monotonic() - started < 2.0
        assert queue.dropped_critical == 1
        assert queue.drop_by_level["CRITICAL"] == 1


class TestStatusSurface:
    def test_status_surface_exposes_pipeline_instrumentation(self, tmp_path):
        _configure(tmp_path, queue="    max_size: 100\n    overflow: drop_oldest")
        logging.getLogger("trading_engine.instr").warning("instrumented")
        assert lc.flush_logging()
        status = lc.get_logging_status()
        assert status["configured"] is True
        assert status["queue"]["policy"] == "drop_oldest"
        assert isinstance(status["metrics"]["processed_by_level"], dict)
        assert status["metrics"]["processed_by_level"].get("WARNING", 0) >= 1
