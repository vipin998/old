import enum
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import TimeoutError, CancelledError
from typing import Any, Dict, List, Optional, Tuple


class WorkerStatus(str, enum.Enum):
    SUCCESS = "SUCCESS"
    ZERO_TRADES = "ZERO_TRADES"
    TIMED_OUT = "TIMED_OUT"
    WORKER_ERROR = "WORKER_ERROR"
    CANCELLED = "CANCELLED"
    WORKER_DIED = "WORKER_DIED"
    WORKER_CRASHED = "WORKER_CRASHED"
    UNEXECUTED = "UNEXECUTED"


def safe_future_result(future, timeout: Optional[float] = None,
                       label: str = "worker") -> Tuple[Any, WorkerStatus, Optional[str]]:
    try:
        result = future.result(timeout=timeout)
        return result, WorkerStatus.SUCCESS, None
    except TimeoutError:
        return None, WorkerStatus.TIMED_OUT, f"{label}: future timed out after {timeout}s"
    except CancelledError:
        return None, WorkerStatus.CANCELLED, f"{label}: future was cancelled"
    except Exception as e:
        tb = traceback.format_exc()
        return None, WorkerStatus.WORKER_ERROR, f"{label}: {type(e).__name__}: {e}\n{tb}"


def safe_future_result_verbose(future, timeout: Optional[float] = None,
                               combo_id: Any = None, label: str = "worker") -> Tuple[Any, WorkerStatus, Optional[str]]:
    try:
        result = future.result(timeout=timeout)
        return result, WorkerStatus.SUCCESS, None
    except TimeoutError:
        pk = f"[{combo_id}] " if combo_id is not None else ""
        msg = f"{pk}{label}: TIMED_OUT after {timeout}s"
        print(f"  {msg}")
        return None, WorkerStatus.TIMED_OUT, msg
    except CancelledError:
        pk = f"[{combo_id}] " if combo_id is not None else ""
        msg = f"{pk}{label}: CANCELLED"
        print(f"  {msg}")
        return None, WorkerStatus.CANCELLED, msg
    except Exception as e:
        pk = f"[{combo_id}] " if combo_id is not None else ""
        tb = traceback.format_exc()
        msg = f"{pk}{label}: WORKER_ERROR: {type(e).__name__}: {e}"
        print(f"  {msg}")
        return None, WorkerStatus.WORKER_ERROR, f"{msg}\n{tb}"


class WorkerHeartbeat:
    def __init__(self, worker_id: int, export_dir: str, interval_sec: float = 5.0):
        self.worker_id = worker_id
        self.interval_sec = interval_sec
        self.export_dir = export_dir
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._heartbeat_path = os.path.join(export_dir, f"heartbeat_worker_{worker_id}.json")

    @property
    def heartbeat_path(self) -> str:
        return self._heartbeat_path

    def _write_heartbeat(self):
        os.makedirs(self.export_dir, exist_ok=True)
        payload = {
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "timestamp": time.time(),
            "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        tmp = self._heartbeat_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        try:
            os.replace(tmp, self._heartbeat_path)
        except Exception:
            pass

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                self._write_heartbeat()
            except Exception:
                pass
            self._stop_event.wait(self.interval_sec)

    def start(self):
        self._stop_event.clear()
        self._write_heartbeat()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"hb-worker-{self.worker_id}")
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


class WorkerHeartbeatMonitor:
    def __init__(self, export_dir: str, timeout_sec: float = 30.0,
                 check_interval_sec: float = 10.0):
        self.export_dir = export_dir
        self.timeout_sec = timeout_sec
        self.check_interval_sec = check_interval_sec
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stale_workers: List[int] = []
        self._lock = threading.Lock()

    def _check(self):
        with self._lock:
            self._stale_workers.clear()
        now = time.time()
        if not os.path.isdir(self.export_dir):
            return
        heartbeat_dir = self.export_dir
        try:
            for fname in os.listdir(heartbeat_dir):
                if not fname.startswith("heartbeat_worker_") or not fname.endswith(".json"):
                    continue
                fpath = os.path.join(heartbeat_dir, fname)
                try:
                    mtime = os.path.getmtime(fpath)
                    age = now - mtime
                    if age > self.timeout_sec:
                        try:
                            worker_id = int(fname.replace("heartbeat_worker_", "").replace(".json", ""))
                        except ValueError:
                            continue
                        with self._lock:
                            self._stale_workers.append(worker_id)
                except Exception:
                    pass
        except Exception:
            pass

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                self._check()
            except Exception:
                pass
            self._stop_event.wait(self.check_interval_sec)

    def start(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="hb-monitor")
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def stale_worker_ids(self) -> List[int]:
        with self._lock:
            return list(self._stale_workers)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


def install_worker_excepthook(worker_id: int, export_dir: str):
    error_log_path = os.path.join(export_dir, f"worker_{worker_id}_errors.log")
    os.makedirs(export_dir, exist_ok=True)
    original_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        try:
            tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            entry = (
                f"\n{'='*60}\n"
                f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] PID={os.getpid()} "
                f"Unhandled exception in worker {worker_id}\n"
                f"{tb_str}"
                f"{'='*60}\n"
            )
            with open(error_log_path, "a") as f:
                f.write(entry)
        except Exception:
            pass
        original_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def collect_worker_error_files(export_dir: str) -> Dict[int, str]:
    errors: Dict[int, str] = {}
    if not os.path.isdir(export_dir):
        return errors
    for fname in os.listdir(export_dir):
        if not fname.startswith("worker_") or not fname.endswith("_errors.log"):
            continue
        try:
            worker_id = int(fname.replace("worker_", "").replace("_errors.log", ""))
        except ValueError:
            continue
        fpath = os.path.join(export_dir, fname)
        try:
            with open(fpath, "r") as f:
                content = f.read().strip()
            if content:
                errors[worker_id] = content
        except Exception:
            pass
    return errors


class ResultTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.success_count = 0
        self.zero_trade_count = 0
        self.error_count = 0
        self.timeout_count = 0
        self.died_count = 0
        self.cancelled_count = 0
        self.total_expected = 0

    def set_total(self, n: int):
        with self._lock:
            self.total_expected = n

    def record(self, status: WorkerStatus):
        with self._lock:
            if status == WorkerStatus.SUCCESS:
                self.success_count += 1
            elif status == WorkerStatus.ZERO_TRADES:
                self.zero_trade_count += 1
            elif status == WorkerStatus.WORKER_ERROR:
                self.error_count += 1
            elif status == WorkerStatus.TIMED_OUT:
                self.timeout_count += 1
            elif status == WorkerStatus.WORKER_DIED:
                self.died_count += 1
            elif status == WorkerStatus.CANCELLED:
                self.cancelled_count += 1

    def tested_count(self) -> int:
        with self._lock:
            return (self.success_count + self.zero_trade_count +
                    self.error_count + self.timeout_count +
                    self.died_count + self.cancelled_count)

    def missing_count(self) -> int:
        return max(0, self.total_expected - self.tested_count())

    def check_completeness(self, total_combinations: int):
        tested = self.tested_count()
        if tested < total_combinations:
            missing = total_combinations - tested
            print(f"\n  *** MISSING: {missing} of {total_combinations} combinations "
                  f"were NOT tested. Workers may have crashed silently. ***")
            print(f"  Success={self.success_count}  ZeroTrades={self.zero_trade_count}  "
                  f"Errors={self.error_count}  Timeouts={self.timeout_count}  "
                  f"Died={self.died_count}  Cancelled={self.cancelled_count}")
            return False
        return True

    def summary(self) -> str:
        with self._lock:
            return (f"Success={self.success_count}  ZeroTrades={self.zero_trade_count}  "
                    f"Errors={self.error_count}  Timeouts={self.timeout_count}  "
                    f"Died={self.died_count}  Cancelled={self.cancelled_count}  "
                    f"Tested={self.tested_count()}/{self.total_expected}")


def classify_zero_trades(metrics: Optional[Dict]) -> bool:
    if metrics is None:
        return True
    total_trades = metrics.get("total_trades", 0)
    if total_trades is None or total_trades == 0:
        return True
    return False
