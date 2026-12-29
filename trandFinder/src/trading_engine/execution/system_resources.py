"""CPU/RAM admission checks for parallel preset execution (75Seconds §4.5.5).

No mandatory third-party dependency: ``psutil`` is used when installed and
degrades to stdlib estimates otherwise. The admission rule reserves
``PARALLEL_RESERVED_CPU_CORES`` logical CPUs and ``PARALLEL_RESERVED_RAM_GB``
GB of RAM for the live feed / main process before dispatching workers.
"""

from __future__ import annotations

import ctypes
import os
from typing import Tuple

try:  # optional
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    psutil = None


def logical_cpu_count() -> int:
    try:
        if psutil is not None:
            return int(psutil.cpu_count(logical=True) or 1)
    except Exception:
        pass
    return int(os.cpu_count() or 1)


def available_ram_gb() -> float:
    """Best-effort available system memory in GB."""
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            return float(vm.available) / (1024.0 ** 3)
        except Exception:
            pass
    # Windows fallback: GlobalMemoryStatusEx via ctypes.
    if os.name == "nt":
        try:

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            state = _MEMORYSTATUSEX()
            state.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
                return float(state.ullAvailPhys) / (1024.0 ** 3)
        except Exception:
            pass
    return -1.0  # unknown


def effective_worker_count(
    requested: int, worker_max: int, reserved_cores: int,
    cpu_count: int | None = None,
) -> int:
    """Effective worker count after capping and CPU reservation."""
    cpus = int(cpu_count if cpu_count is not None else logical_cpu_count())
    budget = max(1, cpus - max(0, int(reserved_cores)))
    return max(1, min(int(requested), int(worker_max), budget))


def admit_parallel(
    requested: int,
    worker_max: int,
    reserved_cores: int,
    reserved_ram_gb: float,
) -> Tuple[bool, int, str]:
    """Decide whether parallel execution may run.

    Returns (allowed, effective_workers, reason). When not allowed,
    effective_workers is 1 (serial) and ``reason`` explains the fallback.
    """
    requested = max(1, int(requested))
    worker_max = max(1, int(worker_max))
    reserved_cores = max(0, int(reserved_cores))
    reserved_ram = max(0.0, float(reserved_ram_gb))

    if requested <= 1:
        return False, 1, "LIVE_BACKTEST_WORKERS<=1 (serial by default)"
    cpus = logical_cpu_count()
    budget = cpus - reserved_cores
    if budget <= 1:
        return False, 1, (
            f"insufficient CPU: {cpus} logical CPU(s) with "
            f"{reserved_cores} reserved for the live feed"
        )
    available = available_ram_gb()
    if available >= 0.0 and available < reserved_ram:
        return False, 1, (
            f"insufficient RAM: {available:.1f} GB available < "
            f"{reserved_ram:.1f} GB reserved for the live feed"
        )
    effective = effective_worker_count(requested, worker_max, reserved_cores, cpus)
    if effective <= 1:
        return False, 1, (
            f"effective workers {effective} <= 1 after capping "
            f"(requested={requested}, max={worker_max})"
        )
    return True, effective, (
        f"admitted {effective} worker(s): requested={requested} max={worker_max} "
        f"cpu={cpus} reserved_cores={reserved_cores} avail_ram_gb={available:.1f}"
    )
