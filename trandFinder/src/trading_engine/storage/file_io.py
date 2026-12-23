"""
Robust file I/O helpers for concurrent worker threads.

On Windows, multiple threads opening the same CSV/JSON config file can hit
OS file-lock contention (``PermissionError: [Errno 13]``) when one reader
still holds the handle while another opens it. These helpers:

  * read the whole file into memory using sharing-friendly flags
    (``os.open`` + ``os.O_BINARY``), so the OS handle is released immediately
    and no lock persists while another worker opens the same path;
  * retry transient ``PermissionError`` with a configurable linear backoff;
  * provide an in-process cache so a single reader loads the file and every
    subsequent reader (e.g. optimization workers) uses the in-memory copy.

Usage:
    from trading_engine.storage.file_io import read_csv, read_json, cached_csv, preload_json
"""

import io
import json
import logging
import os
import pandas as pd
import threading
import time

_file_io_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-process file cache (shared across threads)
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cache = {}


def clear_cache() -> None:
    """Clear the in-process file cache (useful for tests / reloads)."""
    with _cache_lock:
        _cache.clear()


def _resolve_key(path) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def _retry_settings(retry_attempts=3, backoff_ms=100):
    attempts = max(int(retry_attempts), 1)
    backoff_sec = max(float(backoff_ms), 0.0) / 1000.0
    return attempts, backoff_sec


def _backoff_sleep(attempt, backoff_sec):
    time.sleep(backoff_sec * (attempt + 1))


# ---------------------------------------------------------------------------
# Low-level readers (retry on transient PermissionError)
# ---------------------------------------------------------------------------

def read_bytes(path, retry_attempts=3, backoff_ms=100) -> bytes:
    """Read an entire file as bytes, with sharing-friendly flags and retry."""
    path = _resolve_key(path)
    o_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    attempts, backoff_sec = _retry_settings(retry_attempts, backoff_ms)

    last_error = None
    for attempt in range(attempts):
        fd = None
        fh = None
        try:
            fd = os.open(path, o_flags)
            fh = os.fdopen(fd, "rb")
            fd = None  # ownership transferred to fh
            return fh.read()
        except PermissionError as exc:
            last_error = exc
            if attempt < attempts - 1:
                _file_io_log.debug("[file_io] %s locked (attempt %d/%d) - retrying",
                                   path, attempt + 1, attempts)
                _backoff_sleep(attempt, backoff_sec)
                continue
            raise
        finally:
            if fh is not None:
                fh.close()
            elif fd is not None:
                os.close(fd)

    raise last_error


def read_text(path, encoding="utf-8", retry_attempts=3, backoff_ms=100) -> str:
    return read_bytes(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms).decode(encoding)


def read_first_line(path, encoding="utf-8", retry_attempts=3, backoff_ms=100) -> str:
    """Read and strip the first line of a file (used for CSV metadata headers)."""
    data = read_bytes(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
    nl = data.find(b"\n")
    first = data if nl == -1 else data[:nl]
    return first.decode(encoding).strip()


def read_json(path, retry_attempts=3, backoff_ms=100):
    return json.loads(read_text(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms))


def read_csv(path, retry_attempts=3, backoff_ms=100, **kwargs) -> pd.DataFrame:
    """Read a CSV via an in-memory buffer so no file handle stays open."""
    data = read_bytes(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
    return pd.read_csv(io.BytesIO(data), **kwargs)


# ---------------------------------------------------------------------------
# Cached readers (single reader loads, others read from memory)
# ---------------------------------------------------------------------------

def cached_text(path, encoding="utf-8", retry_attempts=3, backoff_ms=100):
    key = _resolve_key(path)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    value = read_text(path, encoding=encoding, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
    with _cache_lock:
        _cache[key] = value
    return value


def cached_json(path, retry_attempts=3, backoff_ms=100):
    key = _resolve_key(path)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    value = read_json(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
    with _cache_lock:
        _cache[key] = value
    return value


def cached_csv(path, retry_attempts=3, backoff_ms=100, **kwargs) -> pd.DataFrame:
    key = _resolve_key(path)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    value = read_csv(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms, **kwargs)
    with _cache_lock:
        _cache[key] = value
    return value


def preload_json(path, retry_attempts=3, backoff_ms=100):
    """Load a JSON file into the cache, returning the parsed object."""
    key = _resolve_key(path)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    value = read_json(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
    with _cache_lock:
        _cache[key] = value
    return value


def preload_csv(path, retry_attempts=3, backoff_ms=100, **kwargs) -> pd.DataFrame:
    """Load a CSV file into the cache, returning the DataFrame."""
    key = _resolve_key(path)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    value = read_csv(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms, **kwargs)
    with _cache_lock:
        _cache[key] = value
    return value


# ---------------------------------------------------------------------------
# Worker config-file preloading
# ---------------------------------------------------------------------------

_WORKER_CONFIG_FILES = [
    ("json", "config/schema.json"),
    ("csv", "config/nse_holidays.csv"),
    ("json", "config/full_optimization_template.json"),
    ("json", "config/max_target_template.json"),
]


def preload_worker_config_files(retry_attempts=3, backoff_ms=100) -> int:
    """Preload known config files into the in-process cache.

    Call this once in the main process before spawning optimization workers so
    workers read from memory instead of re-opening shared config files.
    Returns the number of files successfully loaded.
    """
    loaded = 0
    for kind, path in _WORKER_CONFIG_FILES:
        if not os.path.isfile(path):
            continue
        try:
            if kind == "json":
                preload_json(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
            else:
                preload_csv(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)
            loaded += 1
        except Exception as exc:
            print(f"  [FILE-IO] Preload failed for {path}: {type(exc).__name__}: {exc}")
    return loaded
