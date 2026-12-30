import errno
import hashlib
import json
import logging
import os
import random
import shutil
import time
from datetime import datetime
from typing import Optional

_session_log = logging.getLogger(__name__)


SESSION_ID = None
SESSION_START = None
SESSION_SHORT = None

# Export reliability ---------------------------------------------------------
# Transient Windows sharing/lock violations are retried with bounded,
# jittered backoff. Permanent access-control failures (WinError 5 / EACCES)
# are never retried indefinitely.
_EXPORT_RETRY_DELAYS = (0.1, 0.3, 0.9)
_TRANSIENT_WINERRORS = frozenset({32, 33})
_TRANSIENT_ERRNOS = frozenset({
    getattr(errno, "EAGAIN", 11),
    getattr(errno, "EBUSY", 16),
    getattr(errno, "ETXTBSY", 26),
})
MANIFEST_FILENAME = "export_manifest.json"


class ExportWriteError(OSError):
    """Raised when an export could not be written atomically."""

    def __init__(self, path, operation, message, *, winerror=None,
                 attempts=0, owner_task=None):
        super().__init__(message)
        self.path = path
        self.operation = operation
        self.winerror = winerror
        self.attempts = attempts
        self.owner_task = owner_task


class ExportManifestError(RuntimeError):
    """Raised/recorded when a required export is missing or mismatched."""


def _random_hex(length: int = 12) -> str:
    """Return random lowercase hex without ``uuid.uuid4``.

    Uses ``os.urandom`` directly; avoids the CPython 3.14.6 big-int bitwise
    exception seen with ``uuid.uuid4`` on this Windows host.
    """
    out = ""
    while len(out) < int(length):
        out += os.urandom(16).hex()
    return out[: int(length)]


def init_session():
    global SESSION_ID, SESSION_START, SESSION_SHORT
    if SESSION_ID is None:
        SESSION_ID = _random_hex(12)
        SESSION_START = datetime.now()
        SESSION_SHORT = SESSION_ID[:4]
    return SESSION_ID


def get_session_id() -> str:
    if SESSION_ID is None:
        init_session()
    return SESSION_ID


def get_session_short() -> str:
    if SESSION_SHORT is None:
        init_session()
    return SESSION_SHORT


def get_session_start() -> datetime:
    if SESSION_START is None:
        init_session()
    return SESSION_START


def session_csv_header() -> str:
    ts = get_session_start().strftime("%Y-%m-%dT%H:%M:%S")
    return f"# session_id: {get_session_id()}, created: {ts}"


def _winerror_of(exc) -> Optional[int]:
    value = getattr(exc, "winerror", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_transient_sharing_error(exc) -> bool:
    """True only for transient sharing/lock violations, not ACL denials."""
    if not isinstance(exc, OSError):
        return False
    we = _winerror_of(exc)
    if we is not None:
        return we in _TRANSIENT_WINERRORS
    return getattr(exc, "errno", None) in _TRANSIENT_ERRNOS


def _export_retry_delays() -> tuple:
    raw = os.getenv("EXPORT_RETRY_DELAYS_MS", "").strip()
    if raw:
        try:
            vals = tuple(
                max(0.0, float(part)) / 1000.0
                for part in raw.split(",") if part.strip()
            )
            if vals:
                return vals
        except ValueError:
            pass
    return _EXPORT_RETRY_DELAYS


def _log_export_failure(path, operation, exc, attempt, owner_task, final):
    we = _winerror_of(exc)
    msg = (
        "[export] %s %s | path=%s winerror=%s errno=%s attempt=%d owner=%s error=%s"
        % (
            "FAILED" if final else "retry",
            operation,
            path,
            we if we is not None else "-",
            getattr(exc, "errno", None),
            attempt,
            owner_task or "-",
            exc,
        )
    )
    if final:
        _session_log.error(msg)
    else:
        _session_log.warning(msg)


def _atomic_export(filepath: str, write_handle, *, operation="write",
                   owner_task=None, retry_delays=None):
    """Write via a temp file in the destination directory then os.replace.

    Preserves any previous good file on final failure. Retries transient
    Windows sharing/lock violations with bounded jittered backoff; permanent
    access-control failures fail immediately.
    """
    filepath = os.fspath(filepath)
    dest_dir = os.path.dirname(filepath) or "."
    basename = os.path.basename(filepath)
    delays = tuple(_EXPORT_RETRY_DELAYS if retry_delays is None else retry_delays)
    # Ensure owner/operation defaults are logged on every failure.
    last_exc = None
    attempts = 0
    max_attempts = 1 + len(delays)
    while attempts < max_attempts:
        attempts += 1
        tmp_path = os.path.join(
            dest_dir,
            f".{basename}.{os.getpid()}.{_random_hex(8)}.tmp",
        )
        try:
            os.makedirs(dest_dir, exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8", newline="") as handle:
                write_handle(handle)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, filepath)
            return filepath
        except OSError as exc:
            last_exc = exc
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            transient = _is_transient_sharing_error(exc)
            final = (not transient) or attempts >= max_attempts
            _log_export_failure(
                filepath, operation, exc, attempts, owner_task, final
            )
            if final:
                raise ExportWriteError(
                    filepath,
                    operation,
                    f"[export] {operation} failed for {filepath} after "
                    f"{attempts} attempt(s): {exc}",
                    winerror=_winerror_of(exc),
                    attempts=attempts,
                    owner_task=owner_task,
                ) from exc
            base_delay = delays[attempts - 1]
            # +/-25% jitter keeps thundering-herd retries apart while
            # guaranteeing a bounded wait.
            time.sleep(base_delay * random.uniform(0.75, 1.25))
        except BaseException:
            # Interrupted write (KeyboardInterrupt, non-OSError callback
            # failure): never leave a partial temp file or destination.
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
    # Unreachable, defensive.
    raise ExportWriteError(
        filepath, operation,
        f"[export] {operation} failed for {filepath}: {last_exc}",
        winerror=_winerror_of(last_exc) if last_exc else None,
        attempts=attempts, owner_task=owner_task,
    )


def write_csv_with_metadata(filepath: str, df, add_metadata: bool = True,
                            *, owner_task=None, retry_delays=None):
    _session_log.debug("[session] write_csv | %s rows=%d metadata=%s",
                       filepath, 0 if df is None else len(df), add_metadata)
    dest_dir = os.path.dirname(os.fspath(filepath)) or "."
    os.makedirs(dest_dir, exist_ok=True)
    header_line = session_csv_header() + "\n" if add_metadata else None

    def _write(handle):
        if header_line:
            handle.write(header_line)
        if df is not None:
            df.to_csv(handle, index=False)

    return _atomic_export(
        filepath, _write, operation="csv_write",
        owner_task=owner_task, retry_delays=retry_delays,
    )


def atomic_write_json(filepath: str, payload, *, owner_task=None,
                      retry_delays=None) -> str:
    """Atomically write a JSON document (temp in dest dir + os.replace)."""
    def _write(handle):
        json.dump(payload, handle, indent=2, default=str)

    return _atomic_export(
        filepath, _write, operation="json_write",
        owner_task=owner_task, retry_delays=retry_delays,
    )


def atomic_copy_file(src: str, dst: str, *, owner_task=None,
                     retry_delays=None) -> str:
    """Atomically copy a file's bytes to ``dst``.

    The destination is written to a temp file in the destination directory
    and published with os.replace, so readers only ever observe the complete
    previous or complete new file. Raises ExportWriteError on failure.
    """
    with open(src, "rb") as handle:
        data = handle.read()

    # Binary atomic writer so copied CSV bytes are not re-encoded.
    dst = os.fspath(dst)
    dest_dir = os.path.dirname(dst) or "."
    basename = os.path.basename(dst)
    delays = tuple(_EXPORT_RETRY_DELAYS if retry_delays is None else retry_delays)
    max_attempts = 1 + len(delays)
    attempts = 0
    while attempts < max_attempts:
        attempts += 1
        tmp_path = os.path.join(
            dest_dir, f".{basename}.{os.getpid()}.{_random_hex(8)}.tmp"
        )
        try:
            os.makedirs(dest_dir, exist_ok=True)
            with open(tmp_path, "wb") as handle:
                handle.write(data)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, dst)
            return dst
        except OSError as exc:
            last_exc = exc
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            transient = _is_transient_sharing_error(exc)
            final = (not transient) or attempts >= max_attempts
            _log_export_failure(dst, "copy", exc, attempts, owner_task, final)
            if final:
                raise ExportWriteError(
                    dst, "copy",
                    f"[export] copy failed for {dst} after {attempts} "
                    f"attempt(s): {exc}",
                    winerror=_winerror_of(exc), attempts=attempts,
                    owner_task=owner_task,
                ) from exc
            time.sleep(delays[attempts - 1] * random.uniform(0.75, 1.25))
        except BaseException:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
    raise ExportWriteError(
        dst, "copy", f"[export] copy failed for {dst}: {last_exc}",
        winerror=_winerror_of(last_exc) if last_exc else None,
        attempts=attempts, owner_task=owner_task,
    )


def write_sweep_manifest(base_dir: str, manifest: dict,
                         owner_task: str = "sweep") -> str:
    """Atomically publish ``sweep_manifest.json`` in ``base_dir``."""
    os.makedirs(base_dir, exist_ok=True)
    path = os.path.join(base_dir, "sweep_manifest.json")
    atomic_write_json(path, manifest, owner_task=owner_task)
    manifest["manifest_path"] = path
    return path


def read_csv_with_metadata(filepath: str) -> Optional[str]:
    """Read session_id from CSV metadata header if present. Returns session_id or None."""
    if not os.path.isfile(filepath):
        return None
    from .file_io import read_first_line
    first_line = read_first_line(filepath)
    if first_line.startswith("# session_id:"):
        for part in first_line.replace("#", "").strip().split(","):
            part = part.strip()
            if part.startswith("session_id:"):
                return part.split("session_id:")[1].strip()
    return None


# ---------------------------------------------------------------------------
# Export manifest
# ---------------------------------------------------------------------------
def compute_file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_data_rows(path: str) -> int:
    """Count data rows in a CSV (skipping metadata/comment lines)."""
    try:
        import pandas as pd

        try:
            frame = pd.read_csv(path, comment="#", dtype=str)
            return int(len(frame))
        except pd.errors.EmptyDataError:
            return 0
    except Exception:
        pass
    rows = 0
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            rows += 1
    return max(0, rows - 1)


def _build_manifest_entry(path: str, *, required: bool, expected_rows=None,
                          preset_id="", timeframe="") -> dict:
    name = os.path.basename(path)
    entry = {
        "file": name,
        "required": bool(required),
        "status": "MISSING",
        "expected_rows": expected_rows,
        "actual_rows": None,
        "sha256": None,
        "bytes": None,
        "preset_id": str(preset_id or ""),
        "timeframe": str(timeframe or ""),
    }
    if not os.path.isfile(path):
        if not required:
            entry["status"] = "NOT_GENERATED"
        return entry
    try:
        entry["actual_rows"] = int(count_csv_data_rows(path))
        entry["sha256"] = compute_file_sha256(path)
        entry["bytes"] = int(os.path.getsize(path))
        if expected_rows is not None and entry["actual_rows"] != int(expected_rows):
            entry["status"] = "MISMATCH"
        else:
            entry["status"] = "OK"
    except OSError as exc:
        entry["status"] = "FAILED"
        entry["error"] = str(exc)
    return entry


def publish_export_manifest(export_dir: str, *, scan_id="", preset_id="",
                            timeframe="", required_files=None,
                            optional_files=None, expected_rows=None,
                            file_meta=None, manifest_name=MANIFEST_FILENAME,
                            write=True) -> dict:
    """Build (and atomically publish) an export manifest.

    Required files absent or with a row-count mismatch mark the manifest
    ``FAILED`` (never ``OK``); optional missing files are explicitly recorded
    as ``NOT_GENERATED``. ``file_meta`` may map basenames to per-file
    ``preset_id``/``timeframe``/``expected_rows`` overrides (one preset
    export directory holds several timeframes). ``manifest_name`` can be set
    to None to skip writing.
    """
    os.makedirs(export_dir, exist_ok=True)
    expected_rows = dict(expected_rows or {})
    file_meta = dict(file_meta or {})
    required = list(required_files or [])
    optional = list(optional_files or [])

    def _meta_for(key, path):
        meta = dict(file_meta.get(key) or {})
        row_expected = meta.get("expected_rows", expected_rows.get(key))
        return (
            str(meta.get("preset_id", preset_id) or preset_id or ""),
            str(meta.get("timeframe", timeframe) or timeframe or ""),
            row_expected,
        )

    entries = {}
    errors = []
    for path in required:
        key = os.path.basename(str(path))
        f_preset, f_tf, f_expected = _meta_for(key, str(path))
        entry = _build_manifest_entry(
            str(path), required=True,
            expected_rows=f_expected,
            preset_id=f_preset, timeframe=f_tf,
        )
        entries[key] = entry
        if entry["status"] != "OK":
            errors.append(f"required export {key}: {entry['status']}")
    for path in optional:
        key = os.path.basename(str(path))
        if key in entries:
            continue
        f_preset, f_tf, f_expected = _meta_for(key, str(path))
        entries[key] = _build_manifest_entry(
            str(path), required=False,
            expected_rows=f_expected,
            preset_id=f_preset, timeframe=f_tf,
        )

    ok = not errors
    if not scan_id:
        try:
            scan_id = get_session_id()
        except Exception:
            scan_id = ""
    manifest = {
        "manifest_version": 1,
        "scan_id": str(scan_id or ""),
        "preset_id": str(preset_id or ""),
        "timeframe": str(timeframe or ""),
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "OK" if ok else "FAILED",
        "ok": ok,
        "files": entries,
        "errors": errors,
    }
    if write and manifest_name:
        manifest_path = os.path.join(export_dir, manifest_name)
        _atomic_export(
            manifest_path,
            lambda handle: json.dump(manifest, handle, indent=2, default=str),
            operation="manifest_write",
            owner_task=str(preset_id or "manifest"),
        )
        manifest["manifest_path"] = manifest_path
    return manifest


def verify_export_manifest(export_dir: str,
                           manifest_name: str = MANIFEST_FILENAME):
    """Re-check an export manifest against files on disk.

    Returns ``(ok, errors, manifest)``. Detects missing files, changed
    hashes, row-count mismatches and non-OK entries.
    """
    path = os.path.join(export_dir, manifest_name)
    errors = []
    if not os.path.isfile(path):
        return False, [f"manifest missing: {path}"], None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except Exception as exc:
        return False, [f"manifest unreadable: {exc}"], None
    files = manifest.get("files") or {}
    for name, entry in files.items():
        required = bool(entry.get("required", False))
        status = str(entry.get("status") or "")
        fp = os.path.join(export_dir, name)
        if status == "NOT_GENERATED":
            if os.path.exists(fp):
                errors.append(f"{name}: declared NOT_GENERATED but exists")
            continue
        if not os.path.isfile(fp):
            if required:
                errors.append(f"{name}: missing")
            continue
        if entry.get("sha256") and compute_file_sha256(fp) != entry["sha256"]:
            errors.append(f"{name}: sha256 mismatch")
        if entry.get("actual_rows") is not None:
            try:
                rows = count_csv_data_rows(fp)
                if rows != int(entry["actual_rows"]):
                    errors.append(
                        f"{name}: rows mismatch {rows} != {entry['actual_rows']}"
                    )
            except OSError as exc:
                errors.append(f"{name}: row recount failed: {exc}")
    if not manifest.get("ok", False):
        errors.extend(str(e) for e in (manifest.get("errors") or []))
        if not errors:
            errors.append("manifest status is not OK")
    return (not errors), errors, manifest


def build_output_dir(base: str = "exports",
                     session_output_mode: str = "timestamped_dir",
                     subdir: Optional[str] = None,
                     live_mode: bool = False) -> str:
    if session_output_mode == "timestamped_dir":
        ts = get_session_start().strftime("%Y-%m-%d_%H%M%S")
        prefix = "live_backtest" if live_mode else "backtest"
        dirname = f"{prefix}_{ts}_{get_session_short()}"
        path = os.path.join(base, dirname)
    else:
        path = base

    if subdir:
        path = os.path.join(path, subdir)

    return path


def archive_old_sessions(base: str = "exports",
                         session_output_mode: str = "timestamped_dir",
                         clear_non_session_dirs: bool = False):
    """Move old session dirs to archive/ on startup."""
    if session_output_mode != "timestamped_dir":
        return

    if not os.path.isdir(base):
        return

    archive_base = os.path.join(base, "archive")
    os.makedirs(archive_base, exist_ok=True)

    current_sid = get_session_short()
    for entry in os.listdir(base):
        entry_path = os.path.join(base, entry)
        if not os.path.isdir(entry_path):
            continue
        if entry == "archive":
            continue

        if ("_" + current_sid) in entry and entry.startswith("backtest_"):
            continue

        if clear_non_session_dirs:
            dest = os.path.join(archive_base, entry)
            if os.path.exists(dest):
                dest = os.path.join(archive_base, f"{entry}_{_random_hex(6)}")
            shutil.move(entry_path, dest)
            print(f"  [session] Archived old session dir: {entry} -> archive/{os.path.basename(dest)}")
        elif entry.startswith("backtest_") and "_" in entry:
            dest = os.path.join(archive_base, entry)
            if os.path.exists(dest):
                dest = os.path.join(archive_base, f"{entry}_{_random_hex(6)}")
            shutil.move(entry_path, dest)
            print(f"  [session] Archived old session dir: {entry} -> archive/{os.path.basename(dest)}")


def print_session_info(output_dir: str):
    print(f"  [session] Session ID: {get_session_id()}")
    print(f"  [session] Output directory: {output_dir}")
