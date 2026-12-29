import logging
import os
import shutil
from datetime import datetime
from typing import Optional

_session_log = logging.getLogger(__name__)


SESSION_ID = None
SESSION_START = None
SESSION_SHORT = None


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


def write_csv_with_metadata(filepath: str, df, add_metadata: bool = True):
    _session_log.debug("[session] write_csv | %s rows=%d metadata=%s",
                       filepath, 0 if df is None else len(df), add_metadata)
    if add_metadata:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        header_line = session_csv_header() + "\n"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(header_line)
        df.to_csv(filepath, mode="a", index=False)
    else:
        df.to_csv(filepath, index=False)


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
