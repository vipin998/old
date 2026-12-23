"""Dhan broker credentials loaded from environment variables or ``.env`` files.

Extracted from the original project's ``src/config/dhan_config.py`` with two
deliberate hardening changes:

1. ``.env.sample`` / ``.env.example`` are no longer auto-loaded at runtime
   (the original project read them, which is how example files end up
   carrying real credentials).
2. The ``.env`` lookup is **independent of the working directory**: files
   are searched in the current directory first, then in the project root
   (derived from the package location), so the engine works no matter where
   it is launched from.

Load order:

1. real environment variables (they always win),
2. ``.env`` / ``.env.local`` in the current working directory,
3. ``.env`` / ``.env.local`` in the project root.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

_settings_log = logging.getLogger(__name__)


def _project_root() -> Path:
    """Project root: this file lives at src/trading_engine/config/settings.py."""
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Config:
    """DhanHQ connection settings (never log these values)."""

    client_id: str
    access_token: str
    security_id: str
    exchange_segment: str
    instrument_type: str

    @staticmethod
    def _env_file_candidates() -> list[Path]:
        candidates = []
        seen = set()
        for base in (Path.cwd(), _project_root()):
            for name in (".env", ".env.local"):
                path = base / name
                key = path.resolve()
                if key not in seen:
                    seen.add(key)
                    candidates.append(path)
        return candidates

    @staticmethod
    def _load_env_files() -> None:
        for path in Config._env_file_candidates():
            if not path.is_file():
                continue
            # Log the file NAME only - never its values.
            _settings_log.debug("[settings] loading env file: %s", path.name)
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    @staticmethod
    def load() -> "Config":
        if not os.getenv("DHAN_CLIENT_ID") or not os.getenv("DHAN_ACCESS_TOKEN"):
            Config._load_env_files()
        cid = os.getenv("DHAN_CLIENT_ID")
        tok = os.getenv("DHAN_ACCESS_TOKEN")
        if not cid or not tok:
            raise RuntimeError("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return Config(
            client_id=cid,
            access_token=tok,
            security_id=os.getenv("DHAN_SECURITY_ID", "13"),
            exchange_segment=os.getenv("DHAN_EXCHANGE_SEGMENT", "IDX_I"),
            instrument_type=os.getenv("DHAN_INSTRUMENT_TYPE", "INDEX"),
        )
