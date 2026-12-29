"""Export policy for the live/replay sweep (75Seconds.md §4.4, P1).

Modes:

* ``full``    - current behavior (every file); the live default until the
  optionChain bridge/audit contract is signed off.
* ``summary`` - compact routine mode: heavy per-preset ``signals_<tf>.csv`` /
  ``trades_<tf>.csv`` artifacts are written only for essential presets
  (stable winner, its runners-up, and ledger-open presets needed by
  ``_resolve_carried_close``); every load-bearing artifact (comparison,
  execution state, history, open positions, latest values) is unchanged.
* ``none``    - offline/benchmark in-memory mode: per-TF signals/trades CSVs
  are not written. Forbidden in live market and option-bridge sessions.

Resolution order: env ``SWEEP_EXPORT_MODE`` > ``config.sweep_export_mode`` >
``config.replay_export_mode`` > ``"full"``.
"""

from __future__ import annotations

import logging
import os
from typing import Iterable, Optional

_policy_log = logging.getLogger(__name__)

VALID_MODES = ("full", "summary", "none")


class ExportPolicyError(ValueError):
    """Raised for an invalid or forbidden export mode."""


def _env_mode() -> str:
    raw = os.getenv("SWEEP_EXPORT_MODE", None)
    if raw is None or str(raw).strip() == "":
        raw = os.getenv("REPLAY_EXPORT_MODE", None)
    if raw is None or str(raw).strip() == "":
        return ""
    return str(raw).strip().lower()


def _is_live_session(config, live_mode: Optional[bool]) -> bool:
    if live_mode:
        return True
    if config is None:
        return False
    if bool(getattr(config, "live_feed_enabled", False)):
        return True
    if str(getattr(config, "data_source", "") or "").lower() in (
        "dhan_live_feed",
        "live_feed",
    ):
        return True
    if str(getattr(config, "execution_mode", "") or "").lower() == "live_bridge":
        return True
    if bool(getattr(config, "live_order_execution_enabled", False)):
        return True
    # Any live-feed session (even closed-market snapshot runs) is live.
    return bool(getattr(config, "live_mode", False)) and not str(
        getattr(config, "data_mode", "") or ""
    ).upper() == "HISTORICAL"


def resolve_export_mode(
    config=None, live_mode: Optional[bool] = None, default: str = "full"
) -> str:
    """Resolve and validate the effective export mode.

    Raises:
        ExportPolicyError: unknown mode, or ``none`` in a live/option-bridge
            session.
    """
    raw = _env_mode()
    if not raw:
        raw = str(getattr(config, "sweep_export_mode", "") or "").strip().lower()
    if not raw:
        raw = str(getattr(config, "replay_export_mode", "") or "").strip().lower()
    if not raw:
        raw = str(default).strip().lower()
    if raw not in VALID_MODES:
        raise ExportPolicyError(
            f"Unknown export mode {raw!r}: expected one of {list(VALID_MODES)}"
        )
    if raw == "none" and _is_live_session(config, live_mode):
        raise ExportPolicyError(
            "export mode 'none' is forbidden in live market and option-bridge "
            "sessions (execution-state publishing and bridge artifacts must "
            "never be disabled)."
        )
    return raw


class ExportPolicy:
    """Per-scan export decisions and write counters."""

    def __init__(
        self,
        mode: str = "full",
        *,
        essential_presets: Optional[Iterable[str]] = None,
        skip_essential_filter: bool = False,
    ):
        self.mode = mode
        self.essential_presets = {str(k) for k in (essential_presets or ())}
        # When True (single/gradual runs), every preset is essential.
        self.skip_essential_filter = bool(skip_essential_filter)
        self.files_written = 0
        self.bytes_written = 0

    @classmethod
    def resolve(cls, config=None, live_mode: Optional[bool] = None,
                essential_presets: Optional[Iterable[str]] = None,
                skip_essential_filter: bool = False) -> "ExportPolicy":
        return cls(
            resolve_export_mode(config, live_mode),
            essential_presets=essential_presets,
            skip_essential_filter=skip_essential_filter,
        )

    # ------------------------------------------------------------------
    # decisions
    # ------------------------------------------------------------------
    def wants_per_tf_csv(self, preset_key: Optional[str]) -> bool:
        """Whether a preset's per-TF signals/trades CSVs should be written."""
        if self.mode == "none":
            return False
        if self.mode == "summary":
            if self.skip_essential_filter:
                return True
            return str(preset_key or "") in self.essential_presets
        return True

    def record_write(self, path: str, rows: int, approx_bytes: int = 0) -> None:
        self.files_written += 1
        if approx_bytes <= 0 and rows >= 0:
            approx_bytes = max(0, rows * 64)
        self.bytes_written += int(approx_bytes)

    def report_to(self, collector) -> None:
        if collector is None:
            return
        collector.add_counter("export_files_written", self.files_written)
        collector.add_counter("export_bytes_written", self.bytes_written)
