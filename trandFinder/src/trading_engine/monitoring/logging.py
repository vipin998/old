"""Logging facade for the live engine.

Thin compatibility layer over the centralized system in
:mod:`trading_engine.monitoring.logging_config`. Application code should use
the standard pattern::

    import logging

    logger = logging.getLogger(__name__)

and the centralized configuration (``config/logging.yaml``) controls what is
logged where. The process-wide stdlib logger uses IST (Asia/Kolkata) timestamps
and never
logs credentials (redaction is applied by the central formatter).
"""

from __future__ import annotations

import logging

from trading_engine.monitoring.logging_config import (
    configure_logging_from_file,
    flush_logging,
    get_logging_status,
    reload_logging,
    shutdown_logging,
)

__all__ = [
    "configure_logging",
    "get_logger",
    "configure_logging_from_file",
    "reload_logging",
    "shutdown_logging",
    "flush_logging",
    "get_logging_status",
]


def configure_logging(verbose: bool = False, log_file: str | None = None) -> None:
    """Initialize centralized logging (kept for API compatibility).

    Args:
        verbose: Raise the global default level to DEBUG.
        log_file: Deprecated in favor of ``config/logging.yaml``; ignored.
    """
    del log_file  # destinations are configured in config/logging.yaml
    configure_logging_from_file(watch=True, verbose=verbose)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for a component."""
    return logging.getLogger(f"trading_engine.{name}")
