"""Column schemas shared by the candle aggregation components.

Kept in their own module so the repository, persistence adapters and the
``LiveBarStore`` facade can all import the canonical column order without
creating import cycles.
"""

from __future__ import annotations

LIVE_BAR_COLUMNS = ["datetime", "open", "high", "low", "close"]
LIVE_TICK_COLUMNS = ["recv_ts_ist", "exchange_ts", "ltp", "packet_type"]

__all__ = ["LIVE_BAR_COLUMNS", "LIVE_TICK_COLUMNS"]
