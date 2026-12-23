"""Candle aggregation: tick-to-bar building and the finalized-bar store.

Public surface
--------------
* :class:`LiveBarBuilder` - facade: ticks -> finalized 1-minute bars.
* :class:`LiveBarStore` - facade: repository + CSV persistence adapters.
* :class:`BucketAccumulator` / :class:`VolumeDeltaTracker` - pure state
  machines behind the builder (state / strategy patterns).
* :class:`TickDedupRing` - bounded duplicate-tick detection.
* :class:`BarMemoryStore` - in-memory bar repository with the trim policy.
* :class:`BarCsvWriter` / :class:`TickCsvWriter` - persistence adapters.
"""

from trading_engine.candles.bucket import BucketAccumulator, VolumeDeltaTracker
from trading_engine.candles.builder import LiveBarBuilder
from trading_engine.candles.dedup import TickDedupRing
from trading_engine.candles.persistence import BarCsvWriter, TickCsvWriter
from trading_engine.candles.repository import BarMemoryStore
from trading_engine.candles.schema import LIVE_BAR_COLUMNS, LIVE_TICK_COLUMNS
from trading_engine.candles.store import LiveBarStore

__all__ = [
    "LiveBarBuilder",
    "LiveBarStore",
    "BucketAccumulator",
    "VolumeDeltaTracker",
    "TickDedupRing",
    "BarMemoryStore",
    "BarCsvWriter",
    "TickCsvWriter",
    "LIVE_BAR_COLUMNS",
    "LIVE_TICK_COLUMNS",
]
