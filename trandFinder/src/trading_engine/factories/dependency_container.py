"""Composition root: wires the strategy factory and repositories.

The extracted live engine only needs two repository flavours:

* ``DhanRepository`` (REST history) for indicator warm-up and daily data.
* ``LiveFeedRepository`` (REST warm-up + finalized WebSocket bars).

The original project's replay repository, parameter optimizer and trade
executor are intentionally out of scope for this build (see
``docs/ARCHITECTURE.md`` for the extraction mapping).
"""

from __future__ import annotations

import logging

from trading_engine.market_data import LiveFeedRepository
from trading_engine.strategies.factory import StrategyFactory

_container_log = logging.getLogger(__name__)


class DependencyContainer:
    """Holds the strategy factory and lazily-created repository singletons."""

    def __init__(self) -> None:
        self.strategy_factory = StrategyFactory()
        self._live_feed_repository: LiveFeedRepository | None = None

    def repository(
        self,
        data_source: str,
        config=None,
        live_feed_store=None,
    ):
        """Return the live-feed repository for ``data_source``.

        ``dhan_live_feed`` is the only source in this build; the REST
        history repository is constructed inside the live repository for
        indicator warm-up.
        """
        src = (data_source or "dhan").lower()
        if src in ("dhan_live_feed", "live_feed"):
            current = self._live_feed_repository
            if current is None or (
                live_feed_store is not None
                and live_feed_store is not current.bar_store
            ):
                self._live_feed_repository = LiveFeedRepository(
                    config=config, bar_store=live_feed_store
                )
            else:
                if config is not None:
                    current.configure(config)
                if live_feed_store is not None:
                    current.bar_store = live_feed_store
            return self._live_feed_repository
        raise ValueError(f"Unsupported data source: {data_source}")
