from src.repositories import (
    AsOfHistoricalRepository, DhanRepository, LiveFeedRepository,
)
from src.services import ParameterOptimizer
from .strategy_factory import StrategyFactory


class DependencyContainer:
    def __init__(self):
        self.strategy_factory = StrategyFactory()
        self._live_feed_repository = None
        self._replay_repository = None

    def repository(self, data_source: str, config=None, live_feed_store=None):
        src = (data_source or "dhan").lower()
        if src in ("dhan", "historical_rest", "historical"):
            return DhanRepository()
        if src in ("dhan_replay", "historical_replay", "replay"):
            if self._replay_repository is None:
                self._replay_repository = AsOfHistoricalRepository(
                    DhanRepository(), config=config
                )
            elif config is not None:
                self._replay_repository.configure(config)
            return self._replay_repository
        if src in ("dhan_live_feed", "live_feed"):
            current = self._live_feed_repository
            if current is None or (
                live_feed_store is not None and live_feed_store is not current.bar_store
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

    def parameter_optimizer(self):
        return ParameterOptimizer(self.repository("dhan"), self.strategy_factory)
