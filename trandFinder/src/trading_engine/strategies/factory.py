"""StrategyFactory: creates strategy instances by name."""

from __future__ import annotations

import logging

from trading_engine.strategies.ema import EMAStrategy

_log = logging.getLogger(__name__)


class StrategyFactory:
    def create(self, strategy_type: str):
        _type = (strategy_type or "EMA").upper()
        _log.debug("[factory] create strategy | type=%s", _type)
        if _type == "EMA":
            strategy = EMAStrategy()
            _log.debug("[factory] created EMAStrategy")
            return strategy
        _log.error("[factory] unsupported strategy requested: %s", strategy_type)
        raise ValueError(f"Unsupported strategy: {strategy_type}")
