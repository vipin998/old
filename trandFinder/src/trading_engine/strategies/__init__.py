"""Strategies: the EMA 9/15 slope-and-pattern strategy and its factory."""

from trading_engine.strategies.ema import EMAStrategy
from trading_engine.strategies.factory import StrategyFactory

__all__ = ["EMAStrategy", "StrategyFactory"]
