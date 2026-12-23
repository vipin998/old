"""Engine: the live trading orchestrator (Quick-Live execution path)."""

from trading_engine.engine.live_engine import (
    STABLE_WINNER_MIN_FIRSTS,
    Application,
)

# Public alias: this build is the live engine.
LiveEngine = Application

__all__ = ["Application", "LiveEngine", "STABLE_WINNER_MIN_FIRSTS"]
