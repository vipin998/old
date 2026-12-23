"""Wall-clock provider used by the live engine.

Extracted from the original project's ``src/services/replay_clock.py`` — only
``RealClock`` is part of the live flow (``ReplayClock`` belongs to the replay
feature, which was not extracted).
"""

from __future__ import annotations

from datetime import date, datetime

from trading_engine.utils.timezone import ist_now


class RealClock:
    """Wall-clock implementation used by the live engine."""

    def now(self) -> datetime:
        return ist_now()

    def today(self) -> date:
        return self.now().date()

    def set_now(self, value) -> None:
        return None

    def advance(self, minutes: float) -> None:
        return None

    def pace_until(self, target) -> None:
        return None
