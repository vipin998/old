"""Duplicate-tick detection for the live feed.

Design pattern: bounded cache (deque ring + set index). Keys are remembered
in FIFO order and evicted past ``maxlen``, so duplicates are only detected
within a sliding window of recent ticks - bounded memory, O(1) lookup.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Set

_DEFAULT_MAXLEN = 2048


class TickDedupRing:
    """Answers "have I seen this tick key before?" inside a bounded window.

    ``add`` returns ``True`` for a key that was *not* seen recently (and
    remembers it) and ``False`` for a duplicate. Not thread-safe on its
    own: the owning builder serializes access under its lock.
    """

    def __init__(self, maxlen: int = _DEFAULT_MAXLEN) -> None:
        self._keys: Deque = deque(maxlen=maxlen)
        self._seen: Set = set()

    def add(self, key) -> bool:
        """Remember ``key``; ``True`` when new, ``False`` when a duplicate."""
        if key in self._seen:
            return False
        if len(self._keys) == self._keys.maxlen:
            self._seen.discard(self._keys.popleft())
        self._keys.append(key)
        self._seen.add(key)
        return True

    def __len__(self) -> int:
        return len(self._seen)
