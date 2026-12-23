"""Funnel: per-sweep filter-stage survivor counts + per-bar trace masks.

One funnel instance is created per ``generate_signals`` sweep. Every filter
stage calls ``snap()``; the stage names and survivor counts drive the
``[strategy] funnel`` log line, and (in trace mode) the retained boolean
masks let a blocked candidate name the exact failing stage.
"""

from __future__ import annotations

import logging

_log = logging.getLogger(__name__)


class Funnel:
    """Survivor counts per filter stage + per-bar trace masks for one sweep."""

    def __init__(self, enabled: bool, trace_enabled: bool):
        self._stages = {"long": [], "short": []} if enabled else None
        self._masks = {} if trace_enabled else None
        _log.debug("[funnel] created | counts=%s trace_masks=%s",
                   bool(self._stages), bool(self._masks))

    @property
    def enabled(self) -> bool:
        return self._stages is not None

    def snap(self, stage, long_mask, short_mask):
        """Record survivor counts (and masks when tracing) for a stage."""
        if self._stages is not None:
            _l = int(long_mask.sum())
            _s = int(short_mask.sum())
            self._stages["long"].append((stage, _l))
            self._stages["short"].append((stage, _s))
        else:
            _l = _s = None
        if self._masks is not None:
            self._masks[stage] = (
                long_mask.fillna(False).to_numpy(dtype=bool),
                short_mask.fillna(False).to_numpy(dtype=bool),
            )
            # Per-stage log only in trace mode (the user opted into verbosity);
            # otherwise the aggregated funnel line is the compact record.
            if _log.isEnabledFor(logging.DEBUG):
                _log.debug("[funnel] stage=%-12s long=%s short=%s",
                           stage, _l if _l is not None else "-",
                           _s if _s is not None else "-")

    def line(self):
        """Human-readable funnel summary, or None when disabled."""
        if self._stages is None:
            return None
        return (
            "long: " + " ".join(f"{n}={c}" for n, c in self._stages["long"]),
            "short: " + " ".join(f"{n}={c}" for n, c in self._stages["short"]),
        )

    @property
    def trace_masks(self):
        """Per-stage positional boolean masks (trace mode only), or None."""
        return self._masks
