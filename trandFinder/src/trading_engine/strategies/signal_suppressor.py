"""SignalSuppressor: blank signal columns for masked rows + count logging.

Every post-assembly suppression (blocklist, opening-bell, cooldown, warmup,
forming bar, partial session) clears the same set of signal columns. This
helper centralizes that clearing so the six call sites shrink to one line
each and every suppression is logged with its reason.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

_log = logging.getLogger(__name__)

# Columns zeroed on suppression: signal -> 0, text columns -> "", the rest -> NaN.
_SIGNAL_ZERO_COLS = ("signal",)
_SIGNAL_TEXT_COLS = ("pattern", "signal_reason", "entry_engine")
_SIGNAL_NAN_COLS = ("entry_price", "entry_trigger", "stop_loss", "target")


class SignalSuppressor:
    """Blank signal columns for masked rows (with a count log)."""

    @staticmethod
    def suppress(df, mask, label, clear_levels=False):
        """Clear every signal column for ``mask`` rows and log the count.

        Preserves the exact column semantics of the original inline blocks:
        ``signal`` becomes 0, text columns become "" and price/level columns
        become NaN. ``clear_levels`` additionally blanks every
        ``target_level_*`` column (the warmup/forming/partial suppressions
        do; blocklist/cooldown/opening-bell historically do not).
        """
        mask = mask.fillna(False).astype(bool)
        _n = int(mask.sum())
        if _n == 0:
            return 0

        for _col in _SIGNAL_ZERO_COLS:
            if _col in df.columns:
                df.loc[mask, _col] = 0
        for _col in _SIGNAL_TEXT_COLS:
            if _col in df.columns:
                df.loc[mask, _col] = ""
        for _col in _SIGNAL_NAN_COLS:
            if _col in df.columns:
                df.loc[mask, _col] = np.nan
        if clear_levels:
            for _col in df.columns:
                if _col.startswith("target_level_"):
                    df.loc[mask, _col] = np.nan

        _log.debug("[suppressor] %s: cleared %d signal row(s)%s",
                   label, _n, " (incl. levels)" if clear_levels else "")
        return _n
