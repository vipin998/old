"""Incremental 1/2/3/5-minute candles + provisional forming exposure.

The finalized 1-minute stream is produced once by ``LiveBarBuilder`` (shared
by LIVE and HISTORICAL replay). This module incrementally folds those bars
into higher timeframes with the exact same resampling convention as
``LiveFeedRepository._resample`` (``closed="right", label="right"``):

* every finalized higher-TF bar is emitted once, when the next bar moves into
  a new bucket,
* ``preview(forming_1m)`` exposes a provisional (never committed) view that
  includes the currently forming 1-minute bar - early-entry may use it,
  confirmed-entry MUST only use finalized bars,
* ``seed(warmup_df)`` folds warm-up bars so readiness counts continue across
  the warm-up/live boundary.

No CSV contract or store schema is changed; these bars are consumed in memory
by the shared strategy/early-entry runtime.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from trading_engine.utils.timezone import IST

OHLCV_KEYS = ("open", "high", "low", "close", "volume")


def _parse_timeframes(raw) -> Tuple[int, ...]:
    if raw is None:
        return (1, 2, 3, 5)
    if isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        parts = str(raw).replace("min", "").split(",")
    out = []
    for part in parts:
        try:
            value = int(float(str(part).strip()))
        except (TypeError, ValueError):
            continue
        if value > 0 and value not in out:
            out.append(value)
    return tuple(sorted(out)) or (1, 2, 3, 5)


def _to_ist_ts(value) -> pd.Timestamp:
    ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
    if ts.tz is None:
        return ts.tz_localize(IST)
    return ts.tz_convert(IST)


def bucket_label(ts: pd.Timestamp, minutes: int) -> pd.Timestamp:
    """Right-closed/right-labelled bucket exactly like pandas resample."""
    minutes = int(minutes)
    ts = _to_ist_ts(ts)
    if minutes <= 1:
        return ts.floor("1min")
    anchor = ts.normalize()
    elapsed = ts - anchor
    total_ns = elapsed.value
    freq_ns = minutes * 60 * 1_000_000_000
    if total_ns % freq_ns == 0:
        # closed='right': an exact boundary belongs to the bucket ENDING here.
        return ts
    floored = (total_ns // freq_ns) * freq_ns
    return anchor + pd.Timedelta(int(floored + freq_ns), unit="ns")


def _new_bar(label: pd.Timestamp, row: dict) -> dict:
    return {
        "datetime": label,
        "open": float(row["open"]),
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "volume": float(row.get("volume", 0.0) or 0.0),
        "volume_quality": float(row.get("volume_quality", 1.0) or 1.0),
        "bars": 1,
    }


def _fold(acc: dict, row: dict) -> None:
    acc["high"] = max(float(acc["high"]), float(row["high"]))
    acc["low"] = min(float(acc["low"]), float(row["low"]))
    acc["close"] = float(row["close"])
    acc["volume"] = float(acc["volume"]) + float(row.get("volume", 0.0) or 0.0)
    acc["volume_quality"] = min(
        float(acc.get("volume_quality", 1.0)),
        float(row.get("volume_quality", 1.0) or 1.0),
    )
    acc["bars"] = int(acc.get("bars", 1)) + 1


@dataclass
class TfUpdate:
    finalized: List[dict] = field(default_factory=list)
    provisional: Dict[int, dict] = field(default_factory=dict)
    closed_buckets: List[Tuple[int, pd.Timestamp]] = field(default_factory=list)


class _TfAccumulator:
    def __init__(self, minutes: int):
        self.minutes = int(minutes)
        self.immediate = self.minutes <= 1
        self.current: Optional[dict] = None
        self.current_label: Optional[pd.Timestamp] = None
        self.last_source_ts: Optional[pd.Timestamp] = None
        self.finalized: List[dict] = []

    def clone(self) -> "_TfAccumulator":
        other = _TfAccumulator(self.minutes)
        other.current = dict(self.current) if self.current else None
        other.current_label = self.current_label
        other.last_source_ts = self.last_source_ts
        other.finalized = list(self.finalized)
        return other

    def ingest(self, row: dict) -> Optional[dict]:
        """Fold one 1m bar. Returns the bucket finalized by this ingest."""
        ts = _to_ist_ts(row["datetime"])
        label = bucket_label(ts, self.minutes)
        if self.last_source_ts is not None and ts <= self.last_source_ts:
            # Duplicate or out-of-order 1m bar: never fold/emit twice.
            return None
        if self.immediate:
            if self.finalized and label <= self.finalized[-1]["datetime"]:
                return None
            bar = _new_bar(label, row)
            self.finalized.append(bar)
            self.last_source_ts = ts
            return bar
        if self.finalized and label <= self.finalized[-1]["datetime"]:
            return None
        if self.current_label is not None and label < self.current_label:
            return None
        closed = None
        if self.current_label is None:
            self.current_label = label
            self.current = _new_bar(label, row)
        elif label == self.current_label:
            _fold(self.current, row)
        else:
            closed = self.current
            self.finalized.append(closed)
            self.current_label = label
            self.current = _new_bar(label, row)
        self.last_source_ts = ts
        # closed='right': a source bar timestamped at the bucket's right edge
        # completes the bucket (no later bar can map into it), so emit now
        # instead of waiting for the first bar of the next bucket. This keeps
        # incremental emissions in lockstep with pandas resample(closed='right').
        if self.current is not None and ts == self.current_label:
            closed = self.current
            self.finalized.append(closed)
            self.current = None
            self.current_label = None
        return dict(closed) if closed is not None else None

    def preview(self, forming: Optional[dict]) -> Optional[dict]:
        if self.immediate:
            if forming is None:
                return None
            label = bucket_label(_to_ist_ts(forming["datetime"]), 1)
            if self.finalized and label <= self.finalized[-1]["datetime"]:
                return None
            out = _new_bar(label, forming)
            out["provisional"] = True
            return out
        if self.current is None and forming is None:
            return None
        if forming is None:
            out = dict(self.current)
            out["datetime"] = self.current_label
            out["provisional"] = True
            return out
        ts = _to_ist_ts(forming["datetime"])
        label = bucket_label(ts, self.minutes)
        if self.finalized and label <= self.finalized[-1]["datetime"]:
            return None
        if self.current_label is not None and label < self.current_label:
            return None
        if self.current is not None and label == self.current_label:
            out = dict(self.current)
            _fold(out, forming)
        else:
            out = _new_bar(label, forming)
        out["provisional"] = True
        return out


class MultiTimeframeAggregator:
    """Incremental multi-timeframe aggregation with confirmation separation."""

    def __init__(self, timeframes: Iterable[int] = (1, 2, 3, 5)):
        self.timeframes = _parse_timeframes(list(timeframes))
        self._lock = threading.RLock()
        self._acc: Dict[int, _TfAccumulator] = {
            tf: _TfAccumulator(tf) for tf in self.timeframes
        }
        self.bars_ingested = 0
        self.seeded_bars = 0
        self.finalized_counts: Dict[int, int] = {tf: 0 for tf in self.timeframes}

    def seed(self, warmup_df: Optional[pd.DataFrame]) -> int:
        """Fold warm-up 1m bars without emitting them as new live signals."""
        if warmup_df is None or getattr(warmup_df, "empty", True):
            return 0
        if "datetime" not in warmup_df.columns:
            return 0
        count = 0
        with self._lock:
            for row in warmup_df.to_dict(orient="records"):
                try:
                    self._ingest(row, count_ingested=False)
                    count += 1
                except Exception:
                    continue
            self.seeded_bars += count
        return count

    def _ingest(self, row: dict, *, count_ingested: bool = True) -> TfUpdate:
        update = TfUpdate()
        ts = _to_ist_ts(row["datetime"])
        for tf, acc in self._acc.items():
            before = len(acc.finalized)
            closed = acc.ingest({**row, "datetime": ts})
            if closed is not None:
                closed = dict(closed)
                closed["timeframe"] = f"{tf}min"
                update.finalized.append(closed)
                update.closed_buckets.append((tf, closed["datetime"]))
                if count_ingested:
                    # Warm-up seeding folds history but must not look like
                    # freshly emitted live bars in the emitted counters.
                    self.finalized_counts[tf] = self.finalized_counts.get(tf, 0) + 1
            _ = before
        if count_ingested:
            self.bars_ingested += 1
        return update

    def update(self, bar_1m: dict) -> TfUpdate:
        """Ingest one finalized 1-minute bar and return newly finalized TF bars."""
        if not bar_1m:
            return TfUpdate()
        with self._lock:
            return self._ingest(bar_1m, count_ingested=True)

    def update_many(self, bars: Iterable[dict]) -> TfUpdate:
        merged = TfUpdate()
        for bar in bars or []:
            upd = self.update(bar)
            merged.finalized.extend(upd.finalized)
            merged.closed_buckets.extend(upd.closed_buckets)
        merged.provisional = self.preview()
        return merged

    def preview(self, forming_1m: Optional[dict] = None) -> Dict[int, dict]:
        """Return provisional bars per timeframe, including forming 1m state."""
        with self._lock:
            out: Dict[int, dict] = {}
            for tf, acc in self._acc.items():
                bar = acc.preview(forming_1m)
                if bar is not None:
                    bar = dict(bar)
                    bar["timeframe"] = f"{tf}min"
                    out[tf] = bar
            return out

    def finalized_bars(self, tf: int) -> List[dict]:
        with self._lock:
            acc = self._acc.get(int(tf))
            return [dict(b) for b in acc.finalized] if acc is not None else []

    def current_forming(self, tf: int) -> Optional[dict]:
        with self._lock:
            acc = self._acc.get(int(tf))
            if acc is None or acc.current is None:
                return None
            return dict(acc.current)

    def all_seeded_bars(self, tf: int) -> List[dict]:
        """Finalized + currently open historical bucket (used for warm-up seed)."""
        with self._lock:
            acc = self._acc.get(int(tf))
            if acc is None:
                return []
            bars = [dict(b) for b in acc.finalized]
            if acc.current is not None:
                bars.append(dict(acc.current))
            return bars

    def readiness(self, min_bars: int = 30) -> Dict[str, dict]:
        """Return per-TF finalized/forming counts + warmup readiness.

        Readiness for the confirmed path counts ONLY completed buckets. The
        currently forming bucket is reported for provisional early-entry but
        never satisfies the confirmed-candle warm-up gate.
        """
        min_bars = max(1, int(min_bars or 30))
        with self._lock:
            out = {}
            for tf, acc in self._acc.items():
                finalized = len(acc.finalized)
                forming = 1 if acc.current is not None else 0
                out[f"{tf}min"] = {
                    "finalized": finalized,
                    "forming": forming,
                    "closed_total": finalized,
                    "total_with_forming": finalized + forming,
                    "seeded": self.seeded_bars > 0,
                    "ready": finalized >= min_bars,
                    "min_bars": min_bars,
                }
            return out

    def snapshot(self, tf: int) -> pd.DataFrame:
        rows = self.finalized_bars(tf)
        if not rows:
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
        return pd.DataFrame(rows)
