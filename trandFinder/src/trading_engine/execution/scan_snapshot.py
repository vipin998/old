"""Immutable per-scan market-data snapshot + HTF anchor preparation.

Implements 75Seconds.md §4.2 / §4.5.2: one frozen, revision-keyed snapshot
per scan shared by every preset and every gradual stage of that trigger.
The parent builds it once; parallel workers load the serialized payload once
per revision and cache it locally.

Behaviour preservation: the fetch/resample/HTF-anchor logic is ported
verbatim from ``TimeframeOptimizer.optimize`` (optimizer.py), including the
``need_1m``/``need_1h``/``need_1d`` conditions, failure warnings, resample
rules, anchor formulas and the ``htf_today`` intraday bias.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from trading_engine.models import TimeFrame
from ..utils.guards import isolate_ohlcv, mark_readonly
from ..utils.timezone import IST
from .optimizer_tf import _canonical_ist_datetime

_snapshot_log = logging.getLogger(__name__)

_SNAPSHOT_PAYLOAD_VERSION = 1


# ---------------------------------------------------------------------------
# revision
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SnapshotRevision:
    rev_id: str                 # "<mode>-<date>-<content_hash8>"
    mode: str                   # "LIVE" | "HISTORICAL"
    trading_date: str
    warmup_bars: int
    live_bars: int
    last_bar_ts: str
    content_hash: str
    created_monotonic: float = field(default_factory=time.monotonic)


def _content_hash(frames: Dict[str, pd.DataFrame]) -> str:
    digest = hashlib.md5()  # noqa: S324 (identity only)
    for name in sorted(frames):
        frame = frames.get(name)
        digest.update(name.encode("utf-8"))
        if frame is None:
            digest.update(b"none")
            continue
        digest.update(str(len(frame)).encode("utf-8"))
        for col in ("open", "high", "low", "close", "volume"):
            if col in frame.columns:
                digest.update(frame[col].to_numpy(dtype="float64").tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# MTF anchor variant key / bundle
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MtfVariantKey:
    slope_mode: str
    slope_atr_min: float
    strength_mode: str
    strength_lookback_bars: int
    anchor_1m_primary: str
    anchor_1m_secondary: str
    merge_dir: str
    parity: bool
    lag: int


def anchor_variant_key(config) -> MtfVariantKey:
    return MtfVariantKey(
        slope_mode=str(getattr(config, "mtf_slope_mode", "degrees") or "degrees"),
        slope_atr_min=float(getattr(config, "mtf_slope_atr_min", 0.10) or 0.10),
        strength_mode=str(getattr(config, "mtf_strength_mode", "global") or "global"),
        strength_lookback_bars=max(
            1, int(getattr(config, "mtf_strength_lookback_bars", 12) or 12)
        ),
        anchor_1m_primary=str(
            getattr(config, "mtf_anchor_1m_primary", "15min") or "15min"
        ),
        anchor_1m_secondary=str(
            getattr(config, "mtf_anchor_1m_secondary", "1h") or "1h"
        ),
        merge_dir=str(
            getattr(config, "mtf_merge_asof_direction", "backward") or "backward"
        ),
        parity=bool(getattr(config, "htf_backtest_live_parity", True)),
        lag=int(getattr(config, "htf_lag_bars", 1) or 0),
    )


@dataclass(frozen=True)
class HtfAnchorBundle:
    htf_by_target: Dict[str, Optional[pd.DataFrame]]
    htf_secondary: Dict[str, Optional[pd.DataFrame]]
    anchor_5m: Optional[pd.DataFrame] = None
    anchor_15m: Optional[pd.DataFrame] = None
    anchor_1h: Optional[pd.DataFrame] = None
    anchor_daily: Optional[pd.DataFrame] = None
    anchor_today: Optional[pd.DataFrame] = None


def compute_htf_trend(
    source_df: Optional[pd.DataFrame], label: str, config, logger=None
) -> Optional[pd.DataFrame]:
    """Verbatim port of ``TimeframeOptimizer._compute_trend``."""
    log = logger or _snapshot_log
    if source_df is None:
        return None
    df = source_df.copy().sort_values("datetime")
    df["ema_fast"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=26, adjust=False).mean()
    slope_mode = str(getattr(config, "mtf_slope_mode", "degrees") or "degrees")
    if slope_mode == "atr":
        _tr1 = (df["high"] - df["low"]).abs()
        _tr2 = (df["high"] - df["close"].shift(1)).abs()
        _tr3 = (df["low"] - df["close"].shift(1)).abs()
        _tr = pd.concat([_tr1, _tr2, _tr3], axis=1).max(axis=1)
        _atr_anchor = _tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0.0, np.nan)
        df["_slope"] = df["ema_fast"].diff() / _atr_anchor
        _slope_min = float(getattr(config, "mtf_slope_atr_min", 0.10) or 0.10)
        df["_trend"] = 0
        df.loc[df["_slope"] >= _slope_min, "_trend"] = 1
        df.loc[df["_slope"] <= -_slope_min, "_trend"] = -1
    else:
        df["_slope"] = np.degrees(np.arctan(df["ema_fast"].diff()))
        df["_trend"] = 0
        df.loc[df["_slope"] >= 25, "_trend"] = 1
        df.loc[df["_slope"] <= -25, "_trend"] = -1
    n_up = int((df["_trend"] == 1).sum())
    n_down = int((df["_trend"] == -1).sum())
    n_total = n_up + n_down + int((df["_trend"] == 0).sum())
    proportion = max(n_up, n_down) / n_total if n_total > 0 else 0.0
    log.debug(
        "[optimizer] MTF trend | label=%s up=%d down=%d neutral=%d "
        "strength=%.3f mode=%s",
        label, n_up, n_down, int((df["_trend"] == 0).sum()), proportion,
        slope_mode,
    )
    print(
        f"    [MTF] {label} trend: up={n_up} down={n_down} "
        f"neutral={int((df['_trend']==0).sum())} bars (strength={proportion:.0%})"
    )
    result = df[["datetime", "_trend", "_slope"]].rename(
        columns={"_trend": "htf_trend", "_slope": "htf_slope"}
    )
    strength_mode = str(getattr(config, "mtf_strength_mode", "global") or "global")
    if strength_mode == "rolling":
        _lb = max(1, int(getattr(config, "mtf_strength_lookback_bars", 12) or 12))
        _up_roll = (result["htf_trend"] == 1).rolling(_lb, min_periods=1).mean()
        _dn_roll = (result["htf_trend"] == -1).rolling(_lb, min_periods=1).mean()
        result["htf_strength"] = pd.concat([_up_roll, _dn_roll], axis=1).max(axis=1)
    else:
        result["htf_strength"] = proportion
    return result


def compute_htf_today(
    frame_1h: Optional[pd.DataFrame], config
) -> Optional[pd.DataFrame]:
    """Verbatim port of the ``htf_today`` block from optimizer.optimize."""
    if frame_1h is None:
        return None
    h1 = frame_1h.copy()
    today_str = datetime.now().date().isoformat()
    h1_today = h1[h1["datetime"].astype(str).str.startswith(today_str)]
    # Exclude the last bar (may be incomplete in live / today-only mode)
    if len(h1_today) > 1:
        h1_today = h1_today.iloc[:-1]
    if not h1_today.empty:
        bull = int((h1_today["close"] > h1_today["open"]).sum())
        bear = int((h1_today["close"] < h1_today["open"]).sum())
        bias = 1 if bull > bear else (-1 if bear > bull else 0)
        first_dt = h1_today["datetime"].iloc[0]
        total = bull + bear
        proportion = max(bull, bear) / total if total > 0 else 0.0
        htf_today = pd.DataFrame(
            {
                "datetime": [pd.Timestamp(first_dt)],
                "htf_trend": [bias],
                "htf_slope": [0.0],
                "htf_strength": [proportion],
            }
        )
        trend_label = "BULL" if bias == 1 else ("BEAR" if bias == -1 else "NEUTRAL")
        print(f"    [MTF] today bias: {trend_label}  (bull={bull} bear={bear})")
        return htf_today
    # No 1h bars for today yet - no filter
    print("    [MTF] today bias: no 1h bars yet -- no filter")
    return None


# ---------------------------------------------------------------------------
# resampling (verbatim port of TimeframeOptimizer._resample)
# ---------------------------------------------------------------------------
def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
    return (
        df.set_index("datetime")
        .resample(rule, closed="right", label="right")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        .dropna()
        .reset_index()
    )


# ---------------------------------------------------------------------------
# snapshot object
# ---------------------------------------------------------------------------
@dataclass
class MarketDataSnapshot:
    revision: SnapshotRevision
    frames: Dict[str, pd.DataFrame]
    minutes_1m: int = 0
    minutes_1h: int = 0
    minutes_1d: int = 0
    snapshot_path: Optional[str] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _anchor_cache: Dict[MtfVariantKey, HtfAnchorBundle] = field(
        default_factory=dict, repr=False
    )
    _merged_cache: Dict[Tuple, pd.DataFrame] = field(default_factory=dict, repr=False)

    # -- frame access -----------------------------------------------------
    @property
    def rev_id(self) -> str:
        return self.revision.rev_id

    def has_frame(self, tf_name: str) -> bool:
        frame = self.frames.get(tf_name)
        return frame is not None and not frame.empty

    def get_frame(self, tf_name: str, config=None) -> pd.DataFrame:
        """Fresh defensive copy of a cached frame (mutation-safe by design)."""
        frame = self.frames.get(tf_name)
        if frame is None:
            return pd.DataFrame()
        return frame.copy()

    # -- HTF anchors -------------------------------------------------------
    def _compute_anchor_bundle(self, key: MtfVariantKey, config) -> HtfAnchorBundle:
        frames = self.frames
        htf_daily = compute_htf_trend(frames.get("1d"), "1d (5-day)", config)
        htf_5m = compute_htf_trend(frames.get("5min"), "5m", config)
        htf_15m = compute_htf_trend(frames.get("15min"), "15m", config)
        htf_1h = compute_htf_trend(frames.get("1h"), "1h", config)
        htf_today = compute_htf_today(frames.get("1h"), config)

        htf_secondary = {
            "1min": htf_1h, "2min": htf_1h, "3min": htf_1h,
            "5min": htf_1h, "10min": htf_1h,
            "15min": htf_daily, "30min": htf_daily,
        }
        htf_by_target = {
            "1min": htf_15m, "2min": htf_15m, "3min": htf_15m,
            "5min": htf_15m, "10min": htf_15m,
            "15min": htf_1h, "30min": htf_1h,
            "1h": htf_today,
            "4h": htf_daily, "1d": htf_daily,
        }

        # Configurable MTF anchors for 1m-class entries (preset 32 uses
        # 5min primary / 15min secondary; defaults preserve legacy).
        _anchor_map = {
            "5min": htf_5m, "15min": htf_15m, "1h": htf_1h, "1d": htf_daily,
        }
        _prim_1m = _anchor_map.get(key.anchor_1m_primary)
        if _prim_1m is None:
            _prim_1m = htf_15m
        _sec_1m = _anchor_map.get(key.anchor_1m_secondary)
        if _sec_1m is None:
            _sec_1m = htf_1h
        for _tf_k in ("1min", "2min", "3min", "5min", "10min"):
            htf_by_target[_tf_k] = _prim_1m
            htf_secondary[_tf_k] = _sec_1m

        return HtfAnchorBundle(
            htf_by_target=htf_by_target,
            htf_secondary=htf_secondary,
            anchor_5m=htf_5m,
            anchor_15m=htf_15m,
            anchor_1h=htf_1h,
            anchor_daily=htf_daily,
            anchor_today=htf_today,
        )

    def get_anchor_bundle(self, config) -> HtfAnchorBundle:
        key = anchor_variant_key(config)
        with self._lock:
            bundle = self._anchor_cache.get(key)
        if bundle is None:
            bundle = self._compute_anchor_bundle(key, config)
            with self._lock:
                self._anchor_cache[key] = bundle
        return bundle

    # -- merged frames ------------------------------------------------------
    def get_merged_frame(self, tf_name: str, config) -> pd.DataFrame:
        """Primary+secondary anchor merge for a TF (pre-lag), cached per
        (revision, tf, anchor variant, merge direction). Callers receive a
        fresh copy; lag/forming/strategy work happens downstream."""
        bundle = self.get_anchor_bundle(config)
        anchor = bundle.htf_by_target.get(tf_name)
        merge_dir = str(
            getattr(config, "mtf_merge_asof_direction", "backward") or "backward"
        )
        cache_key = (tf_name, anchor_variant_key(config), merge_dir)
        with self._lock:
            cached = self._merged_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        data = self.get_frame(tf_name, config)
        if anchor is not None:
            data = data.sort_values("datetime").reset_index(drop=True)
            data["datetime"] = _canonical_ist_datetime(data["datetime"])
            anchor = anchor.copy()
            anchor["datetime"] = _canonical_ist_datetime(anchor["datetime"])
            data = pd.merge_asof(data, anchor, on="datetime", direction=merge_dir)
            data["htf_trend"] = data["htf_trend"].fillna(0).astype(int)
            data["htf_slope"] = data["htf_slope"].fillna(0.0)

            sec = bundle.htf_secondary.get(tf_name)
            if sec is not None:
                sec_df = sec.rename(
                    columns={
                        "htf_trend": "htf2_trend",
                        "htf_slope": "htf2_slope",
                        "htf_strength": "htf2_strength",
                    }
                )
                sec_df["datetime"] = _canonical_ist_datetime(sec_df["datetime"])
                data = pd.merge_asof(data, sec_df, on="datetime", direction=merge_dir)
                data["htf2_trend"] = data["htf2_trend"].fillna(0).astype(int)
                data["htf2_slope"] = data["htf2_slope"].fillna(0.0)
                data["htf2_strength"] = data["htf2_strength"].fillna(0.0)

        with self._lock:
            if cache_key not in self._merged_cache:
                self._merged_cache[cache_key] = data.copy()
        return data

    # -- read-only enforcement ----------------------------------------------
    def make_readonly(self) -> "MarketDataSnapshot":
        for frame in self.frames.values():
            try:
                frame.flags.writeable = False
            except (AttributeError, ValueError):
                pass
        return self

    # -- serialization -------------------------------------------------------
    def to_pickle(self, path: str) -> str:
        payload = {
            "version": _SNAPSHOT_PAYLOAD_VERSION,
            "revision": self.revision,
            "frames": {name: frame.copy() for name, frame in self.frames.items()},
            "minutes_1m": self.minutes_1m,
            "minutes_1h": self.minutes_1h,
            "minutes_1d": self.minutes_1d,
        }
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
        return path

    @classmethod
    def load_snapshot(cls, path: str) -> "MarketDataSnapshot":
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        if payload.get("version") != _SNAPSHOT_PAYLOAD_VERSION:
            raise ValueError(
                f"snapshot payload version {payload.get('version')!r} != "
                f"{_SNAPSHOT_PAYLOAD_VERSION}"
            )
        snapshot = cls(
            revision=payload["revision"],
            frames=dict(payload["frames"]),
            minutes_1m=int(payload.get("minutes_1m", 0) or 0),
            minutes_1h=int(payload.get("minutes_1h", 0) or 0),
            minutes_1d=int(payload.get("minutes_1d", 0) or 0),
            snapshot_path=path,
        )
        return snapshot.make_readonly()

    def assert_frames_equal(self, other: "MarketDataSnapshot") -> None:
        if sorted(self.frames) != sorted(other.frames):
            raise AssertionError(
                f"snapshot frames differ: {sorted(self.frames)} vs "
                f"{sorted(other.frames)}"
            )
        for name in self.frames:
            pd.testing.assert_frame_equal(
                self.frames[name], other.frames[name], check_exact=True
            )


# ---------------------------------------------------------------------------
# repository adapter (worker side)
# ---------------------------------------------------------------------------
class SnapshotRepository:
    """Duck-types the optimizer's repository reads from a frozen snapshot.

    Workers never call this (``optimize`` receives the snapshot directly);
    it exists so a worker-side optimizer can fall back to repository reads
    with exactly the snapshot's data if ever needed.
    """

    def __init__(self, snapshot: MarketDataSnapshot):
        self.snapshot = snapshot

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        frame = self.snapshot.frames.get("1min")
        if frame is None or frame.empty:
            return pd.DataFrame()
        merged = frame.copy()
        start = pd.Timestamp(from_date)
        end = pd.Timestamp(to_date) + pd.Timedelta(days=1)
        merged = merged[
            (pd.to_datetime(merged["datetime"]) >= start)
            & (pd.to_datetime(merged["datetime"]) < end)
        ].reset_index(drop=True)
        interval = int(interval)
        if interval == 1:
            return merged
        return resample_ohlcv(merged, f"{interval}min").reset_index(drop=True)

    def fetch_daily(self, from_date, to_date, config=None):
        return self.snapshot.frames.get("1d", pd.DataFrame()).copy()


# ---------------------------------------------------------------------------
# snapshot manager
# ---------------------------------------------------------------------------
class SnapshotManager:
    """Freezes one immutable snapshot per scan (parent process)."""

    def __init__(self, cache_root: Optional[str] = None, logger=None):
        self.cache_root = cache_root
        self.log = logger or _snapshot_log

    def snapshot_cache_dir(self) -> str:
        if self.cache_root:
            return self.cache_root
        # Outside exports/live_feed_* so the option bridge never sees it.
        root = os.environ.get(
            "SWEEP_SNAPSHOT_CACHE_DIR",
            os.path.join("exports", ".scan_cache", "snapshots"),
        )
        return root

    def freeze(
        self,
        repository,
        config,
        *,
        live_mode: Optional[bool] = None,
        mode: Optional[str] = None,
        perf=None,
    ) -> MarketDataSnapshot:
        """Build the scan snapshot with the same fetch semantics the
        optimizer used before the refactor."""
        timeframes = config.selected_timeframes or TimeFrame.optimizer_set()
        tf_names = {t.value for t in timeframes}
        need_1m = any(
            t in tf_names for t in ["1min", "2min", "3min", "5min", "10min", "15min", "30min"]
        )
        need_1h = any(t in tf_names for t in ["1h", "4h"]) or need_1m
        need_1d = "1d" in tf_names or need_1m

        effective_live = (
            bool(getattr(config, "live_mode", False)) if live_mode is None else bool(live_mode)
        )
        effective_mode = str(mode or getattr(config, "data_mode", "LIVE") or "LIVE").upper()
        trading_date = str(
            getattr(config, "end_date", "") or getattr(config, "start_date", "") or ""
        )

        use_repo_snapshot = (
            getattr(repository, "snapshot_base_frames", None) is not None
        )
        base_1m = base_1h = base_1d = None
        revision_meta: Dict = {}

        if perf is not None and perf.enabled:
            timer = perf.stage("snapshot_fetch")
        else:
            timer = _NullTimer()
        with timer:
            if use_repo_snapshot:
                try:
                    base_1m, base_1h, base_1d, revision_meta = repository.snapshot_base_frames(
                        str(config.start_date), str(config.end_date), config=config
                    )
                    if not need_1m:
                        base_1m = None
                    if not need_1h:
                        base_1h = None
                    if not need_1d:
                        base_1d = None
                except Exception as exc:
                    self.log.warning("[optimizer] snapshot_base_frames failed: %s", exc)
                    print(f"  WARN: Failed to freeze snapshot data: {exc}")
            else:
                def _fetch_1m():
                    try:
                        return repository.fetch_intraday(
                            config.start_date, config.end_date, 1, config=config
                        )
                    except Exception as e:
                        self.log.warning("[optimizer] fetch 1m failed: %s", e)
                        print(f"  WARN: Failed to fetch 1m data: {e}")
                        return None

                def _fetch_1h():
                    try:
                        return repository.fetch_intraday(
                            config.start_date, config.end_date, 60, config=config
                        )
                    except Exception as e:
                        self.log.warning("[optimizer] fetch 1h failed: %s", e)
                        print(f"  WARN: Failed to fetch 1h data: {e}")
                        return None

                def _fetch_1d():
                    try:
                        return repository.fetch_daily(
                            config.start_date, config.end_date, config=config
                        )
                    except Exception as e:
                        self.log.warning("[optimizer] fetch 1d failed: %s", e)
                        print(f"  WARN: Failed to fetch 1d data: {e}")
                        return None

                futures = {}
                with ThreadPoolExecutor(max_workers=3) as ex:
                    if need_1m:
                        futures["1m"] = ex.submit(_fetch_1m)
                    if need_1h:
                        futures["1h"] = ex.submit(_fetch_1h)
                    if need_1d:
                        futures["1d"] = ex.submit(_fetch_1d)

                    from ..utils.workers import safe_future_result_verbose, WorkerStatus

                    def _fetch_with_guard(future, name):
                        if future is None:
                            return None
                        result, status, err_msg = safe_future_result_verbose(
                            future, timeout=None, label=f"data-fetch-{name}"
                        )
                        if status == WorkerStatus.WORKER_ERROR:
                            self.log.warning(
                                "[optimizer] data fetch worker %s crashed: %s", name, err_msg
                            )
                            print(f"  WARN: Data fetch worker {name} crashed: {err_msg}")
                        elif status == WorkerStatus.TIMED_OUT:
                            self.log.warning(
                                "[optimizer] data fetch worker %s timed out", name
                            )
                            print(f"  WARN: Data fetch worker {name} timed out")
                        return result

                    base_1m = _fetch_with_guard(futures.get("1m"), "1m")
                    base_1h = _fetch_with_guard(futures.get("1h"), "1h")
                    base_1d = _fetch_with_guard(futures.get("1d"), "1d")

        if base_1m is None:
            need_1m = False
        if base_1h is None:
            need_1h = False
        if base_1d is None:
            need_1d = False

        if perf is not None and perf.enabled:
            timer = perf.stage("snapshot_resample")
        else:
            timer = _NullTimer()
        with timer:
            frames: Dict[str, pd.DataFrame] = {}
            if base_1m is not None:
                frames.update(
                    {
                        "1min": isolate_ohlcv(base_1m, config),
                        "2min": resample_ohlcv(base_1m, "2min"),
                        "3min": resample_ohlcv(base_1m, "3min"),
                        "5min": resample_ohlcv(base_1m, "5min"),
                        "10min": resample_ohlcv(base_1m, "10min"),
                        "15min": resample_ohlcv(base_1m, "15min"),
                        "30min": resample_ohlcv(base_1m, "30min"),
                    }
                )
            if base_1h is not None:
                frames.update(
                    {
                        "1h": isolate_ohlcv(base_1h, config),
                        "4h": resample_ohlcv(base_1h, "4h"),
                    }
                )
            if base_1d is not None:
                frames["1d"] = isolate_ohlcv(base_1d, config)
            for _tf in frames:
                mark_readonly(frames[_tf], config)

        minutes_1m = len(base_1m) if base_1m is not None else 0
        minutes_1h = (len(base_1h) * 60) if base_1h is not None else 0
        minutes_1d = (len(base_1d) * 1440) if base_1d is not None else 0

        content_hash = _content_hash(frames)
        if revision_meta:
            rev_id = (
                f"{effective_mode}-{trading_date}-{content_hash[:8]}"
            )
            warmup_bars = int(revision_meta.get("warmup_bars", 0) or 0)
            live_bars = int(revision_meta.get("live_bars", 0) or 0)
            last_bar_ts = str(revision_meta.get("last_live_bar_dt", "") or "")
        else:
            rev_id = f"{effective_mode}-{trading_date}-{content_hash[:8]}"
            warmup_bars = 0
            live_bars = 0
            last_bar_ts = ""
        revision = SnapshotRevision(
            rev_id=rev_id,
            mode=effective_mode,
            trading_date=trading_date,
            warmup_bars=warmup_bars,
            live_bars=live_bars,
            last_bar_ts=last_bar_ts,
            content_hash=content_hash,
        )
        snapshot = MarketDataSnapshot(
            revision=revision,
            frames=frames,
            minutes_1m=minutes_1m,
            minutes_1h=minutes_1h,
            minutes_1d=minutes_1d,
        )
        if perf is not None:
            perf.set_metric("data_revision", rev_id)
        return snapshot

    def publish_snapshot_file(
        self, snapshot: MarketDataSnapshot, perf=None
    ) -> str:
        """Serialize the snapshot for workers (atomic temp+replace)."""
        path = os.path.join(
            self.snapshot_cache_dir(), f"{snapshot.rev_id}.pkl"
        )
        if perf is not None and perf.enabled:
            timer = perf.stage("snapshot_serialize")
        else:
            timer = _NullTimer()
        with timer:
            snapshot.to_pickle(path)
        return path

    def cleanup_revision(self, rev_id: str) -> None:
        """Remove a serialized revision once no tasks reference it."""
        try:
            path = os.path.join(self.snapshot_cache_dir(), f"{rev_id}.pkl")
            if os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass

    @staticmethod
    def load_snapshot(path: str) -> MarketDataSnapshot:
        """Convenience passthrough to :meth:`MarketDataSnapshot.load_snapshot`."""
        return MarketDataSnapshot.load_snapshot(path)


class _NullTimer:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None
