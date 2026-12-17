"""Repository that serves warm-up REST history plus finalized live 1m bars."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Dict, Optional

import pandas as pd

from src.services.ist_timezone import (
    IST, SESSION_CLOSE, get_special_session, is_trading_day, ist_now, ist_today,
    parse_session_time,
)
from src.services.live_bar_store import LiveBarStore, LIVE_BAR_COLUMNS
from .dhan_repository import DhanRepository, NonRetryableDhanError

_ENV_FIELDS = {
    "live_feed_mode": ("LIVE_FEED_MODE", str),
    "live_feed_warmup_days": ("LIVE_FEED_WARMUP_DAYS", int),
    "live_feed_open_max_age_minutes": ("LIVE_FEED_OPEN_MAX_AGE_MINUTES", int),
    "live_feed_feed_mode": ("LIVE_FEED_FEED_MODE", str),
    "live_feed_trigger_tf": ("LIVE_FEED_TRIGGER_TF", str),
    "live_feed_recompute_on": ("LIVE_FEED_RECOMPUTE_ON", str),
    "live_feed_recompute_interval_sec": ("LIVE_FEED_RECOMPUTE_INTERVAL_SEC", int),
    "live_feed_run_until": ("LIVE_FEED_RUN_UNTIL", str),
    "live_feed_reconnect_max_attempts": ("LIVE_FEED_RECONNECT_MAX", int),
    "live_feed_reconnect_backoff_sec": ("LIVE_FEED_RECONNECT_BACKOFF_SEC", float),
    "live_feed_reconnect_backoff_max_sec": ("LIVE_FEED_RECONNECT_BACKOFF_MAX_SEC", float),
    "live_feed_stale_tick_timeout_sec": ("LIVE_FEED_STALE_TIMEOUT_SEC", int),
    "live_feed_persist_ticks": ("LIVE_FEED_PERSIST_TICKS", bool),
    "live_feed_persist_bars": ("LIVE_FEED_PERSIST_BARS", bool),
    "live_feed_use_rest_reconcile": ("LIVE_FEED_USE_REST_RECONCILE", bool),
    "live_feed_reconcile_tolerance_pts": ("LIVE_FEED_RECONCILE_TOLERANCE_PTS", float),
    "live_feed_max_memory_bars": ("LIVE_FEED_MAX_MEMORY_BARS", int),
    "replay_enabled": ("REPLAY_ENABLED", bool),
    "replay_date": ("REPLAY_DATE", str),
    "replay_mode": ("REPLAY_MODE", str),
    "replay_speed": ("REPLAY_SPEED", float),
    "replay_step_minutes": ("REPLAY_STEP_MINUTES", int),
    "replay_start_time": ("REPLAY_START_TIME", str),
    "replay_end_time": ("REPLAY_END_TIME", str),
    "replay_force_paper": ("REPLAY_FORCE_PAPER", bool),
    "replay_ticks_path": ("REPLAY_TICKS_PATH", str),
    "replay_skip_reconcile": ("REPLAY_SKIP_RECONCILE", bool),
}


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def apply_live_feed_env_overrides(config):
    """Apply documented LIVE_FEED_* environment overrides to a config."""
    try:
        from src.config import Config
        Config._load_env_files()
    except Exception:
        pass

    updates = {}
    for field, (env_name, caster) in _ENV_FIELDS.items():
        raw = os.getenv(env_name)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            value = _as_bool(raw) if caster is bool else caster(str(raw).strip())
            updates[field] = value
        except (TypeError, ValueError):
            print(f"  [LIVE-FEED] Ignoring invalid {env_name}={raw!r}")
    return replace(config, **updates) if updates else config


class LiveFeedRepository:
    """Duck-types the DhanRepository data methods used by TimeframeOptimizer."""

    def __init__(self, historical_repo=None, bar_store=None, config=None,
                 session_dir=None, logger=None):
        self._historical = historical_repo if historical_repo is not None else DhanRepository()
        self._config = config
        self._logger = logger
        self._lock = threading.RLock()
        self._warmup_lock = threading.Lock()
        self._warmup_done = False
        self._warmup_df = pd.DataFrame(columns=LIVE_BAR_COLUMNS)

        # Session-scoped memo for historical daily REST data. The historical
        # daily window is immutable for the lifetime of a session/replay, but
        # fetch_daily() is called once per preset per scan. DhanRepository only
        # caches single-day requests, so without this memo every preset
        # re-issues the same multi-day REST call (a ~29x network storm per
        # scan in run-all-presets mode).
        self._hist_daily_cache: Dict[tuple, pd.DataFrame] = {}

        if bar_store is None:
            session_dir = session_dir or os.path.join(
                "exports", f"live_feed_{ist_today().strftime('%Y%m%d')}"
            )
            bar_store = LiveBarStore(session_dir, config=config, logger=logger)
        self.bar_store = bar_store

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def configure(self, config) -> None:
        with self._lock:
            self._config = config

    def warm_up(self, config=None, persist: bool = True) -> pd.DataFrame:
        """Fetch 1m REST history up to the latest available minute."""
        cfg = config or self._config
        if cfg is None:
            raise ValueError("LiveFeedRepository requires a BacktestConfig for warm-up")

        with self._warmup_lock:
            with self._lock:
                if self._warmup_done:
                    return self._warmup_df.copy()
            return self._warm_up_locked(cfg, persist)

    def seed_warmup(self, df: pd.DataFrame, persist: bool = True) -> pd.DataFrame:
        """Seed the warm-up frame from an already-loaded DataFrame.

        Used by file-backed replay so the repository does not re-fetch the
        warm-up window (which can differ from the original live session).
        """
        if df is None:
            df = pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        df = df.copy()
        for col in LIVE_BAR_COLUMNS:
            if col not in df.columns:
                df[col] = 1.0 if col == "volume_quality" else 0
        df = df[LIVE_BAR_COLUMNS].reset_index(drop=True)
        with self._warmup_lock:
            with self._lock:
                self._warmup_df = df
                self._warmup_done = True
                self.bar_store.set_warmup_bars(df, persist=persist)
        return df.copy()

    def _warm_up_locked(self, cfg, persist: bool) -> pd.DataFrame:
        start_date = str(getattr(cfg, "start_date", ist_today().isoformat()))
        end_date = str(getattr(cfg, "end_date", ist_today().isoformat()))
        replay_date = self._replay_date(cfg)
        today = replay_date or ist_today()
        if replay_date is not None:
            # Never warm up with the replay day itself: that would leak the
            # entire session into the indicator warm-up.
            end_date = min(end_date, (replay_date - timedelta(days=1)).isoformat())
        if end_date > today.isoformat():
            end_date = today.isoformat()

        warm = None
        if start_date <= end_date:
            try:
                warm = self._historical.fetch_intraday(start_date, end_date, 1, config=cfg)
            except NonRetryableDhanError as exc:
                if bool(getattr(cfg, "replay_enabled", False)):
                    raise
                self._log(f"warm-up fetch failed ({start_date} -> {end_date}): {exc}")
            except Exception as exc:
                self._log(f"warm-up fetch failed ({start_date} -> {end_date}): {exc}")

        if warm is None or warm.empty:
            # Recent/today-only REST data can be unavailable before open (or a
            # wide multi-day request can fail). Fall back to the most recent
            # completed trading session -- a single small request that is much
            # more likely to succeed than repeating the failing range.
            holidays_path = getattr(cfg, "nse_holidays_path", None)
            fallback_end_date = today - timedelta(days=1)
            try:
                earliest = date.fromisoformat(start_date)
            except (TypeError, ValueError):
                earliest = fallback_end_date
            while (fallback_end_date >= earliest
                   and not is_trading_day(fallback_end_date, holidays_path)):
                fallback_end_date -= timedelta(days=1)
            if fallback_end_date >= earliest:
                fallback_end = fallback_end_date.isoformat()
                try:
                    warm = self._historical.fetch_intraday(
                        fallback_end, fallback_end, 1, config=cfg
                    )
                except NonRetryableDhanError as exc:
                    if bool(getattr(cfg, "replay_enabled", False)):
                        raise
                    self._log(f"warm-up fallback failed ({fallback_end}): {exc}")
                except Exception as exc:
                    self._log(f"warm-up fallback failed ({fallback_end}): {exc}")

        if warm is None:
            warm = pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        else:
            warm = warm.copy()
            if "volume_quality" not in warm.columns:
                warm["volume_quality"] = 1.0
            warm = warm[[c for c in LIVE_BAR_COLUMNS if c in warm.columns]]
            for col in LIVE_BAR_COLUMNS:
                if col not in warm.columns:
                    warm[col] = 1.0 if col == "volume_quality" else 0
            warm = warm[LIVE_BAR_COLUMNS].sort_values("datetime").reset_index(drop=True)

        with self._lock:
            self._warmup_df = warm
            self._warmup_done = True
            self.bar_store.set_warmup_bars(warm, persist=persist)

        if not warm.empty:
            self._log(
                f"warm-up: {len(warm)} bar(s) {warm['datetime'].iloc[0]} -> "
                f"{warm['datetime'].iloc[-1]}"
            )
        else:
            self._log("warm-up: no historical 1m bars available")
        return warm.copy()

    # ------------------------------------------------------------------
    # repository API used by TimeframeOptimizer
    # ------------------------------------------------------------------
    def fetch_intraday(self, from_date: str, to_date: str, interval: int,
                       config=None) -> pd.DataFrame:
        cfg = config or self._config
        if cfg is not None:
            self.warm_up(cfg)
        merged = self._merged_1m_df(cfg)
        if merged.empty:
            return merged

        start = pd.Timestamp(from_date).tz_localize(IST)
        end = pd.Timestamp(to_date).tz_localize(IST) + pd.Timedelta(days=1)
        merged = merged[(merged["datetime"] >= start) & (merged["datetime"] < end)]

        as_of = self._as_of(cfg)
        if as_of is not None:
            # Only bars that are fully closed at the simulated time are visible.
            merged = merged[
                merged["datetime"] + pd.Timedelta(minutes=1) <= as_of
            ]
        merged = merged.reset_index(drop=True)

        interval = int(interval)
        if interval == 1:
            return merged
        resampled = self._resample(merged, f"{interval}min")
        if as_of is not None and not resampled.empty:
            # A right-labelled higher-timeframe bucket can be labelled in the
            # future while still incomplete; do not expose it during replay.
            # It only completes one minute after its label (final 1m component).
            resampled = resampled[
                resampled["datetime"] + pd.Timedelta(minutes=1) <= as_of
            ]
        return resampled.reset_index(drop=True)

    def fetch_daily(self, from_date: str, to_date: str, config=None) -> pd.DataFrame:
        cfg = config or self._config
        today = self._replay_date(cfg) or ist_today()
        include_today = self._daily_includes_today(to_date, cfg)

        fetch_end = to_date
        if str(to_date) >= today.isoformat():
            fetch_end = (today - timedelta(days=1)).isoformat()

        frames = []
        if str(from_date) <= str(fetch_end):
            hist = self._cached_hist_daily(str(from_date), str(fetch_end), cfg)
            if hist is not None and not hist.empty:
                frames.append(hist)

        if include_today and str(to_date) >= today.isoformat():
            # Dhan's daily endpoint cannot return the current session (its
            # to_date is non-inclusive and future dates are rejected), so build
            # today's daily bar from the finalized 1m bars instead.
            today_bar = self._daily_from_live_1m(today)
            if today_bar is not None and not today_bar.empty:
                frames.append(today_bar)

        if not frames:
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
        return pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["datetime"], keep="last"
        ).sort_values("datetime").reset_index(drop=True)

    def _cached_hist_daily(self, from_date: str, fetch_end: str, cfg) -> Optional[pd.DataFrame]:
        """Fetch the historical daily frame once per (from, to) window.

        The REST history window is immutable during a session/replay, but
        fetch_daily() is invoked once per preset per scan. Both successful
        results AND successful-but-empty responses are cached (an empty
        window stays empty for the whole session); only exceptions are not
        cached so a later call can retry.
        """
        key = (str(from_date), str(fetch_end))
        with self._lock:
            cached = self._hist_daily_cache.get(key)
        if cached is not None:
            return cached
        try:
            hist = self._historical.fetch_daily(from_date, fetch_end, config=cfg)
        except Exception as exc:
            self._log(f"daily fetch failed ({from_date} -> {fetch_end}): {exc}")
            return None
        hist = hist if hist is not None else pd.DataFrame()
        with self._lock:
            self._hist_daily_cache[key] = hist
        self._log(
            f"daily history fetched | {from_date} -> {fetch_end} "
            f"| bars={len(hist) if not hist.empty else 0}"
        )
        return hist

    def fetch_data(self, config):
        end_date = config.end_date
        tf = config.timeframe.value
        if tf == "1d":
            return self.fetch_daily(config.start_date, end_date, config=config)
        if tf == "1h":
            return self.fetch_intraday(config.start_date, end_date, 60, config=config)
        if tf == "4h":
            base = self.fetch_intraday(config.start_date, end_date, 60, config=config)
            resampled = self._resample(base, "4h")
            as_of = self._as_of(config)
            if as_of is not None and not resampled.empty:
                # Right-labelled 4h bucket completes one minute after its label.
                resampled = resampled[
                    resampled["datetime"] + pd.Timedelta(minutes=1) <= as_of
                ]
            return resampled.reset_index(drop=True)
        if tf.endswith("min"):
            mins = int(tf.replace("min", ""))
            if mins == 1:
                return self.fetch_intraday(config.start_date, end_date, 1, config=config)
            base = self.fetch_intraday(config.start_date, end_date, 1, config=config)
            resampled = self._resample(base, f"{mins}min")
            as_of = self._as_of(config)
            if as_of is not None and not resampled.empty:
                # Right-labelled bucket completes one minute after its label.
                resampled = resampled[
                    resampled["datetime"] + pd.Timedelta(minutes=1) <= as_of
                ]
            return resampled.reset_index(drop=True)
        raise ValueError(f"Unsupported timeframe: {tf}")

    # ------------------------------------------------------------------
    # reconciliation
    # ------------------------------------------------------------------
    def reconcile_bar(self, bar, config=None):
        cfg = config or self._config
        if cfg is None or not bool(getattr(cfg, "live_feed_use_rest_reconcile", True)):
            return None
        if bool(getattr(cfg, "replay_skip_reconcile", False)) and bool(
            getattr(cfg, "replay_enabled", False)
        ):
            return None

        bar_dt = pd.Timestamp(bar.get("datetime"))
        date_str = bar_dt.date().isoformat()
        official = self._fetch_rest_minute(date_str, cfg)
        if official is None or official.empty:
            return None

        matches = official[official["datetime"] == bar_dt]
        if matches.empty:
            self._log(f"reconciliation skipped for {bar_dt} (row not available yet)")
            return None

        row = matches.iloc[-1]
        tolerance = float(getattr(cfg, "live_feed_reconcile_tolerance_pts", 0.05) or 0.05)
        diffs = {
            col: abs(float(row[col]) - float(bar[col]))
            for col in ("open", "high", "low", "close")
            if col in official.columns and bar.get(col) is not None
        }
        max_diff = max(diffs.values()) if diffs else 0.0
        if max_diff > tolerance:
            self._log(
                f"reconciliation mismatch at {bar_dt}: max diff {max_diff:.4f} > "
                f"tolerance {tolerance:.4f}; keeping tick-built bar"
            )
            return None

        return {
            "datetime": bar_dt,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]) if pd.notna(row.get("volume")) else float(bar.get("volume", 0.0)),
            "volume_quality": 1.0,
        }

    def _fetch_rest_minute(self, date_str: str, cfg):
        retries = int(getattr(cfg, "live_feed_rest_reconcile_retries", 2) or 0)
        # Negative max-age forces RepositoryCache.get() to treat every entry as
        # stale (0.0 is falsy and would fall back to the 5-minute default).
        fresh_cfg = replace(cfg, cache_max_age_minutes=-1.0)
        last_error = None
        for attempt in range(retries + 1):
            try:
                df = self._historical.fetch_intraday(date_str, date_str, 1, config=fresh_cfg)
                if df is not None and not df.empty:
                    return df
            except Exception as exc:
                last_error = exc
            if attempt < retries:
                time.sleep(min(0.5 * (attempt + 1), 2.0))
        suffix = f": {last_error}" if last_error is not None else ""
        self._log(f"reconciliation skipped for {date_str}{suffix}")
        return None

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _merged_1m_df(self, cfg=None) -> pd.DataFrame:
        df = self.bar_store.bars_1m_df(include_warmup=True)
        if df.empty:
            return pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        # Warm-up REST bars are first; keep them for overlapping finalized
        # minutes (better OHLCV fidelity than tick-built bars). Dedup must run
        # before any further reordering and on a stable order so the warm-up
        # row always wins the keep="first" tie.
        df = df.sort_values("datetime", kind="mergesort").drop_duplicates(
            subset=["datetime"], keep="first"
        )
        as_of = self._as_of(cfg or self._config)
        if as_of is not None:
            df = df[df["datetime"] + pd.Timedelta(minutes=1) <= as_of]
        return df.sort_values("datetime", kind="mergesort").reset_index(drop=True)

    def _daily_includes_today(self, to_date: str, cfg) -> bool:
        today = self._replay_date(cfg) or ist_today()
        if str(to_date) < today.isoformat():
            return False
        if not is_trading_day(today, getattr(cfg, "nse_holidays_path", None) if cfg else None):
            return True
        close_t = SESSION_CLOSE
        if cfg is not None:
            close_t = parse_session_time(getattr(cfg, "session_close_time", "15:30"), "15:30")
        session = get_special_session(today)
        if session is not None:
            close_t = session[1]
        now = self._as_of(cfg) or ist_now()
        return now.date() >= today and now.time() >= close_t

    # ------------------------------------------------------------------
    # replay helpers
    # ------------------------------------------------------------------
    def _replay_date(self, cfg) -> Optional[date]:
        if cfg is None or not bool(getattr(cfg, "replay_enabled", False)):
            return None
        raw = str(getattr(cfg, "replay_date", "") or "").strip()
        if not raw:
            return None
        try:
            return date.fromisoformat(raw)
        except (TypeError, ValueError):
            return None

    def _as_of(self, cfg) -> Optional[datetime]:
        if cfg is None or not bool(getattr(cfg, "replay_enabled", False)):
            return None
        value = getattr(cfg, "replay_now", None)
        if value is None:
            return None
        ts = value if isinstance(value, datetime) else pd.Timestamp(value).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        return ts.astimezone(IST)

    def _daily_from_live_1m(self, today) -> Optional[pd.DataFrame]:
        merged = self._merged_1m_df()
        if merged.empty:
            return None
        dates = merged["datetime"].dt.tz_convert(IST).dt.date
        rows = merged[dates == today]
        if rows.empty:
            return None
        bar = {
            "datetime": pd.Timestamp(today).tz_localize(IST),
            "open": float(rows["open"].iloc[0]),
            "high": float(rows["high"].max()),
            "low": float(rows["low"].min()),
            "close": float(rows["close"].iloc[-1]),
            "volume": float(rows["volume"].sum()),
        }
        return pd.DataFrame([bar])

    def _resample(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        if df is None or df.empty:
            return df if df is not None else pd.DataFrame()
        if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df = df.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
        return (
            df.set_index("datetime")
            .resample(rule, closed="right", label="right")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )

    def _log(self, message: str) -> None:
        if self._logger is not None:
            try:
                self._logger(message)
                return
            except Exception:
                pass
        print(f"  [LIVE-FEED] {message}")
