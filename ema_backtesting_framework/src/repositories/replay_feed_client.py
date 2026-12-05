"""Historical replay feed for the live pipeline.

The replay feed loads one past session of 1-minute bars (REST or a preloaded
DataFrame) and exposes them progressively. A bar is only "due" after it has
closed, so the replay engine can never see the forming bar.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import replace
from datetime import date, datetime
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import pandas as pd

from src.services.ist_timezone import IST, get_special_session
from src.services.live_bar_store import LIVE_BAR_COLUMNS
from src.services.replay_clock import replay_session_bounds


def _to_ist(value) -> pd.Timestamp:
    ts = value if isinstance(value, pd.Timestamp) else pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(IST)
    return ts.tz_convert(IST)


class HistoricalReplayFeed:
    """Duck-types the live feed client for bar replay.

    Public surface intentionally mirrors :class:`LiveFeedClient` where it
    matters to the orchestrator: ``start/stop/join/running/fatal_error/status``.
    """

    def __init__(self, config, bars: Optional[pd.DataFrame] = None,
                 historical_repo=None, logger=None):
        self._config = config
        self._logger = logger
        self._provided_bars = bars
        self._historical = historical_repo
        self._bars: List[Dict] = []
        self._index = 0
        self._running = False
        self._fatal_error: Optional[str] = None
        self.feed_mode = "replay"

        raw_date = str(getattr(config, "replay_date", "") or "").strip()
        if not raw_date:
            raise ValueError("HistoricalReplayFeed requires config.replay_date")
        self.session_date = date.fromisoformat(raw_date)
        self.session_open, self.session_close = replay_session_bounds(self.session_date)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        try:
            self._load_bars()
        except Exception as exc:
            self._fatal_error = f"replay data load failed: {exc}"
            self._log(self._fatal_error)
            return
        if not self._bars and self._fatal_error is None:
            self._fatal_error = (
                f"no 1m bars available for replay date {self.session_date.isoformat()}"
            )
            self._log(self._fatal_error)
        self._running = True

    def stop(self) -> None:
        self._running = False

    def join(self, timeout: Optional[float] = 5.0) -> None:
        return None

    @property
    def running(self) -> bool:
        return self._running and self._fatal_error is None

    @property
    def fatal_error(self) -> Optional[str]:
        return self._fatal_error

    def has_more(self) -> bool:
        return self._index < len(self._bars)

    def status(self) -> Dict:
        return {
            "running": self.running,
            "fatal_error": self._fatal_error,
            "session_date": self.session_date.isoformat(),
            "total_bars": len(self._bars),
            "emitted_bars": self._index,
            "feed_mode": self.feed_mode,
        }

    # ------------------------------------------------------------------
    # bar emission
    # ------------------------------------------------------------------
    def next_due_time(self) -> Optional[datetime]:
        """Simulated time at which the next bar becomes complete."""
        if not self.has_more():
            return None
        bar = self._bars[self._index]
        bar_start = _to_ist(bar["datetime"])
        return (bar_start + pd.Timedelta(minutes=1)).to_pydatetime()

    def next_bars(self, now=None) -> List[Dict]:
        """Return all bars fully closed at ``now``."""
        now_ts = _to_ist(now) if now is not None else None
        emitted: List[Dict] = []
        while self.has_more():
            bar = self._bars[self._index]
            bar_start = _to_ist(bar["datetime"])
            if now_ts is not None and bar_start + pd.Timedelta(minutes=1) > now_ts:
                break
            emitted.append(bar)
            self._index += 1
        return emitted

    def all_bars_df(self) -> pd.DataFrame:
        """Full replay-day frame for audit/debug output."""
        if not self._bars:
            return pd.DataFrame(columns=LIVE_BAR_COLUMNS)
        return pd.DataFrame(self._bars, columns=LIVE_BAR_COLUMNS)

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def _load_bars(self) -> None:
        replay_mode = str(getattr(self._config, "replay_mode", "bars") or "bars").lower()
        if replay_mode == "ticks":
            self._load_tick_bars()
            return

        df = self._provided_bars
        if df is None:
            if self._historical is None:
                from .dhan_repository import DhanRepository
                self._historical = DhanRepository()
            df = self._historical.fetch_intraday(
                self.session_date.isoformat(),
                self.session_date.isoformat(),
                1,
                config=self._config,
            )
        if df is None or df.empty:
            self._bars = []
            return

        self._set_bars_from_df(self._normalize_bars_df(df))

    def _normalize_bars_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalise a raw bars frame (REST or persisted CSV) to IST OHLCV."""
        df = df.copy()
        if "datetime" not in df.columns:
            raise ValueError("replay data is missing the 'datetime' column")
        df["datetime"] = pd.to_datetime(df["datetime"])
        try:
            if df["datetime"].dt.tz is None:
                df["datetime"] = df["datetime"].dt.tz_localize(IST)
            else:
                df["datetime"] = df["datetime"].dt.tz_convert(IST)
        except (AttributeError, TypeError):
            df["datetime"] = df["datetime"].apply(_to_ist)

        for col in LIVE_BAR_COLUMNS:
            if col not in df.columns:
                df[col] = 1.0 if col == "volume_quality" else 0
        return df[LIVE_BAR_COLUMNS]

    # ------------------------------------------------------------------
    # tick-based replay (mirror the live feed's bar construction)
    # ------------------------------------------------------------------
    def _default_ticks_path(self) -> str:
        """Where a live-feed session persists its recorded ticks."""
        day_str = self.session_date.strftime("%Y%m%d")
        return os.path.join("exports", f"live_feed_{day_str}", f"ticks_{day_str}.csv")

    def _recorded_live_bars_path(self) -> str:
        """Where a live-feed session persists the bars it actually built."""
        day_str = self.session_date.strftime("%Y%m%d")
        return os.path.join("exports", f"live_feed_{day_str}", "bars_1m.csv")

    def _load_tick_bars(self) -> None:
        """Replay the bars the live session actually traded on.

        Preferred: the live session persisted the exact 1m bars it built
        (``bars_1m.csv``, already tick-built and REST-reconciled). When that
        file exists it is used verbatim for perfect data parity with live.

        Fallback: rebuild bars from the recorded tick feed through the same
        :class:`LiveBarBuilder` the live feed used (duplicate / out-of-order
        handling, volume deltas, bucket finalization), optionally with the
        same REST reconciliation. The rebuild is near-identical to live;
        sub-second flush timing is approximated because poll timestamps are
        not persisted.
        """
        day = self.session_date.isoformat()

        # 1) Exact path: bars the live session itself persisted.
        recorded = str(getattr(self._config, "replay_bars_file", "") or "").strip()
        if not recorded:
            recorded = self._recorded_live_bars_path()
        if recorded and os.path.isfile(recorded):
            if self._provided_bars is not None and not self._provided_bars.empty:
                df = self._provided_bars
                source = str(getattr(self._config, "replay_bars_file", "") or "provided")
            else:
                try:
                    df = pd.read_csv(recorded, comment="#")
                except Exception as exc:
                    # A corrupted/truncated bars file must not end the replay:
                    # fall back to rebuilding bars from the recorded tick feed.
                    df = None
                    self._log(
                        f"WARNING: cannot read recorded live bars {recorded}: "
                        f"{exc} - rebuilding bars from the tick feed instead"
                    )
                source = recorded
            if df is not None and not df.empty:
                try:
                    normalized = self._normalize_bars_df(df)
                except Exception as exc:
                    self._log(
                        f"WARNING: recorded live bars {source} failed to parse "
                        f"({exc}) - rebuilding bars from the tick feed instead"
                    )
                else:
                    self._log(
                        f"tick replay: using bars the live session itself built | "
                        f"source={source} | bars={len(df)}"
                    )
                    self._set_bars_from_df(normalized)
                    return

        # 2) Fallback: rebuild bars from the recorded tick feed.
        ticks_path = str(getattr(self._config, "replay_ticks_path", "") or "").strip()
        if not ticks_path:
            ticks_path = self._default_ticks_path()
        if not ticks_path or not os.path.isfile(ticks_path):
            self._fatal_error = (
                f"replay_mode=ticks has no recorded data for {day}. Expected "
                f"either the live session's bars ({self._recorded_live_bars_path()}) "
                f"or tick feed ({self._default_ticks_path()}) "
                f"(or set replay_bars_file / replay_ticks_path). Run the live "
                f"feed once for this date first, or use replay_mode=bars."
            )
            self._log(self._fatal_error)
            return

        try:
            tick_df = pd.read_csv(ticks_path, comment="#")
        except Exception as exc:
            self._fatal_error = f"cannot read ticks file {ticks_path}: {exc}"
            self._log(self._fatal_error)
            return

        required = {"exchange_ts", "ltp"}
        missing = required - set(tick_df.columns)
        if missing:
            self._fatal_error = (
                f"ticks file {ticks_path} is missing columns: {sorted(missing)}"
            )
            self._log(self._fatal_error)
            return
        if tick_df.empty:
            self._fatal_error = f"ticks file {ticks_path} contains no ticks"
            self._log(self._fatal_error)
            return

        self._log(
            f"tick replay: building 1m bars from recorded live ticks | "
            f"path={ticks_path} | ticks={len(tick_df)}"
        )

        builder_cfg = replace(
            self._config,
            live_feed_persist_ticks=False,
            live_feed_persist_bars=False,
        )
        reconcile_fn = self._tick_reconcile_fn() if self._use_tick_reconcile() else None

        tmp_dir = tempfile.mkdtemp(prefix="replay_ticks_")
        try:
            from src.services.live_bar_builder import LiveBarBuilder
            from src.services.live_bar_store import LiveBarStore

            store = LiveBarStore(tmp_dir, config=builder_cfg, logger=self._log)
            builder = LiveBarBuilder(
                builder_cfg, store, reconcile_fn=reconcile_fn, logger=self._log
            )
            for _, row in tick_df.iterrows():
                # Replicate live timing: the live driver fed a drained batch of
                # ticks to the builder and THEN flushed on wall-clock time, so
                # a tick was accepted if its minute bucket was still open when
                # it was processed. Feed first, then flush with the recorded
                # receive timestamp; ticks arriving after their minute ended
                # then fall out as out-of-order exactly like live.
                try:
                    ltp = float(row["ltp"])
                except (TypeError, ValueError):
                    continue
                if ltp != ltp:  # NaN
                    continue
                volume_cum = row.get("volume_cum", None)
                try:
                    volume_cum = float(volume_cum) if pd.notna(volume_cum) else None
                except (TypeError, ValueError):
                    volume_cum = None
                tick = SimpleNamespace(
                    ltp=ltp,
                    exchange_ts=row["exchange_ts"],
                    volume_cum=volume_cum,
                    ltq=None,
                )
                builder.on_tick(tick)
                recv_ts = row.get("recv_ts_ist", None)
                if recv_ts is None or pd.isna(recv_ts):
                    recv_ts = row["exchange_ts"]
                try:
                    builder.flush_expired(now=recv_ts)
                except Exception:
                    pass

            # Close the final forming bucket exactly like the live session's
            # flush at wall-clock close.
            try:
                last_ts = pd.Timestamp(str(tick_df["exchange_ts"].iloc[-1]))
            except Exception:
                last_ts = pd.Timestamp(
                    f"{day} {self.session_close.strftime('%H:%M')}"
                )
            if last_ts.tzinfo is None:
                last_ts = last_ts.tz_localize(IST)
            builder.flush_expired(now=last_ts + pd.Timedelta(minutes=2))

            bars_df = store.live_bars_df()
            stats = builder.stats()
            self._log(
                f"tick replay bars built | bars={len(bars_df)} | "
                f"duplicates={stats.get('duplicate_ticks', 0)} | "
                f"out_of_order={stats.get('out_of_order_ticks', 0)} | "
                f"volume_resets={stats.get('volume_resets', 0)}"
            )
            store.close()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if bars_df is None or bars_df.empty:
            self._bars = []
            return
        # Safety net: the rebuilt bars must belong to the replayed session.
        # A ticks file recorded on a different day silently builds bars that
        # all get filtered out downstream; fail loudly with the real coverage
        # instead of an empty replay.
        built = pd.to_datetime(bars_df["datetime"], errors="coerce").dropna()
        if not built.empty:
            if built.dt.tz is None:
                built = built.dt.tz_localize(IST)
            else:
                built = built.dt.tz_convert(IST)
            if not (built.dt.date == self.session_date).any():
                covered = sorted({str(d) for d in built.dt.date})
                preview = ", ".join(covered[:5]) + (
                    ", ..." if len(covered) > 5 else ""
                )
                self._fatal_error = (
                    f"recorded tick feed {ticks_path} contains no bars for "
                    f"replay date {day} (bars cover: {preview})"
                )
                self._log(self._fatal_error)
                return
        self._set_bars_from_df(bars_df)

    def _use_tick_reconcile(self) -> bool:
        if bool(getattr(self._config, "replay_skip_reconcile", False)):
            return False
        return bool(getattr(self._config, "live_feed_use_rest_reconcile", True))

    def _tick_reconcile_fn(self) -> Optional[Callable]:
        """REST reconciliation mirroring LiveFeedRepository.reconcile_bar.

        Fetches the replay day's official 1m data once and replaces any
        tick-built bar whose OHLC is within the configured tolerance, exactly
        like the live feed's finalize-time reconciliation.
        """
        cfg = self._config
        tolerance = float(
            getattr(cfg, "live_feed_reconcile_tolerance_pts", 0.05) or 0.05
        )
        day = self.session_date.isoformat()
        cache = {"df": None, "failed": False}

        def reconcile(bar, config=None):
            if cache["failed"]:
                return None
            if cache["df"] is None:
                try:
                    repo = self._historical
                    if repo is None:
                        from .dhan_repository import DhanRepository
                        repo = DhanRepository()
                    cache["df"] = repo.fetch_intraday(day, day, 1, config=cfg)
                except Exception as exc:
                    cache["failed"] = True
                    self._log(
                        f"tick replay reconciliation skipped for {day} "
                        f"(REST fetch failed: {exc})"
                    )
                    return None
            official = cache["df"]
            if official is None or official.empty:
                return None

            bar_dt = _to_ist(bar.get("datetime"))
            official_dt = pd.to_datetime(official["datetime"])
            if official_dt.dt.tz is None:
                official_dt = official_dt.dt.tz_localize(IST)
            else:
                official_dt = official_dt.dt.tz_convert(IST)
            matches = official[official_dt == bar_dt]
            if matches.empty:
                return None
            row = matches.iloc[-1]
            try:
                diffs = {
                    col: abs(float(row[col]) - float(bar[col]))
                    for col in ("open", "high", "low", "close")
                    if col in official.columns and bar.get(col) is not None
                }
            except (TypeError, ValueError):
                return None
            if not diffs or max(diffs.values()) > tolerance:
                return None
            return {
                "datetime": bar_dt,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"])
                if pd.notna(row.get("volume"))
                else float(bar.get("volume", 0.0)),
                "volume_quality": 1.0,
            }

        return reconcile

    def _set_bars_from_df(self, df: pd.DataFrame) -> None:
        """Filter a replay-day frame to the session window and store it."""
        df = df.copy()
        day = self.session_date.isoformat()
        input_rows = len(df)
        df = df[df["datetime"].dt.date.astype(str) == day]
        special = get_special_session(self.session_date)
        open_t, close_t = self.session_open, self.session_close
        if special is not None:
            open_t, close_t = special[0], special[1]
        bar_times = df["datetime"].dt.time
        df = df[(bar_times >= open_t) & (bar_times <= close_t)]

        df = (
            df.drop_duplicates(subset=["datetime"], keep="last")
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        self._bars = df.to_dict("records")
        self._index = 0
        if input_rows and not self._bars:
            self._log(
                f"WARNING: {input_rows} bars provided but none fall on replay "
                f"date {day} - the source data may belong to a different day"
            )
        self._log(
            f"replay bars loaded | date={day} | bars={len(self._bars)} "
            f"| first={self._bars[0]['datetime'] if self._bars else 'NA'} "
            f"| last={self._bars[-1]['datetime'] if self._bars else 'NA'}"
        )

    def _log(self, message: str) -> None:
        if self._logger is not None:
            try:
                self._logger(message)
                return
            except Exception:
                pass
        print(f"  [REPLAY] {message}")
