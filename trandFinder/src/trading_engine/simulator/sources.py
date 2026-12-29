"""Historical and hybrid data-source adapters for the simulator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .calendar import IST, TIMEFRAME_MINUTES, parse_timeframe, to_ist
from .spec import DataSourceSpec

_log = logging.getLogger(__name__)

CANONICAL_COLUMNS = ("datetime", "open", "high", "low", "close", "volume")


def project_root() -> Path:
    """Return the repository's trandFinder root from this package path."""
    return Path(__file__).resolve().parents[3]


def resolve_fixture_path(fixture: str) -> Path:
    """Resolve a fixture/file name against project fixtures and cwd."""
    p = Path(fixture)
    candidates: List[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend([
            Path.cwd() / p,
            project_root() / p,
            project_root() / "tests" / "fixtures" / p,
            project_root() / "tests" / p,
        ])
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Historical fixture not found: {fixture!r} (searched {[str(c) for c in candidates]})"
    )


def _read_source_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        # Engine-exported CSVs may start with metadata lines prefixed '#'.
        return pd.read_csv(path, comment="#")
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported historical file format: {path}")


def normalize_historical_frame(
    df: pd.DataFrame,
    *,
    columns: Optional[Dict[str, str]] = None,
    label_mode: str = "as_is",
    timeframe_minutes: int = 1,
    validate_ohlc: bool = True,
    dedupe: bool = False,
) -> pd.DataFrame:
    """Normalize a source frame to canonical IST OHLCV without mutating it."""
    out = df.copy()
    if out is None or len(out.columns) == 0:
        raise ValueError("Historical source frame is empty")

    if columns:
        # ``columns`` maps canonical target -> source column name.
        for target, source_col in columns.items():
            if source_col in out.columns:
                out[target] = out[source_col]
            elif target not in out.columns:
                raise KeyError(
                    f"columns mapping expected source column {source_col!r} for {target!r}"
                )

    missing = [c for c in ("datetime", "open", "high", "low", "close") if c not in out.columns]
    if missing:
        raise ValueError(f"Historical source missing required column(s): {missing}")
    if "volume" not in out.columns:
        out["volume"] = 0.0

    dt = pd.to_datetime(out["datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(IST)
    else:
        dt = dt.dt.tz_convert(IST)
    if label_mode == "right_relabel":
        if timeframe_minutes is None or timeframe_minutes <= 0:
            raise ValueError("right_relabel requires a positive timeframe")
        dt = dt + pd.Timedelta(minutes=int(timeframe_minutes))
    elif label_mode != "as_is":
        raise ValueError(f"Unknown label_mode: {label_mode!r}")
    out["datetime"] = dt

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.sort_values("datetime", kind="mergesort")
    if dedupe:
        out = out.drop_duplicates(subset=["datetime"], keep="last")
    out = out.reset_index(drop=True)

    validation = {"rows": int(len(out)), "invalid_ohlc": 0, "nonfinite_rows": 0}
    if validate_ohlc and len(out):
        o, h, l, c = out["open"], out["high"], out["low"], out["close"]
        finite = (
            pd.notna(o) & pd.notna(h) & pd.notna(l) & pd.notna(c)
            & (o.abs() < float("inf")) & (h.abs() < float("inf"))
            & (l.abs() < float("inf")) & (c.abs() < float("inf"))
        )
        valid = (
            finite
            & (h >= pd.concat([o, c], axis=1).max(axis=1))
            & (l <= pd.concat([o, c], axis=1).min(axis=1))
            & (h >= l)
        )
        validation["invalid_ohlc"] = int((~valid).sum())
        validation["nonfinite_rows"] = int((~finite).sum())
        # Keep only JSON-friendly summaries in attrs (numpy arrays in attrs
        # break pandas resample/agg attr comparison in newer pandas versions).
        validation["invalid_ohlc_rows"] = [int(i) for i in out.index[~valid].tolist()]
    out.attrs["source_validation"] = validation
    out.attrs["source_label_mode"] = label_mode
    return out


def _apply_date_slice(
    df: pd.DataFrame,
    start: Any = None,
    end: Any = None,
    sessions: Optional[List[str]] = None,
) -> pd.DataFrame:
    if df.empty or not (start or end or sessions):
        return df
    mask = pd.Series(True, index=df.index)
    dts = pd.to_datetime(df["datetime"])
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert(IST)
    dates = dts.dt.date

    def _is_date_only(value: Any) -> bool:
        text = str(value).strip()
        return len(text) <= 10 and ("-" in text or "/" in text)

    if start:
        if _is_date_only(start):
            mask &= dates >= pd.Timestamp(start).date()
        else:
            mask &= dts >= to_ist(start)
    if end:
        if _is_date_only(end):
            mask &= dates <= pd.Timestamp(end).date()
        else:
            mask &= dts <= to_ist(end)
    if sessions:
        wanted = {str(pd.Timestamp(s).date()) for s in sessions}
        mask &= dates.astype(str).isin(wanted)
    return df.loc[mask].reset_index(drop=True)


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    frame = df.set_index("datetime")
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    out = (
        frame.resample(rule, closed="right", label="right")
        .agg(agg)
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return out


class HistoricalSource:
    """Load real historical OHLCV candles from a fixture/file/DataFrame."""

    def __init__(self, source: DataSourceSpec, *, timeframe: str = "1min"):
        self.source = source
        self.timeframe = timeframe
        self.timeframe_minutes = parse_timeframe(timeframe)

    def load(self) -> pd.DataFrame:
        src = self.source
        if src.frame is not None:
            raw = src.frame.copy()
        else:
            if src.path:
                p = resolve_fixture_path(src.path)
            elif src.fixture:
                p = resolve_fixture_path(src.fixture)
            else:
                raise ValueError("Historical source requires path, fixture or frame")
            raw = _read_source_file(p)
        df = normalize_historical_frame(
            raw,
            columns=src.columns,
            label_mode=src.label_mode,
            timeframe_minutes=self.timeframe_minutes,
            validate_ohlc=src.validate_ohlc,
            dedupe=src.dedupe,
        )
        df = _apply_date_slice(df, src.start, src.end, src.sessions)
        if src.resample:
            rule = src.resample if not str(src.resample).isdigit() else f"{src.resample}min"
            df = _resample_ohlcv(df, str(rule))
        if src.max_rows is not None:
            df = df.head(int(src.max_rows)).reset_index(drop=True)
        return df


class HybridSource(HistoricalSource):
    """Historical source with optional synthetic tail (and runner overlays)."""

    def load(self) -> pd.DataFrame:
        base = super().load()
        tail_cfg = self.source.synthetic_tail
        if tail_cfg:
            from .generator import build_synthetic_tail  # avoid cycle

            tail = build_synthetic_tail(
                tail_cfg,
                base=base,
                seed=int(tail_cfg.get("seed", 17)),
                timeframe=self.timeframe,
            )
            if isinstance(tail, pd.DataFrame) and not tail.empty:
                base = pd.concat([base, tail], ignore_index=True)
                if base["datetime"].duplicated().any():
                    _log.warning(
                        "[simulator] hybrid tail overlaps historical timestamps; keeping rows in order"
                    )
                base = base.sort_values("datetime", kind="mergesort").reset_index(drop=True)
        return base


class ReplayHistoricalSource(HistoricalSource):
    """Adapter for replay/recorded bar CSVs (kept for tick/replay work)."""

    def __init__(self, source: DataSourceSpec, *, timeframe: str = "1min"):
        if source.mode == "synthetic":
            source = DataSourceSpec(**{**source.__dict__, "mode": "historical"})
        super().__init__(source, timeframe=timeframe)


def load_source_frame(source: DataSourceSpec, *, timeframe: str = "1min") -> pd.DataFrame:
    """Load a DataSourceSpec using the appropriate source adapter."""
    mode = (source.mode or "synthetic").strip().lower()
    if mode == "historical":
        return HistoricalSource(source, timeframe=timeframe).load()
    if mode == "hybrid":
        return HybridSource(source, timeframe=timeframe).load()
    if mode == "synthetic":
        return pd.DataFrame(columns=list(CANONICAL_COLUMNS))
    if mode == "replay":
        return ReplayHistoricalSource(source, timeframe=timeframe).load()
    raise ValueError(f"Unknown source mode: {source.mode!r}")
