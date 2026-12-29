"""Deterministic synthetic candle generator + fault injections."""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .calendar import (
    IST,
    parse_timeframe,
    resolve_row_index,
    session_labels,
    to_ist,
)
from .features import FeaturePack, rows_to_frame, set_cell
from .spec import (
    DataSourceSpec,
    InjectionSpec,
    ScenarioSpec,
    SegmentSpec,
    SessionSpec,
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_injected_value(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("nan", "none", "null"):
            return float("nan")
        if text in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if text in ("-inf", "-infinity"):
            return float("-inf")
        if text in ("true", "false"):
            return text == "true"
    return value


def _row_from_path(
    open_: float,
    close: float,
    *,
    high: Optional[float] = None,
    low: Optional[float] = None,
    volume: float = 1000.0,
    wick_up: float = 0.0,
    wick_dn: float = 0.0,
) -> Dict[str, float]:
    o = float(open_)
    c = float(close)
    hi = float(high) if high is not None else max(o, c) + abs(float(wick_up))
    lo = float(low) if low is not None else min(o, c) - abs(float(wick_dn))
    # Enforce geometry for generated bars (injections are applied later).
    hi = max(hi, o, c)
    lo = min(lo, o, c)
    if hi < lo:
        hi, lo = lo, hi
    return {"open": o, "high": hi, "low": lo, "close": c, "volume": float(volume)}


class CandleGenerator:
    """Build deterministic OHLCV bars (or a feature table) from a spec."""

    def __init__(self, spec: ScenarioSpec, *, initial_price: float = 100.0):
        self.spec = spec
        self.initial_price = float(initial_price)
        self.rng = np.random.default_rng(int(spec.seed))

    # ------------------------------------------------------------------ labels
    def labels(self) -> List[pd.Timestamp]:
        sessions = list(self.spec.sessions)
        if not sessions:
            start = self.spec.source.start if self.spec.source else None
            date_text = None
            if start:
                try:
                    date_text = str(pd.Timestamp(start).date())
                except Exception:
                    date_text = None
            sessions = [SessionSpec(date=date_text or "2026-01-05")]
        out: List[pd.Timestamp] = []
        for sess in sessions:
            out.extend(session_labels(sess, self.spec.timeframe))
        return out

    # ------------------------------------------------------------- segment math
    def _segment_rows(
        self,
        seg: SegmentSpec,
        labels: Sequence[pd.Timestamp],
        cursor: int,
        last_close: float,
    ) -> List[Dict[str, Any]]:
        remaining = len(labels) - cursor
        if remaining <= 0:
            return []
        kind = (seg.kind or "linear").strip().lower()
        p = dict(seg.params or {})
        requested = seg.bars
        if requested is not None:
            requested = int(requested)
            if requested < 0:
                raise ValueError(f"Segment bars must be >= 0, got {requested}")
        n = remaining if requested is None else min(requested, remaining)
        if kind in ("explicit_bars", "explicit", "bars"):
            values = p.get("values", p.get("explicit_bars", p.get("bars_data")))
            if values is None:
                raise ValueError("explicit_bars segment requires 'values' list")
            rows = []
            for item in values:
                if isinstance(item, Mapping):
                    row = {
                        "open": float(item["open"]),
                        "high": float(item["high"]),
                        "low": float(item["low"]),
                        "close": float(item["close"]),
                        "volume": float(item.get("volume", 1000.0)),
                    }
                    for k, v in item.items():
                        if k not in row:
                            row[k] = v
                    rows.append(row)
                else:
                    vals = list(item)
                    if len(vals) < 4:
                        raise ValueError(f"Explicit bar tuple needs OHLC: {item!r}")
                    row = {
                        "open": float(vals[0]),
                        "high": float(vals[1]),
                        "low": float(vals[2]),
                        "close": float(vals[3]),
                        "volume": float(vals[4]) if len(vals) > 4 else 1000.0,
                    }
                    rows.append(row)
            if len(rows) > remaining:
                raise ValueError(
                    f"explicit_bars at cursor {cursor} has {len(rows)} rows but only {remaining} labels remain"
                )
            if requested is not None and len(rows) != requested:
                if len(rows) < requested:
                    last = rows[-1]["close"] if rows else last_close
                    while len(rows) < min(requested, remaining):
                        rows.append(_row_from_path(last, last, wick_up=0.05, wick_dn=0.05))
                else:
                    rows = rows[:requested]
            return rows

        if kind == "pattern_snippet":
            return self._pattern_snippet_rows(p, labels, cursor, remaining, last_close)

        n = min(n, remaining)
        if n <= 0:
            return []
        rows, _ = self._path_rows(kind, p, n, last_close)
        return rows

    def _pattern_snippet_rows(
        self,
        p: Dict[str, Any],
        labels: Sequence[pd.Timestamp],
        cursor: int,
        remaining: int,
        last_close: float,
    ) -> List[Dict[str, Any]]:
        kind = str(p.get("kind", p.get("pattern", "pin_bull"))).strip().lower()
        base = _as_float(p.get("price"), last_close if last_close > 0 else self.initial_price)
        body = abs(_as_float(p.get("size", p.get("body", 1.0)), 1.0)) or 1.0
        volume = _as_float(p.get("volume", 1000.0), 1000.0)

        if kind in ("pin_bull", "bullish_pin", "bull_pin"):
            o, c = base, base + body
            hi = c + 0.2 * body
            lo = o - 5.0 * body
            return [_row_from_path(o, c, high=hi, low=lo, volume=volume)]
        if kind in ("pin_bear", "bearish_pin", "bear_pin"):
            o, c = base, base - body
            hi = o + 5.0 * body
            lo = c - 0.2 * body
            return [_row_from_path(o, c, high=hi, low=lo, volume=volume)]
        if kind in ("doji", "doji_bar"):
            return [_row_from_path(base, base, high=base + 0.5 * body, low=base - 0.5 * body, volume=volume)]
        if kind in ("big_body_bull", "bullish_big_body", "bull_big_body"):
            # Two small context bars + one large body so rolling avg includes current.
            small = max(0.05, body * 0.1)
            out = []
            px = base
            for _ in range(2):
                o, c = px, px + small
                out.append(_row_from_path(o, c, high=c + 0.05 * small, low=o - 0.05 * small, volume=volume))
                px = c
            o, c = px, px + body
            out.append(_row_from_path(o, c, high=c + 0.1 * body, low=o - 0.1 * body, volume=volume))
            if len(out) > remaining:
                raise ValueError(
                    f"pattern_snippet {kind} needs 3 rows but only {remaining} remain"
                )
            return out
        if kind in ("big_body_bear", "bearish_big_body", "bear_big_body"):
            small = max(0.05, body * 0.1)
            out = []
            px = base
            for _ in range(2):
                o, c = px, px - small
                out.append(_row_from_path(o, c, high=o + 0.05 * small, low=c - 0.05 * small, volume=volume))
                px = c
            o, c = px, px - body
            out.append(_row_from_path(o, c, high=o + 0.1 * body, low=c - 0.1 * body, volume=volume))
            if len(out) > remaining:
                raise ValueError(
                    f"pattern_snippet {kind} needs 3 rows but only {remaining} remain"
                )
            return out
        if kind in ("engulf_bull", "bullish_engulfing", "bull_engulfing"):
            prev_body = abs(_as_float(p.get("prev_body", 1.0), 1.0)) or 1.0
            if remaining < 2:
                raise ValueError(
                    "pattern_snippet engulf_bull needs 2 rows (previous bearish + current bull)"
                )
            px = base + prev_body
            prev = _row_from_path(
                px, base,
                high=px + 0.2 * prev_body,
                low=base - 0.2 * prev_body,
                volume=volume,
            )
            cur_open = base - 0.1 * prev_body
            cur_close = base + 1.5 * prev_body
            cur = _row_from_path(
                cur_open, cur_close,
                high=cur_close + 0.2 * prev_body,
                low=cur_open - 0.2 * prev_body,
                volume=volume,
            )
            return [prev, cur]
        if kind in ("engulf_bear", "bearish_engulfing", "bear_engulfing"):
            prev_body = abs(_as_float(p.get("prev_body", 1.0), 1.0)) or 1.0
            if remaining < 2:
                raise ValueError(
                    "pattern_snippet engulf_bear needs 2 rows (previous bullish + current bear)"
                )
            px = base - prev_body
            prev = _row_from_path(
                px, base,
                high=base + 0.2 * prev_body,
                low=px - 0.2 * prev_body,
                volume=volume,
            )
            cur_open = base + 0.1 * prev_body
            cur_close = base - 1.5 * prev_body
            cur = _row_from_path(
                cur_open, cur_close,
                high=cur_open + 0.2 * prev_body,
                low=cur_close - 0.2 * prev_body,
                volume=volume,
            )
            return [prev, cur]
        raise ValueError(f"Unknown pattern_snippet kind: {kind!r}")

    def _path_rows(
        self,
        kind: str,
        p: Dict[str, Any],
        n: int,
        last_close: float,
    ) -> Tuple[List[Dict[str, Any]], float]:
        base = _as_float(
            p.get("start_price"),
            last_close if last_close > 0 else self.initial_price,
        )
        volume_base = _as_float(p.get("volume", 1000.0), 1000.0)
        volume_jitter = _as_float(p.get("volume_jitter", 0.0), 0.0)
        rows: List[Dict[str, Any]] = []
        closes: List[float] = []
        opens: List[float] = []

        if kind in ("flat", "noise_free_flat"):
            px = base
            for _ in range(n):
                o = c = px
                rows.append(
                    _row_from_path(
                        o, c,
                        high=o + 1e-6,
                        low=c - 1e-6,
                        volume=volume_base,
                    )
                )
            return rows, px

        if kind in ("mean_revert", "range"):
            center = _as_float(p.get("center", base), base)
            band = abs(_as_float(p.get("band", max(0.5, base * 0.002)), 1.0)) or 0.5
            noise = abs(_as_float(p.get("volatility", 0.0), 0.0))
            period = max(2, int(_as_float(p.get("period", max(4, n)), n)))
            prev = base
            for i in range(n):
                angle = 2.0 * math.pi * (i / period)
                c = center + band * math.sin(angle)
                if noise:
                    c += float(self.rng.normal(0.0, noise))
                o = prev
                wick = max(abs(c - o) * 0.2, band * 0.05)
                rows.append(
                    _row_from_path(
                        o, c,
                        high=max(o, c) + wick,
                        low=min(o, c) - wick,
                        volume=volume_base
                        + (float(self.rng.normal(0.0, abs(volume_jitter))) if volume_jitter else 0.0),
                    )
                )
                prev = c
            return rows, prev

        if kind in ("pullback", "v_shape"):
            depth = _as_float(p.get("depth", 0.02), 0.02)
            if abs(depth) <= 1.0:
                depth_pts = base * depth
            else:
                depth_pts = depth
            down_n = max(1, n // 2)
            up_n = n - down_n
            closes = []
            for i in range(n):
                if i < down_n:
                    frac = (i + 1) / max(1, down_n)
                    closes.append(base - depth_pts * frac)
                else:
                    frac = (i - down_n + 1) / max(1, up_n)
                    closes.append(base - depth_pts + depth_pts * frac)
            prev = base
            noise = abs(_as_float(p.get("volatility", 0.0), 0.0))
            for c in closes:
                if noise:
                    c = c + float(self.rng.normal(0.0, noise))
                o = prev
                wick = max(abs(c - o) * 0.15, base * 0.0005)
                rows.append(
                    _row_from_path(
                        o, c,
                        high=max(o, c) + wick,
                        low=min(o, c) - wick,
                        volume=volume_base,
                    )
                )
                prev = c
            return rows, prev

        if kind in ("vol_spike", "volatility_spike"):
            mult = abs(_as_float(p.get("atr_mult", p.get("multiplier", 3.0)), 3.0))
            drift = _as_float(p.get("slope", p.get("drift", 0.0)), 0.0)
            prev = base
            for i in range(n):
                amp = max(base * 0.002, 0.1) * mult
                step = drift + float(self.rng.normal(0.0, amp))
                o = prev
                c = max(0.01, prev + step)
                wick_hi = amp * (0.6 + 0.4 * abs(float(self.rng.normal())))
                wick_lo = amp * (0.6 + 0.4 * abs(float(self.rng.normal())))
                rows.append(
                    _row_from_path(
                        o, c,
                        high=max(o, c) + wick_hi,
                        low=max(0.01, min(o, c) - wick_lo),
                        volume=volume_base * (1.0 + 0.2 * mult),
                    )
                )
                prev = c
            return rows, prev

        if kind in ("gap", "gap_open"):
            pct = _as_float(p.get("percent", p.get("gap_pct", 0.01)), 0.01)
            points = p.get("points")
            drift = _as_float(p.get("slope", p.get("drift", 0.0)), 0.0)
            vol = abs(_as_float(p.get("volatility", 0.0), 0.0))
            gap = float(points) if points is not None else base * pct
            prev = base
            for i in range(n):
                if i == 0:
                    o = prev + gap
                else:
                    o = prev
                c = max(0.01, o + drift + (float(self.rng.normal(0.0, vol)) if vol else 0.0))
                wick = max(abs(c - o) * 0.2, abs(gap) * 0.05, base * 0.0002)
                rows.append(
                    _row_from_path(
                        o, c,
                        high=max(o, c) + wick,
                        low=min(o, c) - wick,
                        volume=volume_base,
                    )
                )
                prev = c
            return rows, prev

        # Default: linear trend (also handles random_walk with slope=0).
        slope = _as_float(p.get("slope", p.get("drift", 0.0)), 0.0)
        vol = abs(_as_float(p.get("volatility", 0.0), 0.0))
        wick_scale = abs(_as_float(p.get("wick", 0.0), 0.0))
        prev = base
        for _ in range(n):
            o = prev
            noise = float(self.rng.normal(0.0, vol)) if vol > 0 else 0.0
            c = max(0.01, o + slope + noise)
            wick = wick_scale
            if wick <= 0:
                wick = max(abs(c - o) * 0.15, vol * 0.3, base * 0.0002)
            rows.append(
                _row_from_path(
                    o, c,
                    high=max(o, c) + wick,
                    low=max(0.01, min(o, c) - wick),
                    volume=volume_base
                    + (float(self.rng.normal(0.0, abs(volume_jitter))) if volume_jitter else 0.0),
                )
            )
            prev = c
        return rows, prev

    # --------------------------------------------------------------- generation
    def generate(self) -> pd.DataFrame:
        spec = self.spec
        if spec.rows:
            return rows_to_frame(spec.rows)

        labels = self.labels()
        if not labels:
            raise ValueError(f"Scenario {spec.id}: generated no session labels")
        total = len(labels)
        if not spec.segments:
            spec_segments = [SegmentSpec(kind="linear", params={"slope": 0.0})]
        else:
            spec_segments = list(spec.segments)

        rows: List[Dict[str, Any]] = []
        last_close = float(self.initial_price)
        cursor = 0
        for seg in spec_segments:
            seg_rows = self._segment_rows(seg, labels, cursor, last_close)
            if not seg_rows:
                continue
            if len(rows) + len(seg_rows) > total:
                raise ValueError(
                    f"Scenario {spec.id}: segments produce more than {total} bars"
                )
            rows.extend(seg_rows)
            cursor = len(rows)
            last_close = float(seg_rows[-1]["close"])
        # Pad remaining bars with a flat continuation.
        if len(rows) < total:
            px = last_close if last_close > 0 else self.initial_price
            while len(rows) < total:
                rows.append(_row_from_path(px, px, high=px + 0.01, low=px - 0.01))
        df = pd.DataFrame(rows)
        # Extra columns supplied by explicit bars / rows.
        df.insert(0, "datetime", labels[: len(df)])
        base_cols = ["datetime", "open", "high", "low", "close", "volume"]
        for c in base_cols:
            if c not in df.columns:
                df[c] = 0.0 if c == "volume" else np.nan
        rest = [c for c in df.columns if c not in base_cols]
        df = df[base_cols + rest]
        return df.reset_index(drop=True)


# ------------------------------------------------------------------ injections


def _resolve_injection_row(df: pd.DataFrame, params: Mapping[str, Any]) -> Any:
    loc = {
        k: params.get(k)
        for k in ("at", "at_label", "at_time")
        if params.get(k) is not None
    }
    if not loc:
        raise ValueError(f"Injection requires at/at_label/at_time: {dict(params)!r}")
    return resolve_row_index(df, **loc)


def apply_injections(
    df: pd.DataFrame,
    injections: Iterable[InjectionSpec],
) -> pd.DataFrame:
    """Apply deliberate faults/overrides to a copy of ``df``."""
    out = df.copy()
    attrs = dict(df.attrs)
    for inj in injections or []:
        kind = (inj.kind or "").strip().lower()
        p = dict(inj.params or {})
        if kind in ("drop_column",):
            col = p.get("column")
            if not col:
                raise ValueError("drop_column requires column")
            out = out.drop(columns=[col], errors="ignore")
            continue
        if kind in ("set_column", "add_column"):
            col = p.get("column")
            if not col:
                raise ValueError("set_column requires column")
            val = p.get("value", p.get("values"))
            if isinstance(val, (list, tuple)) and len(val) != len(out):
                raise ValueError(
                    f"set_column {col!r}: length {len(val)} != rows {len(out)}"
                )
            out[col] = [_parse_injected_value(v) for v in val] if isinstance(val, (list, tuple)) else _parse_injected_value(val)
            continue
        if kind in ("set_columns", "feature_columns"):
            values = p.get("values", p.get("columns", {}))
            if not isinstance(values, dict):
                raise ValueError("set_columns requires a 'values' mapping")
            if any(k in p for k in ("at", "at_label", "at_time")):
                idx = _resolve_injection_row(out, p)
                for col, val in values.items():
                    set_cell(out, idx, col, _parse_injected_value(val))
            else:
                FeaturePack.apply(out, values)
            continue
        if kind == "drop_bar":
            idx = _resolve_injection_row(out, p)
            out = out.drop(index=idx).reset_index(drop=True)
            continue
        if kind == "duplicate_timestamp":
            idx = _resolve_injection_row(out, p)
            try:
                loc = out.index.get_loc(idx)
            except Exception:
                loc = int(idx)
            if loc <= 0:
                raise ValueError("duplicate_timestamp requires a row after row 0")
            prev_dt = out.iloc[loc - 1]["datetime"]
            out.at[idx, "datetime"] = prev_dt
            continue

        idx = _resolve_injection_row(out, p)

        if kind == "invalid_ohlc":
            variant = str(
                p.get("variant", p.get("kind", "high_below_close"))
            ).strip().lower()
            row = out.loc[idx]
            o = _as_float(row.get("open"), 100.0)
            c = _as_float(row.get("close"), o)
            h = _as_float(row.get("high"), max(o, c) + 0.5)
            l = _as_float(row.get("low"), min(o, c) - 0.5)
            delta = max(0.25 * max(abs(c - o), 0.1), 0.05)
            if variant in ("high_below_close", "high_below_max", "high_lt_close"):
                set_cell(out, idx, "high", max(o, c) - delta)
            elif variant in ("low_above_min", "low_gt_open", "low_above_low"):
                set_cell(out, idx, "low", min(o, c) + delta)
            elif variant in ("high_below_low", "high_lt_low"):
                set_cell(out, idx, "high", l - delta)
            elif variant in ("nonfinite", "nan"):
                col = p.get("column", "close")
                set_cell(out, idx, col, _parse_injected_value(p.get("value", "nan")))
            else:
                raise ValueError(f"Unknown invalid_ohlc variant: {variant!r}")
            continue

        if kind == "nonfinite":
            col = p.get("column")
            if not col:
                raise ValueError("nonfinite injection requires column")
            set_cell(out, idx, col, _parse_injected_value(p.get("value", "nan")))
            continue

        if kind in ("zero_atr",):
            set_cell(out, idx, "atr", 0.0)
            continue

        if kind in ("negative_atr",):
            val = abs(_as_float(p.get("value", 1.0), 1.0))
            set_cell(out, idx, "atr", -val)
            continue

        if kind in ("nan_ema_fast",):
            col = p.get("column", "ema_fast")
            set_cell(out, idx, col, float("nan"))
            continue

        if kind in ("feature_column", "inject_feature", "set_cell"):
            col = p.get("column")
            if not col:
                raise ValueError("feature_column requires column")
            val = _parse_injected_value(p.get("value"))
            set_cell(out, idx, col, val)
            continue

        if kind in ("set_row", "override_row"):
            values = p.get("values", p.get("columns"))
            if not isinstance(values, dict):
                raise ValueError("set_row requires values mapping")
            for col, val in values.items():
                set_cell(out, idx, col, _parse_injected_value(val))
            continue

        if kind in ("invalid_atr",):
            set_cell(out, idx, "atr", _parse_injected_value(p.get("value", "nan")))
            continue

        raise ValueError(f"Unknown injection kind: {inj.kind!r}")

    out.attrs.update(attrs)
    return out.reset_index(drop=True)


# ------------------------------------------------------------- frame building


def build_synthetic_tail(
    tail_cfg: Mapping[str, Any],
    *,
    base: Optional[pd.DataFrame] = None,
    seed: int = 17,
    timeframe: Optional[str] = None,
) -> pd.DataFrame:
    """Build a synthetic tail config for HybridSource."""
    cfg = dict(tail_cfg or {})
    tf = cfg.get("timeframe") or timeframe or "1min"
    sessions_cfg = cfg.get("sessions")
    sessions: List[SessionSpec] = []
    if isinstance(sessions_cfg, int):
        n_sessions = max(1, int(sessions_cfg))
        start_date = None
        if base is not None and len(base):
            try:
                last_d = pd.Timestamp(base["datetime"].iloc[-1]).date()
                start_date = last_d + timedelta(days=1)
                while start_date.weekday() >= 5:
                    start_date += timedelta(days=1)
            except Exception:
                start_date = None
        if start_date is None:
            start_date = pd.Timestamp("2026-01-06").date()
        bars = cfg.get("bars")
        for i in range(n_sessions):
            d = start_date
            # Skip weekends for multi-day tails.
            step = 0
            while d.weekday() >= 5:
                d += timedelta(days=1)
            session = SessionSpec(
                date=str(d),
                bars=int(bars) if bars is not None else cfg.get("bars"),
                session_open=cfg.get("session_open", "09:15"),
                close_label=cfg.get("close_label", "15:30"),
                open_label=cfg.get("open_label"),
            )
            sessions.append(session)
            start_date = d + timedelta(days=1)
    elif isinstance(sessions_cfg, list):
        sessions = [
            s if isinstance(s, SessionSpec) else SessionSpec.from_dict(s)
            for s in sessions_cfg
        ]

    rows = list(cfg.get("rows", []) or [])
    segments = [
        s if isinstance(s, SegmentSpec) else SegmentSpec.from_dict(s)
        for s in (cfg.get("segments", []) or [])
    ]
    spec = ScenarioSpec(
        id=str(cfg.get("id", "synthetic_tail")),
        seed=int(cfg.get("seed", seed)),
        timeframe=tf,
        mode="feature" if rows else "raw",
        sessions=sessions,
        segments=segments,
        rows=rows,
        injections=[],
    )
    initial = 100.0
    if base is not None and len(base):
        try:
            initial = float(base["close"].iloc[-1])
        except Exception:
            initial = 100.0
    if not rows and not segments:
        segments = [SegmentSpec(kind="linear", params={"slope": 0.0})]
        spec.segments = segments
    df = CandleGenerator(spec, initial_price=initial).generate()
    return df


def build_scenario_frame(spec: ScenarioSpec) -> pd.DataFrame:
    """Build the scenario input dataframe from synthetic/historical sources."""
    source_mode = (spec.source.mode or "synthetic").strip().lower()
    base_attrs: Dict[str, Any] = {}

    if source_mode in ("historical", "hybrid", "replay"):
        from .sources import load_source_frame

        df = load_source_frame(spec.source, timeframe=spec.timeframe)
        base_attrs = dict(df.attrs)
    else:
        if spec.rows:
            df = rows_to_frame(spec.rows)
        else:
            df = CandleGenerator(spec).generate()
        base_attrs = dict(df.attrs)

    df = apply_injections(df, spec.injections)
    df.attrs.update(base_attrs)
    # Canonical column order for generated/feature frames, preserving extras.
    if "datetime" in df.columns and len(df):
        try:
            df["datetime"] = pd.to_datetime(df["datetime"])
            dt = df["datetime"]
            if dt.dt.tz is None:
                dt = dt.dt.tz_localize(IST)
            else:
                dt = dt.dt.tz_convert(IST)
            df["datetime"] = dt
        except Exception:
            pass
    return df.reset_index(drop=True)
