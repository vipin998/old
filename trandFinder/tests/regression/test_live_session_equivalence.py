"""Functional-equivalence regression against the original project.

The original project's recorded live session of 2026-12-21 (fixtures under
``tests/fixtures/``) contains the exact inputs the Quick-Live engine consumed
(warm-up REST bars + finalized live bars) and the exact outputs it produced
(signals/trades CSVs per preset and timeframe). The new engine must reproduce
those outputs.

Test setup reproduces the recorded run deterministically:

* config rebuilt from the canonical answers file, with the recorded warm-up
  window pinned (``start_date=2026-12-11``, ``end_date=2026-12-21``) because
  the interactive flow derives dates from the real clock;
* the wall clock frozen at the recorded run time so the live "forming bar"
  exclusion (``identify_forming_bars``) matches the recorded session;
* preset 10 ("Quick Profit Lock") derived exactly as ``_run_all_presets``
  does (preset values + live feature overrides);
* the live repository seeded with the recorded warm-up and live bars, and
* ``TimeframeOptimizer.optimize`` + today-filter, mirroring the live sweep.

Expected residuals (documented in docs/EXTRACTION.md):

* The recorded artifacts predate a regime-detector rename: they carry an
  extra ``regime_confirmed`` column (now ``regime_valid``).
* The recorded artifacts were produced by an earlier source revision that
  generated 3 fewer entries than the current source: two 1-minute signals
  (10:56 Bullish Pin Bar, 11:04 Strong Trend) and one 3-minute signal
  (11:00 Breakout). ``scripts/verify_equivalence.py`` proves the extracted
  engine reproduces the CURRENT original source byte-for-byte; the drift is
  pinned here so any future change to either side fails loudly.
* ``trade_id`` embeds the per-process session UUID - excluded.

Timeframes 15min/30min/1h/4h/1d depend on daily REST data (not recorded) or
wall-clock "today" and are excluded from the equivalence check.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from tests.conftest import FIXTURES, SESSION_DATE, read_csv_no_meta

import trading_engine.utils.timezone as tz
from trading_engine.engine import Application
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.models import TimeFrame
from trading_engine.strategies.factory import StrategyFactory

# Recorded run wall-clock (IST): the last scan of the recorded session.
FROZEN_NOW = pd.Timestamp("2026-12-21 12:26:35").tz_localize("Asia/Kolkata").to_pydatetime()

EQUIVALENT_TIMEFRAMES = ["1min", "2min", "3min", "5min", "10min"]

# Artifact-vs-current-source drift, pinned cell-by-cell.
# {timeframe: {datetime: {column: actual_value}}}; the recorded value for each
# pinned cell is NaN/empty and the recorded signal is 0.
KNOWN_SIGNAL_DRIFT = {
    "1min": {
        "2026-12-21 10:56:00+05:30": {
            "signal": 1,
            "entry_price": 25615.35,
            "entry_trigger": 25616.25,
            "stop_loss": 25604.946131614503,
            "target": 25630.95580257824,
            "pattern": "Bullish Pin Bar",
            "signal_reason": "BUY",
            "entry_engine": "scalp",
            "target_level_1": 25630.95580257824,
        },
        "2026-12-21 11:04:00+05:30": {
            "signal": 1,
            "entry_price": 25632.35,
            "entry_trigger": 25635.55,
            "stop_loss": 25622.2304901886,
            "target": 25647.5292647171,
            "pattern": "Strong Trend",
            "signal_reason": "BUY",
            "entry_engine": "scalp",
            "target_level_1": 25647.5292647171,
        },
    },
    "3min": {
        "2026-12-21 11:00:00+05:30": {
            "signal": 1,
            "entry_price": 25626.2,
            "entry_trigger": 25637.35,
            "stop_loss": 25607.5237006127,
            "target": 25654.21444908095,
            "pattern": "Breakout",
            "signal_reason": "BUY",
            "entry_engine": "scalp",
            "target_level_1": 25654.21444908095,
        },
    },
}

# Extra trades the current source books that the recorded revision did not.
KNOWN_EXTRA_TRADES = {
    ("1min", "2026-12-21 10:56:00", "BUY"),
    ("1min", "2026-12-21 11:04:00", "BUY"),
    ("3min", "2026-12-21 11:00:00", "BUY"),
}


def _same(a, b) -> bool:
    """NaN-aware cell equality."""
    if pd.isna(a) and pd.isna(b):
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def _assert_cell_equivalent(tf_name: str, dt: str, col: str, recorded, actual) -> None:
    pin = KNOWN_SIGNAL_DRIFT.get(tf_name, {}).get(dt, {}).get(col)
    if pin is not None:
        # Pinned artifact drift: recorded side is empty/zero, actual is pinned.
        assert pd.isna(recorded) or recorded == 0, (
            f"{tf_name} {dt} {col}: expected recorded NaN/0 for pinned drift, "
            f"got {recorded!r}"
        )
        if isinstance(pin, float):
            assert abs(float(actual) - pin) <= 1e-9, (
                f"{tf_name} {dt} {col}: actual {actual!r} != pinned {pin!r}"
            )
        elif col == "signal_reason":
            # Pinned drift rows carry the bare direction; actual now carries
            # DIRECTION:ENGINE:TRIGGER.
            assert str(actual) == str(pin) or str(actual).startswith(str(pin) + ":"), (
                f"{tf_name} {dt} {col}: actual {actual!r} != pinned {pin!r}"
            )
        else:
            assert str(actual) == str(pin), (
                f"{tf_name} {dt} {col}: actual {actual!r} != pinned {pin!r}"
            )
        return
    if col == "signal_reason":
        # The reason column now carries DIRECTION:ENGINE:TRIGGER (e.g.
        # "BUY:scalp:Bullish Engulfing"); the recorded artifacts only have
        # the bare direction. Compare the direction prefix.
        _rec = "" if pd.isna(recorded) else str(recorded)
        _act = "" if pd.isna(actual) else str(actual)
        assert _act == _rec or _act.startswith(_rec + ":"), (
            f"{tf_name} {dt} {col}: recorded={recorded!r} actual={actual!r}"
        )
        return
    assert _same(recorded, actual), (
        f"{tf_name} {dt} {col}: recorded={recorded!r} actual={actual!r}"
    )


@pytest.mark.regression
def test_preset10_signals_and_trades_match_recorded_session(
    quick_live_answers,
    collect_with_answers,
    preset_config_factory,
    seeded_repository_factory,
    monkeypatch,
    tmp_path,
):
    # Freeze the live clock so forming-bar exclusion matches the recording.
    monkeypatch.setattr(tz, "ist_now", lambda: FROZEN_NOW)

    # The live tuning knobs (chop veto, session window, index volume relax)
    # post-date the recorded artifacts. Pin the legacy values so the
    # equivalence target stays the original recorded session; the knobs
    # themselves are covered by the unit suite.
    monkeypatch.setenv("LIVE_CHOP_VETO_MAX", "0")
    monkeypatch.setenv("LIVE_SESSION_ENTRY_START", "")
    monkeypatch.setenv("LIVE_SESSION_ENTRY_END", "")
    monkeypatch.setenv("LIVE_VOLUME_FILTER_INDEX_RELAX", "1")
    monkeypatch.delenv("LIVE_SLOPE_ACCEL_LOOKBACK", raising=False)
    monkeypatch.delenv("LIVE_INDICATOR_CACHE", raising=False)
    # Per-preset target profiles post-date the recorded artifacts too.
    monkeypatch.setenv("LIVE_TARGET_PROFILES", "0")
    # Regime-based target scaling post-dates them as well.
    monkeypatch.setenv("LIVE_REGIME_TARGET_SCALING", "0")
    # Live-activated partial exits / trailing stop also post-date them.
    monkeypatch.setenv("LIVE_PARTIAL_EXITS", "0")
    monkeypatch.setenv("LIVE_TRAILING_STOP", "0")
    # Trend-confirmation + daily-bias gate post-date them as well.
    monkeypatch.setenv("LIVE_HTF_ALIGNMENT", "0")
    monkeypatch.setenv("LIVE_PRICE_POSITION", "0")
    monkeypatch.setenv("LIVE_DAILY_BIAS_GATE", "0")
    # Five-state market-state gate + slope mode post-date them too.
    monkeypatch.setenv("LIVE_MARKET_STATE_GATE", "0")
    monkeypatch.setenv("LIVE_SLOPE_MODE", "angle")

    # The canonical answers file now carries the CORRECTED target-config path
    # (the recorded session predates the fix, so its target config was never
    # loaded). Pin the legacy answer here so the recorded artifacts remain
    # the equivalence target.
    legacy_answers = list(quick_live_answers[1:])
    for _i, _a in enumerate(legacy_answers):
        if _a.strip().rstrip("/\\").endswith("max_target_template.json"):
            legacy_answers[_i] = "max_target_template.json"
            break
    base_config = collect_with_answers(legacy_answers)
    cfg = preset_config_factory(base_config, "10")
    # Pin the recorded warm-up window (the interactive flow derives dates
    # from the real clock, which has moved on since the recording).
    cfg = replace(
        cfg,
        start_date="2026-12-11",
        end_date=SESSION_DATE,
        selected_timeframes=list(TimeFrame.optimizer_set()),
    )

    repo, _store = seeded_repository_factory(cfg, include_live=True)
    optimizer = TimeframeOptimizer(repo, StrategyFactory())

    export_dir = tmp_path / "run"
    export_dir.mkdir(parents=True)

    summary_df, _top10, trades_by_tf = optimizer.optimize(
        cfg, export_dir=str(export_dir), export_signals=True, export_trades=True,
    )
    assert summary_df is not None and not summary_df.empty

    # Same today-filter the live sweep applies after every preset run.
    Application()._filter_to_today(
        str(export_dir),
        trades_by_tf,
        target_date=date.fromisoformat(SESSION_DATE),
        config=cfg,
    )

    total_signals = 0
    for tf_name in EQUIVALENT_TIMEFRAMES:
        expected_path = FIXTURES / f"expected_signals_{tf_name}.csv"
        if not expected_path.exists():
            continue
        expected = read_csv_no_meta(expected_path)
        actual = read_csv_no_meta(export_dir / f"signals_{tf_name}.csv")

        # The five-state classifier adds diagnostic columns the recorded
        # artifacts predate; drop them before the column-equality check.
        # Raw-pattern preservation / diagnostics (Phase 1) and ORB as-of
        # availability columns (Phase 1.6) are additive too; dropping them
        # here still verifies every recorded column value byte-for-byte.
        actual = actual.drop(columns=[
            "market_state", "atr_percentile",
            "ema_fast_slope_norm", "ema_slow_slope_norm",
            "bullish_pattern_raw", "bearish_pattern_raw",
            "bull_pin_detected", "bull_engulfing_detected",
            "bull_big_body_detected", "bear_pin_detected",
            "bear_engulfing_detected", "bear_big_body_detected",
            "bullish_pattern_rejection_reason",
            "bearish_pattern_rejection_reason",
            "bull_position_cleared", "bull_atr_cleared",
            "bear_position_cleared", "bear_atr_cleared",
            "ohlc_valid", "bullish_pattern_valid", "bearish_pattern_valid",
            "orb_high_raw", "orb_low_raw", "orb_available",
            "orb_window_complete",
            # ATR-normalized candle-angle quality columns (plan §6): additive
            # diagnostics the recorded artifacts predate.
            "candle_body_atr_ratio", "candle_angle_outlier",
            "candle_angle_atr_deg",
        ], errors="ignore")

        # Recorded artifacts carry an extra pre-rename column.
        extra_cols = set(expected.columns) - set(actual.columns)
        assert extra_cols <= {"regime_confirmed"}, (
            f"signals_{tf_name}: unexpected recorded-only columns {sorted(extra_cols)}"
        )
        expected = expected[[c for c in expected.columns if c in actual.columns]]

        assert list(actual.columns) == list(expected.columns), (
            f"signals_{tf_name}: column mismatch\n"
            f"  actual-only:   {sorted(set(actual.columns) - set(expected.columns))}\n"
            f"  expected-only: {sorted(set(expected.columns) - set(actual.columns))}"
        )
        assert len(actual) == len(expected), (
            f"signals_{tf_name}: row count {len(actual)} != recorded {len(expected)}"
        )

        for i in range(len(expected)):
            dt = str(expected.iloc[i]["datetime"])
            for col in expected.columns:
                _assert_cell_equivalent(tf_name, dt, col, expected.iloc[i][col], actual.iloc[i][col])
        total_signals += int((actual["signal"] != 0).sum())

        # ---- trades ----
        expected_trades_path = FIXTURES / f"expected_trades_{tf_name}.csv"
        if not expected_trades_path.exists():
            continue
        expected_trades = read_csv_no_meta(expected_trades_path)
        actual_trades = read_csv_no_meta(export_dir / f"trades_{tf_name}.csv")

        def key(df_row) -> tuple:
            return (
                str(df_row["entry_time"]).split("+")[0],
                float(df_row["entry_price"]),
                str(df_row["trade_type"]),
            )

        actual_by_key = {key(row): row for _, row in actual_trades.iterrows()}
        extra_keys = set(actual_by_key) - {
            key(row) for _, row in expected_trades.iterrows()
        }
        pinned_extras = {
            (entry_time, trade_type)
            for tf_key, entry_time, trade_type in KNOWN_EXTRA_TRADES
            if tf_key == tf_name
        }
        assert {(k[0], k[2]) for k in extra_keys} == pinned_extras, (
            f"trades_{tf_name}: extra trades {sorted(extra_keys)} do not match "
            f"pinned artifact drift {sorted(pinned_extras)}"
        )

        compare_cols = [c for c in expected_trades.columns if c != "trade_id"]
        for _, row in expected_trades.iterrows():
            actual_row = actual_by_key[key(row)]
            for col in compare_cols:
                if col == "reason":
                    # Entry reason now carries DIRECTION:ENGINE:TRIGGER;
                    # recorded artifacts carry the bare direction.
                    _r = "" if pd.isna(row[col]) else str(row[col])
                    _a = "" if pd.isna(actual_row[col]) else str(actual_row[col])
                    assert _a == _r or _a.startswith(_r + ":"), (
                        f"trades_{tf_name} {key(row)} {col}: "
                        f"recorded={row[col]!r} actual={actual_row[col]!r}"
                    )
                    continue
                assert _same(row[col], actual_row[col]), (
                    f"trades_{tf_name} {key(row)} {col}: "
                    f"recorded={row[col]!r} actual={actual_row[col]!r}"
                )

    assert total_signals > 0, "regression sweep produced no signals - fixture broken?"
