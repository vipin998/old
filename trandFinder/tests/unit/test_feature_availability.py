"""Feature-availability tests: ORB as-of masking (plan task 1.6, §6).

Bars are right-labelled IST: a bar labelled T covers (T - tf, T].
The opening range [09:15, 09:30) is therefore complete only at the bar
labelled 09:30, and only when every expected ORB bucket is present.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_engine.indicators.regime import _add_session_features


def _frame(times, *, day="2026-01-05") -> pd.DataFrame:
    idx = pd.to_datetime([f"{day} {t}" for t in times]).tz_localize("Asia/Kolkata")
    n = len(times)
    return pd.DataFrame(
        {
            "datetime": idx,
            "open": [100.0] * n,
            "high": [101.0 + i * 0.5 for i in range(n)],
            "low": [99.0 - i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.2 for i in range(n)],
            "volume": [100.0] * n,
        }
    )


def _cfg(timeframe="1min", **overrides) -> SimpleNamespace:
    values = {
        "timeframe": timeframe,
        "orb_start_time": "09:15",
        "orb_end_time": "09:30",
        "orb_asof_enabled": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _minute_times(start_min=15, end_min=40):
    return [f"09:{m:02d}" for m in range(start_min, end_min + 1)]


# ------------------------------------------------------------------- 1-minute


def test_1min_orb_blind_before_orb_end_and_visible_from_0930() -> None:
    frame = _frame(_minute_times())
    out = _add_session_features(frame, _cfg("1min"))
    by_time = out.set_index(out["datetime"].dt.strftime("%H:%M"))

    # ORB window buckets are the right labels (09:15, 09:30] -> 09:16..09:30.
    expected_high = float(frame.loc[frame["datetime"].dt.strftime("%H:%M").isin(
        [f"09:{m:02d}" for m in range(16, 31)]
    ), "high"].max())
    expected_low = float(frame.loc[frame["datetime"].dt.strftime("%H:%M").isin(
        [f"09:{m:02d}" for m in range(16, 31)]
    ), "low"].min())

    for label in ("09:15", "09:20", "09:25", "09:29"):
        row = by_time.loc[label]
        assert bool(row["orb_available"]) is False
        assert pd.isna(row["orb_high"])
        assert pd.isna(row["orb_low"])
        assert pd.isna(row["orb_position"])
        # Full-day raw diagnostic is still available (pre-as-of broadcast).
        assert row["orb_high_raw"] == pytest.approx(expected_high)
        assert row["orb_low_raw"] == pytest.approx(expected_low)

    for label in ("09:30", "09:31", "09:40"):
        row = by_time.loc[label]
        assert bool(row["orb_available"]) is True
        assert row["orb_high"] == pytest.approx(expected_high)
        assert row["orb_low"] == pytest.approx(expected_low)
        if label == "09:30":
            close = float(by_time.loc[label, "close"])
            expected_pos = (close - expected_low) / (expected_high - expected_low)
            expected_pos = min(1.0, max(0.0, expected_pos))
            assert row["orb_position"] == pytest.approx(expected_pos)

    assert bool(by_time.loc["09:25", "orb_window_complete"]) is True


def test_1min_default_orb_asof_enabled_when_attribute_missing() -> None:
    cfg = SimpleNamespace(
        timeframe="1min", orb_start_time="09:15", orb_end_time="09:30"
    )
    out = _add_session_features(_frame(_minute_times()), cfg)
    by_time = out.set_index(out["datetime"].dt.strftime("%H:%M"))
    assert "orb_available" in out.columns
    assert bool(by_time.loc["09:20", "orb_available"]) is False
    assert bool(by_time.loc["09:30", "orb_available"]) is True


# ------------------------------------------------------- 3-minute / 5-minute


def test_3min_resampling_orb_available_only_from_0930() -> None:
    times = ["09:18", "09:21", "09:24", "09:27", "09:30", "09:33"]
    frame = _frame(times)
    out = _add_session_features(frame, _cfg("3min"))
    by_time = out.set_index(out["datetime"].dt.strftime("%H:%M"))

    # ceil(15min / 3min) = 5 buckets: 09:18, 09:21, 09:24, 09:27, 09:30.
    for label in ("09:18", "09:21", "09:24", "09:27"):
        assert bool(by_time.loc[label, "orb_available"]) is False
        assert pd.isna(by_time.loc[label, "orb_high"])
        assert pd.isna(by_time.loc[label, "orb_low"])

    first_visible = by_time.loc["09:30"]
    assert bool(first_visible["orb_available"]) is True
    assert bool(first_visible["orb_window_complete"]) is True
    assert first_visible["orb_high"] == pytest.approx(frame["high"].iloc[:5].max())
    assert first_visible["orb_low"] == pytest.approx(frame["low"].iloc[:5].min())
    assert bool(by_time.loc["09:33", "orb_available"]) is True


def test_5min_resampling_orb_available_only_from_0930() -> None:
    times = ["09:20", "09:25", "09:30", "09:35"]
    frame = _frame(times)
    out = _add_session_features(frame, _cfg("5min"))
    by_time = out.set_index(out["datetime"].dt.strftime("%H:%M"))

    # ceil(15min / 5min) = 3 buckets: 09:20, 09:25, 09:30.
    for label in ("09:20", "09:25"):
        assert bool(by_time.loc[label, "orb_available"]) is False
        assert pd.isna(by_time.loc[label, "orb_high"])
        assert pd.isna(by_time.loc[label, "orb_position"])

    first_visible = by_time.loc["09:30"]
    assert bool(first_visible["orb_available"]) is True
    assert first_visible["orb_high"] == pytest.approx(frame["high"].iloc[:3].max())
    assert first_visible["orb_low"] == pytest.approx(frame["low"].iloc[:3].min())
    assert bool(by_time.loc["09:35", "orb_available"]) is True


# --------------------------------------------------------- missing ORB bucket


def test_missing_opening_bucket_marks_window_incomplete_no_features() -> None:
    # 3-min day missing the first ORB bucket (09:18).
    times = ["09:21", "09:24", "09:27", "09:30", "09:33"]
    frame = _frame(times)
    out = _add_session_features(frame, _cfg("3min"))
    assert not out["orb_window_complete"].any()
    assert not out["orb_available"].any()
    assert out["orb_high"].isna().all()
    assert out["orb_low"].isna().all()
    assert out["orb_position"].isna().all()


def test_missing_middle_1min_bucket_disables_day() -> None:
    times = [t for t in _minute_times() if t != "09:20"]
    frame = _frame(times)
    out = _add_session_features(frame, _cfg("1min"))
    assert not out["orb_window_complete"].any()
    assert not out["orb_available"].any()
    assert out["orb_high"].isna().all()
    # Raw diagnostic still shows the partial window max.
    assert out["orb_high_raw"].notna().all()


# ----------------------------------------------------- replay / live agreement


@pytest.mark.parametrize("timeframe,times", [
    ("1min", _minute_times()),
    ("3min", ["09:18", "09:21", "09:24", "09:27", "09:30", "09:33"]),
    ("5min", ["09:20", "09:25", "09:30", "09:35"]),
])
def test_replay_and_incremental_live_agree_on_availability(
    timeframe, times
) -> None:
    frame = _frame(times)
    cfg = _cfg(timeframe)
    replay = _add_session_features(frame.copy(), cfg)
    cutoff = frame["datetime"].dt.strftime("%H:%M") >= "09:30"
    cutoff_idx = int(np.flatnonzero(cutoff.to_numpy())[0])

    for k in range(len(frame)):
        prefix = frame.iloc[: k + 1].reset_index(drop=True)
        live = _add_session_features(prefix.copy(), cfg)
        lrow = live.iloc[-1]
        rrow = replay.iloc[k]

        assert bool(lrow["orb_available"]) == bool(rrow["orb_available"])
        for col in ("orb_high", "orb_low", "orb_position"):
            lv, rv = lrow[col], rrow[col]
            if pd.isna(rv):
                assert pd.isna(lv), (k, col, lv, rv)
            else:
                assert lv == pytest.approx(rv), (k, col, lv, rv)
        if k >= cutoff_idx:
            # By the first visible bar the ORB window is fully in the past.
            assert lrow["orb_high_raw"] == pytest.approx(rrow["orb_high_raw"])
            assert lrow["orb_low_raw"] == pytest.approx(rrow["orb_low_raw"])
            assert bool(lrow["orb_window_complete"]) == bool(
                rrow["orb_window_complete"]
            )


# ------------------------------------------------------------ rollback parity


def test_orb_asof_false_restores_legacy_immediate_broadcast() -> None:
    frame = _frame(_minute_times())
    out = _add_session_features(frame, _cfg("1min", orb_asof_enabled=False))
    by_time = out.set_index(out["datetime"].dt.strftime("%H:%M"))

    # Legacy branch ignores right-label availability: 09:20 already sees ORB.
    assert pd.notna(by_time.loc["09:20", "orb_high"])
    # Legacy mask is the old [09:15, 09:30) label range.
    legacy_labels = [f"09:{m:02d}" for m in range(15, 30)]
    mask = frame["datetime"].dt.strftime("%H:%M").isin(legacy_labels)
    assert by_time.loc["09:20", "orb_high"] == pytest.approx(
        frame.loc[mask, "high"].max()
    )
    assert "orb_available" not in out.columns
    assert "orb_window_complete" not in out.columns
    assert "orb_high_raw" not in out.columns
