"""Section 18 unit tests: incremental indicator state (18.4).

The incremental formulas must match the batch pipeline (IndicatorEngine /
indicators.regime) within documented numerical tolerances, for both
``ema_adjust_true=False`` (legacy default) and ``True``. Also verifies the
confirmed/provisional separation: previews never mutate confirmed state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_engine.models import BacktestConfig
from trading_engine.strategies.incremental_indicators import (
    IncrementalIndicatorEngine,
    IncrementalIndicatorSet,
    IncrementalIndicatorState,
    _atr_period_for_tf,
)

TOL = 1e-9


def _bars(n=45, seed=11, flat_lead=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05 09:15", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    close = 25000 + np.cumsum(rng.normal(0, 3, n))
    for i in range(flat_lead):
        close[i] = 25000.0
    high = close + rng.uniform(0.5, 6, n)
    low = close - rng.uniform(0.5, 6, n)
    volume = rng.uniform(100, 5000, n)
    return pd.DataFrame({
        "datetime": idx, "open": close, "high": high, "low": low,
        "close": close, "volume": volume, "volume_quality": 1.0,
    })


def _reference(df, fast, slow, atr_period, adjust):
    ema_f = df["close"].ewm(span=fast, adjust=adjust).mean()
    ema_s = df["close"].ewm(span=slow, adjust=adjust).mean()
    slope_f = np.degrees(np.arctan(ema_f.diff()))
    slope_s = np.degrees(np.arctan(ema_s.diff()))
    tr = np.maximum(
        (df["high"] - df["low"]).abs(),
        np.maximum((df["high"] - df["close"].shift(1)).abs(),
                   (df["low"] - df["close"].shift(1)).abs()),
    )
    atr = tr.ewm(alpha=1 / atr_period, adjust=False).mean()

    # regime features (indicators.regime._compute_adx / _classify_regime)
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0),
                                 up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0),
                                  down_move, 0.0), index=df.index)
    reg_tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    a = 1 / atr_period
    reg_atr = reg_tr.ewm(alpha=a, adjust=False, min_periods=1).mean()
    atr_safe = reg_atr.replace(0.0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=a, adjust=False, min_periods=1).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=a, adjust=False, min_periods=1).mean() / atr_safe
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=a, adjust=False, min_periods=1).mean()
    reg_f = df["close"].ewm(span=5, adjust=False).mean()
    reg_s = df["close"].ewm(span=13, adjust=False).mean()
    gap_atr = (reg_f - reg_s) / atr_safe
    di_spread = (plus_di - minus_di) / di_sum
    return ema_f, ema_s, slope_f, slope_s, atr, reg_atr, adx, gap_atr, di_spread


def _assert_close(mine, ref, label, i):
    m_nan = mine is None or (isinstance(mine, float) and np.isnan(mine))
    r_nan = ref is None or (isinstance(ref, float) and np.isnan(ref))
    if m_nan and r_nan:
        return
    assert not m_nan and not r_nan, (label, i, mine, ref)
    assert abs(float(mine) - float(ref)) < TOL, (label, i, mine, ref)


@pytest.mark.parametrize("adjust", [False, True])
def test_incremental_matches_batch_formulas(adjust):
    df = _bars()
    fast, slow, atr_period = 9, 15, 14
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                         end_date="2026-01-02", ema_adjust_true=adjust)
    ema_f, ema_s, slope_f, slope_s, atr_ref, reg_atr, adx, gap_atr, di_spread = (
        _reference(df, fast, slow, atr_period, adjust)
    )
    state = IncrementalIndicatorState(fast=fast, slow=slow, atr_period=atr_period,
                                      min_warmup_bars=30, config=cfg)
    for i, row in enumerate(df.to_dict(orient="records")):
        state.apply(row)
        _assert_close(state.ema_fast, ema_f[i], "ema_fast", i)
        _assert_close(state.ema_slow, ema_s[i], "ema_slow", i)
        _assert_close(state.slope_fast_deg, slope_f[i], "slope_f", i)
        _assert_close(state.slope_slow_deg, slope_s[i], "slope_s", i)
        _assert_close(state.atr, atr_ref[i], "atr", i)
        _assert_close(state._reg_atr, reg_atr[i], "reg_atr", i)
        _assert_close(state._reg_adx, adx[i], "reg_adx", i)
        snap = state.snapshot("1min")
        if i < atr_period:
            assert snap["regime"] == "TRANSITION" and snap["regime_valid"] is False
        else:
            ref_valid = bool(pd.notna(adx[i]) and pd.notna(gap_atr[i])
                             and pd.notna(di_spread[i]) and pd.notna(reg_atr[i]))
            assert snap["regime_valid"] == ref_valid, i
            if not ref_valid:
                assert snap["regime"] == "TRANSITION" and snap["regime_dir"] == 0


def test_flat_lead_gives_transition_not_range():
    # di_sum == 0 at the start must yield TRANSITION/regime_valid=False, never
    # a spurious RANGE caused by gap_atr=0.
    df = _bars(flat_lead=4)
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                         end_date="2026-01-02")
    state = IncrementalIndicatorState(fast=9, slow=15, atr_period=14,
                                      min_warmup_bars=30, config=cfg)
    regimes = []
    for row in df.to_dict(orient="records"):
        state.apply(row)
        snap = state.snapshot("1min")
        regimes.append((snap["regime"], snap["regime_valid"]))
    assert all(r == "TRANSITION" for r, _ in regimes[:6])
    assert all(v is False for _, v in regimes[:6])


def test_first_bar_atr_is_none_like_batch():
    # Batch ATR's first value is NaN (close.shift(1)); incremental mirrors it.
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                         end_date="2026-01-02")
    state = IncrementalIndicatorState(fast=9, slow=15, atr_period=14,
                                      min_warmup_bars=30, config=cfg)
    state.apply({"datetime": pd.Timestamp("2026-01-05 09:15").tz_localize("Asia/Kolkata"),
                 "open": 100, "high": 105, "low": 95, "close": 100,
                 "volume": 100, "volume_quality": 1.0})
    assert state.atr is None
    state.apply({"datetime": pd.Timestamp("2026-01-05 09:16").tz_localize("Asia/Kolkata"),
                 "open": 100, "high": 110, "low": 100, "close": 108,
                 "volume": 100, "volume_quality": 1.0})
    tr = max(110 - 100, abs(110 - 100), abs(100 - 100))
    assert state.atr == pytest.approx(tr, abs=TOL)


def test_readiness_gates():
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                         end_date="2026-01-02")
    state = IncrementalIndicatorState(fast=9, slow=15, atr_period=14,
                                      min_warmup_bars=30, config=cfg)
    df = _bars(50)
    for i, row in enumerate(df.to_dict(orient="records")):
        state.apply(row)
        snap = state.snapshot("1min")
        if i + 1 < 30:
            assert snap["ready_confirmed"] is False
        else:
            assert snap["ready_confirmed"] is True
        # early gate = max(1, min(30, max(3, 30//3))) = 10
        assert snap["ready_early"] == ((i + 1) >= 10)


class TestPreviewNonMutation:
    def test_preview_does_not_mutate_confirmed(self):
        cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                             end_date="2026-01-02")
        engine = IncrementalIndicatorEngine("1min", fast=9, slow=15,
                                            atr_period=14, min_warmup_bars=30,
                                            config=cfg)
        df = _bars(20)
        for row in df.to_dict(orient="records")[:10]:
            engine.update(row)
        before = engine.confirmed.snapshot("1min")
        forming = df.to_dict(orient="records")[10]
        provisional = engine.preview(forming)
        after = engine.confirmed.snapshot("1min")
        assert provisional["provisional"] is True
        assert provisional["bars"] == before["bars"] + 1
        # confirmed state unchanged by the preview
        assert before["bars"] == after["bars"]
        assert before["close"] == after["close"]
        assert before["atr"] == after["atr"]
        assert before["ema_fast"] == after["ema_fast"]


class TestAtrPeriodParity:
    def test_per_tf_period_matches_batch_rule(self):
        cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                             end_date="2026-01-02")
        assert _atr_period_for_tf(cfg, "1min") == 60
        assert _atr_period_for_tf(cfg, "2min") == 30
        assert _atr_period_for_tf(cfg, "3min") == 20
        assert _atr_period_for_tf(cfg, "5min") == 12

    def test_override_and_fixed_period(self):
        base = dict(symbol="NIFTY", start_date="2026-01-01",
                    end_date="2026-01-02")
        assert _atr_period_for_tf(BacktestConfig(**base, atr_period_override=7),
                                  "1min") == 7
        assert _atr_period_for_tf(
            BacktestConfig(**base, atr_use_time_window=False, atr_period=21),
            "1min") == 21

    def test_incremental_set_uses_per_tf_periods(self):
        cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                             end_date="2026-01-02")
        state_set = IncrementalIndicatorSet((1, 2, 3, 5),
                                            min_warmup_bars=30, config=cfg)
        assert state_set.engines["1min"].confirmed.atr_period == 60
        assert state_set.engines["2min"].confirmed.atr_period == 30
        assert state_set.engines["3min"].confirmed.atr_period == 20
        assert state_set.engines["5min"].confirmed.atr_period == 12

    def test_set_atr_values_match_batch_period_60(self):
        cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                             end_date="2026-01-02")
        state_set = IncrementalIndicatorSet((1,), min_warmup_bars=30, config=cfg)
        df = _bars(50)
        tr = np.maximum(
            (df["high"] - df["low"]).abs(),
            np.maximum((df["high"] - df["close"].shift(1)).abs(),
                       (df["low"] - df["close"].shift(1)).abs()),
        )
        atr_ref = tr.ewm(alpha=1 / 60, adjust=False).mean()
        for i, row in enumerate(df.to_dict(orient="records")):
            snap = state_set.update("1min", row)
            if i == 0:
                continue  # first ATR is undefined (close.shift(1))
            assert snap["atr"] == pytest.approx(float(atr_ref.iloc[i]), abs=TOL)
