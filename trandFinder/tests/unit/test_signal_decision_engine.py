"""SignalDecisionEngine tests (Phase 3, plan §3 / §6).

Covers stage classification, hard-veto execution invariants, deterministic
arbitration, cooldown, diagnostics gating, stage/state independence and
forming-bar previews.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trading_engine.monitoring.candidate_audit import (
    CANDIDATE_AUDIT_FIELDS,
    join_early_entry_state,
    make_candidate_id,
)
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.early_entry import EarlyEntryState, EarlyEntryStateMachine
from trading_engine.strategies.signal_decision_engine import (
    DIAGNOSTIC_COLUMNS,
    STAGE_CONFIRMED,
    STAGE_EARLY,
    STAGE_NOT_SELECTED,
    STAGE_NO_SIGNAL,
    STAGE_REJECTED,
    STAGE_STRONG,
    EntryCandidate,
    SignalDecisionEngine,
)
from trading_engine.strategies.sweep_context import SweepContext

TZ = "Asia/Kolkata"


def _config(**overrides) -> BacktestConfig:
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-05",
        timeframe=TimeFrame.M1,
        signal_decision_engine_enabled=True,
        section18_early_entry=True,
    )
    for key, value in overrides.items():
        object.__setattr__(cfg, key, value)
    return cfg


def _frame(rows=5, *, pattern_idx=2, pattern="Bullish Pin Bar") -> pd.DataFrame:
    idx = pd.date_range(
        "2026-01-05 10:00", periods=rows, freq="1min", tz=TZ
    )
    df = pd.DataFrame(
        {
            "datetime": idx,
            "open": [100.0] * rows,
            "high": [101.0] * rows,
            "low": [99.0] * rows,
            "close": [100.5] * rows,
            "atr": [1.0] * rows,
            "ema_fast": [105.0] * rows,
            "ema_slow": [100.0] * rows,
            "exec_adx": [23.0] * rows,
            "htf_trend": [1] * rows,
            "htf2_trend": [1] * rows,
            "regime_dir": [1] * rows,
            "regime_valid": [True] * rows,
            "market_state": ["STRONG_UPTREND"] * rows,
            "bullish_pattern_raw": [""] * rows,
            "bearish_pattern_raw": [""] * rows,
        }
    )
    if pattern_idx is not None and pattern:
        df.loc[pattern_idx, "bullish_pattern_raw"] = pattern
    return df


def _ctx(
    df: pd.DataFrame | None = None,
    *,
    config: BacktestConfig | None = None,
    raw_methods: dict | None = None,
    veto_conditions: dict | None = None,
    raw_pattern_long: pd.Series | None = None,
    raw_pattern_short: pd.Series | None = None,
    funnel=None,
) -> SweepContext:
    df = _frame() if df is None else df
    config = _config() if config is None else config
    ctx = SweepContext(
        df=df,
        config=config,
        tf_name="1min",
        fast=9,
        slow=15,
        atr_period=14,
        warmup_bars=0,
        handling="warn_only",
        partial_summary={},
    )
    if raw_pattern_long is None:
        raw_pattern_long = df["bullish_pattern_raw"] != ""
    if raw_pattern_short is None:
        raw_pattern_short = df["bearish_pattern_raw"] != ""
    ctx.raw_pattern_long = raw_pattern_long.astype(bool)
    ctx.raw_pattern_short = raw_pattern_short.astype(bool)
    ctx.raw_methods = dict(raw_methods or {})
    if veto_conditions is not None:
        ctx.veto_conditions = veto_conditions
    if funnel is not None:
        ctx.funnel = funnel
    return ctx


def _candidate_at(ctx: SweepContext, idx: int) -> EntryCandidate:
    matches = [c for c in ctx.decision_candidates if c.index == idx]
    assert matches, ctx.decision_candidates
    return matches[0]


# ---------------------------------------------------------- diagnostics gating


def test_diagnostics_only_when_enabled_and_signal_untouched() -> None:
    df = _frame()
    df["signal"] = [0, 1, 0, -1, 0]
    ctx_off = _ctx(df.copy(), config=_config(signal_decision_engine_enabled=False))
    SignalDecisionEngine.evaluate(ctx_off)
    assert not (set(DIAGNOSTIC_COLUMNS) & set(ctx_off.df.columns))
    assert ctx_off.df["signal"].tolist() == [0, 1, 0, -1, 0]

    ctx_on = _ctx(df.copy())
    SignalDecisionEngine.evaluate(ctx_on)
    out = ctx_on.df
    assert set(DIAGNOSTIC_COLUMNS) <= set(out.columns)
    assert out["signal"].tolist() == [0, 1, 0, -1, 0]
    assert out.loc[2, "candidate_direction"] == 1
    assert out.loc[2, "signal_stage"] == STAGE_CONFIRMED
    assert bool(out.loc[2, "signal_executable"]) is True
    assert out.loc[2, "signal_block_reason"] == ""
    assert out.loc[2, "entry_method"] == "CANDLE_PATTERN"
    assert out.loc[2, "feature_available_at"] == out.loc[2, "datetime"]
    assert out.loc[2, "proposed_signal"] == 1
    assert out.loc[2, "legacy_signal"] == 0
    for idx in (0, 1, 3, 4):
        assert out.loc[idx, "signal_stage"] == STAGE_NO_SIGNAL
        assert out.loc[idx, "candidate_direction"] == 0
        assert bool(out.loc[idx, "signal_executable"]) is False
        assert out.loc[idx, "proposed_signal"] == 0

    # finalize attaches legacy_signal after the legacy path and never writes
    # proposed signals into df["signal"].
    ctx_on.df["signal"] = [0, 1, 0, -1, 0]
    SignalDecisionEngine.finalize(ctx_on)
    assert ctx_on.df["signal"].tolist() == [0, 1, 0, -1, 0]
    assert ctx_on.df["legacy_signal"].tolist() == [0, 1, 0, -1, 0]


def test_no_candidates_yields_no_signal_diagnostics() -> None:
    df = _frame(pattern_idx=None, pattern="")
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    assert ctx.decision_candidates == []
    assert ctx.decision_summary["candidate_count"] == 0
    assert (ctx.df["signal_stage"] == STAGE_NO_SIGNAL).all()
    assert (ctx.df["candidate_direction"] == 0).all()
    assert not ctx.df["signal_executable"].any()
    assert (ctx.df["proposed_signal"] == 0).all()


# ------------------------------------------------------------ stage contracts


@pytest.mark.parametrize(
    "adx,htf,htf2,expected",
    [
        (17.0, 1, 1, STAGE_EARLY),
        (23.0, 1, 1, STAGE_CONFIRMED),
        (26.0, 1, 1, STAGE_STRONG),
        (26.0, 1, 0, STAGE_CONFIRMED),
    ],
)
def test_stage_classification(adx, htf, htf2, expected) -> None:
    df = _frame()
    df["exec_adx"] = adx
    df["htf_trend"] = htf
    df["htf2_trend"] = htf2
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == expected
    assert cand.hard_gate_passed is True
    if expected == STAGE_EARLY:
        assert cand.signal_executable is False
        assert cand.signal_block_reason == "EARLY_ENTRY_DISABLED"
        assert cand.proposed_signal == 0
    else:
        assert cand.signal_executable is True
        assert cand.signal_block_reason == ""
        assert cand.proposed_signal == 1
    assert ctx.df.loc[2, "signal_stage"] == expected


def test_early_executes_only_with_early_policy() -> None:
    df = _frame()
    df["exec_adx"] = 17.0
    for early, executable in ((False, False), (True, True)):
        cfg = _config(early_entries_enabled=early)
        ctx = _ctx(df.copy(), config=cfg)
        SignalDecisionEngine.evaluate(ctx)
        cand = _candidate_at(ctx, 2)
        assert cand.stage == STAGE_EARLY
        assert cand.signal_executable is executable
        assert cand.proposed_signal == (1 if executable else 0)
        if not executable:
            assert cand.signal_block_reason == "EARLY_ENTRY_DISABLED"


def test_stage_thresholds_are_config_driven() -> None:
    df = _frame()
    df["exec_adx"] = 26.0
    cfg = _config(stage_confirmed_adx_min=30.0, stage_early_adx_min=15.0)
    ctx = _ctx(df, config=cfg)
    SignalDecisionEngine.evaluate(ctx)
    assert _candidate_at(ctx, 2).stage == STAGE_EARLY

    cfg2 = _config(stage_early_adx_min=27.0)
    ctx2 = _ctx(df.copy(), config=cfg2)
    SignalDecisionEngine.evaluate(ctx2)
    assert _candidate_at(ctx2, 2).stage == STAGE_REJECTED


def test_conflict_and_context_rejections() -> None:
    # HTF opposite -> strict conflict veto (default on) rejects with reason.
    df = _frame()
    df["htf_trend"] = -1
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == STAGE_REJECTED
    assert cand.signal_executable is False
    assert "HTF_CONFLICT" in cand.signal_block_reason
    assert "HTF_CONFLICT" in cand.rejection_reasons

    # Same bar without strict conflict veto -> EARLY (ADX 23 would be
    # confirmed only if HTF confirms; it does not).
    ctx2 = _ctx(df.copy(), config=_config(strict_htf_conflict_veto=False))
    SignalDecisionEngine.evaluate(ctx2)
    assert _candidate_at(ctx2, 2).stage == STAGE_EARLY

    # Regime opposite.
    df = _frame()
    df["regime_dir"] = -1
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == STAGE_REJECTED
    assert "REGIME_CONFLICT" in cand.signal_block_reason

    # Execution misalignment.
    df = _frame()
    df["ema_fast"] = 99.0
    df["ema_slow"] = 100.0
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == STAGE_REJECTED
    assert "EXECUTION_MISALIGNMENT" in cand.signal_block_reason

    # Missing ADX.
    df = _frame().drop(columns=["exec_adx"])
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == STAGE_REJECTED
    assert "ADX_MISSING" in cand.signal_block_reason

    # ADX below early floor.
    df = _frame()
    df["exec_adx"] = 10.0
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == STAGE_REJECTED
    assert "ADX_BELOW_MIN" in cand.signal_block_reason


# ---------------------------------------------------------- hard veto invariants


def _stage_config(early: bool) -> BacktestConfig:
    return _config(early_entries_enabled=early)


def _apply_stage(ctx: SweepContext, stage: str) -> None:
    if stage == STAGE_EARLY:
        ctx.df["exec_adx"] = 17.0
        object.__setattr__(ctx.config, "early_entries_enabled", True)
    elif stage == STAGE_CONFIRMED:
        ctx.df["exec_adx"] = 23.0
    elif stage == STAGE_STRONG:
        ctx.df["exec_adx"] = 26.0
    else:
        raise AssertionError(stage)


HARD_VETO_CASES = [
    ("forming", "FORMING_BAR"),
    ("partial", "PARTIAL_SESSION"),
    ("warmup", "WARMUP"),
    ("risk_blocked", "RISK_VETO"),
    ("risk_veto", "RISK_VETO"),
    ("risk_ok", "RISK_VETO"),
    ("session_window", "SESSION_WINDOW"),
    ("chop_column", "CHOP_VETO"),
    ("chop_ctx", "CHOP_VETO"),
    ("regime_router", "REGIME_ROUTER"),
    ("regime_require_valid", "REGIME_REQUIRE_VALID"),
    ("scalp_only", "SCALP_ONLY_RANGE"),
    ("lunch", "LUNCH_BLOCK"),
    ("invalid_ohlc", "INVALID_OHLC"),
    ("atr_invalid", "ATR_INVALID"),
    ("market_transition", "MARKET_STATE_TRANSITION"),
    ("blocked_pattern", "BLOCKED_PATTERN"),
]


def _make_hard_veto_ctx(kind: str, stage: str) -> SweepContext:
    df = _frame()
    cfg = _stage_config(early=(stage == STAGE_EARLY))
    ctx = _ctx(df, config=cfg)
    _apply_stage(ctx, stage)
    idx = 2
    if kind == "forming":
        ctx.df["is_forming"] = [False, False, True, False, False]
    elif kind == "partial":
        ctx.df["is_partial_session"] = [False, False, True, False, False]
    elif kind == "warmup":
        ctx.df["is_warmup"] = [False, False, True, False, False]
    elif kind in ("risk_blocked", "risk_veto"):
        ctx.df[kind] = [False, False, True, False, False]
    elif kind == "risk_ok":
        ctx.df["risk_ok"] = [True, True, False, True, True]
    elif kind == "session_window":
        object.__setattr__(ctx.config, "session_entry_start", "10:05")
        object.__setattr__(ctx.config, "session_entry_end", "11:00")
    elif kind == "chop_column":
        ctx.df["chop_veto"] = [False, False, True, False, False]
    elif kind == "chop_ctx":
        mask = pd.Series(False, index=ctx.df.index)
        mask.iloc[idx] = True
        ctx.veto_conditions = {"CHOP_VETO": mask}
    elif kind == "regime_router":
        mask = pd.Series(False, index=ctx.df.index)
        mask.iloc[idx] = True
        ctx.veto_conditions = {"REGIME_ROUTER_LONG": mask}
    elif kind == "regime_require_valid":
        mask = pd.Series(False, index=ctx.df.index)
        mask.iloc[idx] = True
        ctx.veto_conditions = {"REGIME_REQUIRE_VALID": mask}
    elif kind == "scalp_only":
        mask = pd.Series(False, index=ctx.df.index)
        mask.iloc[idx] = True
        ctx.veto_conditions = {"SCALP_ONLY_RANGE": mask}
    elif kind == "lunch":
        mask = pd.Series(False, index=ctx.df.index)
        mask.iloc[idx] = True
        ctx.veto_conditions = {"LUNCH_BLOCK": mask}
    elif kind == "invalid_ohlc":
        ctx.df.loc[idx, "high"] = 98.0
    elif kind == "atr_invalid":
        ctx.df.loc[idx, "atr"] = 0.0
    elif kind == "market_transition":
        object.__setattr__(ctx.config, "market_state_gate", {"enabled": True})
        ctx.df.loc[idx, "market_state"] = "TRANSITION"
    elif kind == "blocked_pattern":
        object.__setattr__(
            ctx.config, "blocked_patterns", ["Bullish Pin Bar"]
        )
    else:
        raise AssertionError(kind)
    return ctx


@pytest.mark.parametrize("stage", [STAGE_EARLY, STAGE_CONFIRMED, STAGE_STRONG])
@pytest.mark.parametrize("kind,expected_code", HARD_VETO_CASES)
def test_hard_veto_never_executable_for_any_stage(
    stage, kind, expected_code
) -> None:
    ctx = _make_hard_veto_ctx(kind, stage)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.signal_executable is False
    assert cand.proposed_signal == 0
    assert cand.hard_gate_passed is False
    assert expected_code in cand.signal_block_reason
    assert expected_code in cand.rejection_reasons
    assert bool(ctx.df.loc[2, "signal_executable"]) is False
    assert ctx.df.loc[2, "proposed_signal"] == 0
    assert expected_code in ctx.df.loc[2, "signal_block_reason"]
    assert int((ctx.df["proposed_signal"] != 0).sum()) == 0


def test_chop_veto_caps_confirmed_and_strong_to_early() -> None:
    for stage in (STAGE_CONFIRMED, STAGE_STRONG):
        ctx = _make_hard_veto_ctx("chop_column", stage)
        SignalDecisionEngine.evaluate(ctx)
        cand = _candidate_at(ctx, 2)
        assert cand.stage == STAGE_EARLY
        assert cand.evaluated_stage == STAGE_EARLY
        assert cand.signal_executable is False
        assert "CHOP_VETO" in cand.signal_block_reason
        assert "EARLY_ENTRY_DISABLED" not in cand.signal_block_reason


def test_hard_only_vetoes_preserve_evidence_stage() -> None:
    for stage in (STAGE_CONFIRMED, STAGE_STRONG):
        ctx = _make_hard_veto_ctx("forming", stage)
        SignalDecisionEngine.evaluate(ctx)
        cand = _candidate_at(ctx, 2)
        assert cand.stage == stage
        assert cand.signal_executable is False
        assert cand.signal_block_reason == "FORMING_BAR"


def test_directional_regime_router_only_vetoes_matching_direction() -> None:
    mask = pd.Series(False, index=range(5))
    mask.iloc[2] = True
    # Long candidate: SHORT router must not veto it.
    ctx = _ctx(veto_conditions={"REGIME_ROUTER_SHORT": mask})
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.signal_executable is True
    assert "REGIME_ROUTER" not in cand.signal_block_reason

    # LONG router vetoes long candidate, normalized reason code.
    ctx2 = _ctx(veto_conditions={"REGIME_ROUTER_LONG": mask})
    SignalDecisionEngine.evaluate(ctx2)
    cand2 = _candidate_at(ctx2, 2)
    assert cand2.signal_executable is False
    assert cand2.signal_block_reason == "REGIME_ROUTER"


def test_market_state_sideways_hard_vetoes_only_pattern_free_and_trend() -> None:
    df = _frame()
    df["market_state"] = "SIDEWAYS"
    df["exec_adx"] = 17.0
    slong = pd.Series(False, index=df.index)
    slong.iloc[2] = True
    cfg = _config(
        early_entries_enabled=True,
        market_state_gate={"enabled": True},
    )
    ctx = _ctx(df, config=cfg, raw_methods={"slong": slong})
    SignalDecisionEngine.evaluate(ctx)
    by_method = {c.method: c for c in ctx.decision_candidates}
    assert set(by_method) == {"CANDLE_PATTERN", "PATTERN_FREE"}
    assert by_method["CANDLE_PATTERN"].signal_executable is True
    assert by_method["PATTERN_FREE"].signal_executable is False
    assert "MARKET_STATE_SIDEWAYS" in by_method["PATTERN_FREE"].signal_block_reason
    # The executable CANDLE_PATTERN wins arbitration on that bar even though
    # PATTERN_FREE's priority is lower.  The hard-vetoed PATTERN_FREE
    # candidate is ineligible, so it keeps its evidence stage (only eligible
    # losers are marked NOT_SELECTED).
    assert by_method["CANDLE_PATTERN"].selected is True
    assert by_method["PATTERN_FREE"].selected is False
    assert by_method["PATTERN_FREE"].eligible is False
    assert by_method["PATTERN_FREE"].stage == STAGE_EARLY


# ------------------------------------------------------------ arbitration


def _mk_candidate(
    *, method="CANDLE_PATTERN", direction=1, idx=0, stage=STAGE_CONFIRMED,
    eligible=True, executable=True, bar_end="2026-01-05 10:00:00+05:30",
) -> EntryCandidate:
    cid = make_candidate_id("NIFTY", "1min", bar_end, direction, method)
    return EntryCandidate(
        candidate_id=cid,
        direction=direction,
        method=method,
        stage=stage,
        evaluated_stage=stage,
        eligible=eligible,
        bar_end=bar_end,
        index=idx,
        signal_executable=executable,
        proposed_signal=direction if executable else 0,
    )


def test_arbitration_is_deterministic_and_marks_not_selected() -> None:
    priority = [
        "CANDLE_PATTERN", "TREND_ENGINE", "BREAKOUT",
        "PULLBACK", "EMA_CROSSOVER", "PATTERN_FREE",
    ]
    a = _mk_candidate(method="CANDLE_PATTERN")
    b = _mk_candidate(method="BREAKOUT")
    c = _mk_candidate(method="PULLBACK")
    rejected = _mk_candidate(
        method="PATTERN_FREE", stage=STAGE_REJECTED, eligible=False,
        executable=False,
    )
    rejected.signal_block_reason = "X"
    winners = []
    outcomes = []
    for order in ([a, b, c, rejected], [c, rejected, b, a], [b, a, c, rejected]):
        # Restore fresh state for each ordering.
        for cand in order:
            if cand is rejected:
                cand.stage = STAGE_REJECTED
                cand.evaluated_stage = STAGE_REJECTED
            else:
                cand.stage = STAGE_CONFIRMED
                cand.evaluated_stage = STAGE_CONFIRMED
            cand.eligible = cand is not rejected
            cand.selected = False
            cand.signal_executable = cand is not rejected
            cand.proposed_signal = 1 if cand is not rejected else 0
            cand.signal_block_reason = "X" if cand is rejected else ""
            cand.rejection_reasons = []
        selected = SignalDecisionEngine.arbitrate(order, priority)
        assert len(selected) == 1
        assert selected[0].method == "CANDLE_PATTERN"
        assert selected[0].candidate_id == a.candidate_id
        winners.append(selected[0].candidate_id)
        outcomes.append((
            a.stage, b.stage, c.stage, rejected.stage,
            b.selected, c.selected,
        ))
    assert len(set(winners)) == 1
    assert outcomes[0] == outcomes[1] == outcomes[2]
    for loser in (b, c):
        assert loser.stage == STAGE_NOT_SELECTED
        assert loser.evaluated_stage == STAGE_CONFIRMED
        assert loser.selected is False
        assert loser.signal_executable is False
        assert loser.proposed_signal == 0
        assert loser.signal_block_reason == "NOT_SELECTED"
        assert "NOT_SELECTED" in loser.rejection_reasons
    # Ineligible/rejected candidates keep their rejected evidence.
    assert rejected.stage == STAGE_REJECTED
    assert rejected.selected is False


def test_arbitration_prefers_executable_candidates() -> None:
    # PULLBACK has higher priority but EARLY is not executable; the
    # executable CONFIRMED CANDLE_PATTERN must win.
    early = _mk_candidate(
        method="PULLBACK", stage=STAGE_EARLY, executable=False
    )
    early.proposed_signal = 0
    confirmed = _mk_candidate(method="CANDLE_PATTERN", stage=STAGE_CONFIRMED)
    priority = ["PULLBACK", "CANDLE_PATTERN"]
    selected = SignalDecisionEngine.arbitrate([early, confirmed], priority)
    assert selected == [confirmed]
    assert confirmed.selected is True
    assert early.stage == STAGE_NOT_SELECTED
    assert early.signal_executable is False

    # When no eligible candidate is executable, deterministic priority pick
    # is still marked selected for observability.
    e1 = _mk_candidate(method="PULLBACK", stage=STAGE_EARLY, executable=False)
    e2 = _mk_candidate(method="CANDLE_PATTERN", stage=STAGE_EARLY, executable=False)
    selected2 = SignalDecisionEngine.arbitrate([e2, e1], priority)
    assert len(selected2) == 1
    assert selected2[0] is e1
    assert e2.stage == STAGE_NOT_SELECTED


def test_arbitration_tie_breaks_on_candidate_id_and_is_order_independent() -> None:
    one = _mk_candidate(method="CANDLE_PATTERN", idx=0)
    two = _mk_candidate(method="CANDLE_PATTERN", idx=0)
    # Distinct candidate ids via distinct bar_end; same bar index.
    two.bar_end = "2026-01-05 10:01:00+05:30"
    two.candidate_id = make_candidate_id(
        "NIFTY", "1min", two.bar_end, 1, "CANDLE_PATTERN"
    )
    first = min(one.candidate_id, two.candidate_id)
    for order in ([one, two], [two, one]):
        for cand in order:
            cand.stage = STAGE_CONFIRMED
            cand.evaluated_stage = STAGE_CONFIRMED
            cand.eligible = True
            cand.selected = False
            cand.signal_executable = True
            cand.proposed_signal = 1
            cand.signal_block_reason = ""
            cand.rejection_reasons = []
        selected = SignalDecisionEngine.arbitrate(order, ["CANDLE_PATTERN"])
        assert selected[0].candidate_id == first


def test_evaluate_emits_at_most_one_entry_per_bar_and_keeps_losers() -> None:
    df = _frame(pattern_idx=1)
    df.loc[2, "bullish_pattern_raw"] = "Bullish Pin Bar"
    df.loc[3, "bullish_pattern_raw"] = "Bullish Pin Bar"
    plong = pd.Series(False, index=df.index)
    plong.iloc[2] = True
    blong = pd.Series(False, index=df.index)
    blong.iloc[3] = True
    ctx = _ctx(df, raw_methods={"plong": plong, "blong": blong})
    SignalDecisionEngine.evaluate(ctx)

    by_bar = {}
    for cand in ctx.decision_candidates:
        by_bar.setdefault(cand.index, []).append(cand)
    assert set(by_bar) == {1, 2, 3}

    # One selected winner per bar, losers retained as NOT_SELECTED.
    assert len([c for c in ctx.decision_candidates if c.selected]) == 3
    assert len([c for c in ctx.decision_candidates if c.stage == STAGE_NOT_SELECTED]) == 2
    idx2 = {c.method: c for c in by_bar[2]}
    assert idx2["CANDLE_PATTERN"].selected is True
    assert idx2["PULLBACK"].stage == STAGE_NOT_SELECTED
    idx3 = {c.method: c for c in by_bar[3]}
    assert idx3["CANDLE_PATTERN"].selected is True
    assert idx3["BREAKOUT"].stage == STAGE_NOT_SELECTED

    # Per-bar diagnostics contain exactly one direction/proposed signal.
    assert ctx.df.loc[2, "entry_method"] == "CANDLE_PATTERN"
    assert ctx.df.loc[3, "entry_method"] == "CANDLE_PATTERN"
    assert int((ctx.df["proposed_signal"] != 0).sum()) == 3
    assert ctx.decision_summary["candidate_count"] == 5
    assert ctx.decision_summary["selected"] == 3

    # Custom priority flips the winner deterministically.
    df2 = df.copy()
    cfg2 = _config(candidate_method_priority=[
        "PULLBACK", "CANDLE_PATTERN", "BREAKOUT",
        "TREND_ENGINE", "EMA_CROSSOVER", "PATTERN_FREE",
    ])
    ctx2 = _ctx(df2, config=cfg2, raw_methods={"plong": plong, "blong": blong})
    SignalDecisionEngine.evaluate(ctx2)
    idx2b = {c.method: c for c in ctx2.decision_candidates if c.index == 2}
    assert idx2b["PULLBACK"].selected is True
    assert idx2b["CANDLE_PATTERN"].stage == STAGE_NOT_SELECTED
    assert ctx2.df.loc[2, "entry_method"] == "PULLBACK"


# ------------------------------------------------------------------ cooldown


def test_cooldown_rejects_close_candidates_per_direction() -> None:
    df = _frame(pattern_idx=1)
    df.loc[2, "bullish_pattern_raw"] = "Bullish Pin Bar"
    df.loc[4, "bullish_pattern_raw"] = "Bullish Pin Bar"
    cfg = _config(
        cooldown_enabled=True, cooldown_bars=2, cooldown_bars_by_tf={}
    )
    ctx = _ctx(df, config=cfg)
    SignalDecisionEngine.evaluate(ctx)
    by_idx = {c.index: c for c in ctx.decision_candidates}
    assert by_idx[1].stage == STAGE_CONFIRMED
    assert by_idx[1].selected is True and by_idx[1].signal_executable is True
    assert by_idx[2].stage == STAGE_REJECTED
    assert by_idx[2].selected is False
    assert by_idx[2].signal_executable is False
    assert by_idx[2].proposed_signal == 0
    assert by_idx[2].signal_block_reason == "COOLDOWN"
    assert "COOLDOWN" in by_idx[2].rejection_reasons
    assert by_idx[4].stage == STAGE_CONFIRMED
    assert by_idx[4].selected is True and by_idx[4].signal_executable is True
    assert ctx.df.loc[2, "signal_stage"] == STAGE_REJECTED
    assert ctx.df.loc[2, "signal_block_reason"] == "COOLDOWN"


def test_cooldown_is_tracked_per_direction() -> None:
    df = _frame(pattern_idx=1)
    # Bar 2: bearish candidate with bearish context.
    df.loc[2, "bearish_pattern_raw"] = "Bearish Pin Bar"
    df.loc[2, "ema_fast"] = 99.0
    df.loc[2, "ema_slow"] = 100.0
    df.loc[2, "htf_trend"] = -1
    df.loc[2, "htf2_trend"] = -1
    df.loc[2, "regime_dir"] = -1
    df.loc[2, "market_state"] = "STRONG_DOWNTREND"
    cfg = _config(
        cooldown_enabled=True, cooldown_bars=2, cooldown_bars_by_tf={}
    )
    ctx = _ctx(
        df,
        config=cfg,
        raw_pattern_long=df["bullish_pattern_raw"] != "",
        raw_pattern_short=df["bearish_pattern_raw"] != "",
    )
    SignalDecisionEngine.evaluate(ctx)
    long_c = _candidate_at(ctx, 1)
    short_c = _candidate_at(ctx, 2)
    assert long_c.direction == 1 and long_c.selected is True
    assert short_c.direction == -1 and short_c.selected is True
    assert short_c.signal_executable is True
    assert short_c.signal_block_reason == ""


# ------------------------------------------------------- funnel integration


class _RecordingFunnel:
    def __init__(self):
        self.calls = []

    def snap(self, name, long_mask, short_mask):
        self.calls.append((name, long_mask.copy(), short_mask.copy()))


def test_stage_masks_are_snapped_to_funnel() -> None:
    df = _frame()
    df.loc[2, "exec_adx"] = 23.0
    ctx = _ctx(df, funnel=_RecordingFunnel())
    SignalDecisionEngine.evaluate(ctx)
    names = [c[0] for c in ctx.funnel.calls]
    assert names == [
        "stage_early", "stage_confirmed", "stage_strong", "stage_rejected"
    ]
    by_name = {name: (l, s) for name, l, s in ctx.funnel.calls}
    long_confirmed, short_confirmed = by_name["stage_confirmed"]
    assert bool(long_confirmed.iloc[2]) is True
    assert not short_confirmed.any()
    assert not by_name["stage_early"][0].any()
    assert not by_name["stage_rejected"][0].any()


# ------------------------------------------- stage/state separation + preview


def test_signal_stage_is_independent_of_early_entry_state() -> None:
    assert "STRONG" not in {s.value for s in EarlyEntryState}
    assert not hasattr(EarlyEntryState, "STRONG")

    # A STRONG candidate audit row can join a CONFIRMED lifecycle event and
    # retain its own signal_stage; TRIGGERED + EARLY is likewise valid.
    df = _frame()
    df["exec_adx"] = 26.0
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    strong = _candidate_at(ctx, 2)
    assert strong.stage == STAGE_STRONG
    assert "early_entry_state" not in ctx.df.columns
    assert "signal_stage" in ctx.df.columns

    bar_ts = ctx.df.loc[2, "datetime"]
    machine = EarlyEntryStateMachine(
        symbol="NIFTY", timeframe="1min", allow_provisional=True,
        expiry_bars=3, enabled=True,
    )
    snap_ready = {
        "datetime": bar_ts,
        "close": 95.0,
        "early_score": 0.30,
        "direction_bias": 1,
        "atr": 10.0,
        "prior_high": 100.0,
        "prior_low": 80.0,
        "ema_fast": 96.0,
        "ema_slow": 95.0,
        "regime": "TRANSITION",
        "ready_confirmed": True,
        "ready_early": True,
        "ready": True,
    }
    machine.on_update(snap_ready, completed=True)
    trigger_ts = bar_ts + pd.Timedelta(minutes=1)
    snap_trigger = dict(snap_ready, datetime=trigger_ts, close=101.0)
    events = machine.on_update(snap_trigger, completed=True)
    states = [e.state for e in events]
    assert "TRIGGERED" in states and "CONFIRMED" in states
    assert all("STRONG" not in s for s in states)

    strong_record = strong.to_audit_record("NIFTY", "1min")
    assert set(strong_record) == set(CANDIDATE_AUDIT_FIELDS)
    assert strong_record["signal_stage"] == STAGE_STRONG

    # CONFIRMED + STRONG is allowed and preserves both dimensions (the join
    # matches the latest lifecycle event at/before the candidate bar end).
    strong_record["bar_end"] = str(trigger_ts)
    confirmed_events = [e for e in machine.history if e.state == "CONFIRMED"]
    joined_strong = join_early_entry_state(
        [strong_record], confirmed_events
    )[0]
    assert joined_strong["early_entry_state"] == "CONFIRMED"
    assert joined_strong["signal_stage"] == STAGE_STRONG

    # TRIGGERED + EARLY is allowed too.
    early_candidate = replace(
        strong, candidate_id="CAND-EARLYTEST000001", stage=STAGE_EARLY,
    )
    early_record = early_candidate.to_audit_record("NIFTY", "1min")
    early_record["bar_end"] = str(trigger_ts)
    triggered_events = [e for e in machine.history if e.state == "TRIGGERED"]
    joined_early = join_early_entry_state(
        [early_record], triggered_events
    )[0]
    assert joined_early["early_entry_state"] == "TRIGGERED"
    assert joined_early["signal_stage"] == STAGE_EARLY


def test_forming_bar_preview_never_executes() -> None:
    # Even with EARLY policy enabled, a forming-bar flag blocks execution.
    df = _frame()
    df["exec_adx"] = 17.0
    df["is_forming"] = [False, False, True, False, False]
    ctx = _ctx(df)
    SignalDecisionEngine.evaluate(ctx)
    cand = _candidate_at(ctx, 2)
    assert cand.stage == STAGE_EARLY
    assert cand.signal_executable is False
    assert cand.proposed_signal == 0
    assert "FORMING_BAR" in cand.signal_block_reason

    # Provisional early-entry trigger is TRIGGERED (not CONFIRMED) and never
    # reports a completed candle; only a completed confirmation can confirm.
    machine = EarlyEntryStateMachine(
        symbol="NIFTY", timeframe="1min", allow_provisional=True,
        expiry_bars=3, enabled=True,
    )
    ts = pd.Timestamp("2026-01-05 10:00").tz_localize(TZ)
    snap_ready = {
        "datetime": ts, "close": 95.0, "early_score": 0.30,
        "direction_bias": 1, "atr": 10.0, "prior_high": 100.0,
        "prior_low": 80.0, "ema_fast": 96.0, "ema_slow": 95.0,
        "regime": "TRANSITION", "ready_confirmed": True,
        "ready_early": True, "ready": True,
    }
    machine.on_update(snap_ready, completed=True)
    provisional = machine.on_update(
        dict(snap_ready, datetime=ts + pd.Timedelta(minutes=1), close=101.0),
        completed=False,
    )
    assert [e.state for e in provisional] == ["TRIGGERED"]
    assert provisional[0].provisional is True
    assert provisional[0].completed_candle is False
    assert all(e.state != "CONFIRMED" for e in provisional)


def test_candidate_ids_are_deterministic_and_distinct_prefix() -> None:
    df = _frame()
    ctx1 = _ctx(df)
    ctx2 = _ctx(df.copy())
    SignalDecisionEngine.evaluate(ctx1)
    SignalDecisionEngine.evaluate(ctx2)
    c1 = _candidate_at(ctx1, 2)
    c2 = _candidate_at(ctx2, 2)
    assert c1.candidate_id == c2.candidate_id
    assert c1.candidate_id.startswith("CAND-")
    assert c1.candidate_id != c2.candidate_id.replace("CAND-", "EE-")
