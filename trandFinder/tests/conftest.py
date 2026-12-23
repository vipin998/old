"""Shared test fixtures.

All tests are offline: recorded market data from the original project's
2026-12-21 live session lives in ``tests/fixtures/`` and no network call is
ever made (the fake historical repository raises if the live repository
tries to fetch REST data it was not seeded with).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"

WARMUP_CSV = FIXTURES / "warmup_1m.csv"
BARS_CSV = FIXTURES / "bars_1m.csv"
ANSWERS_FILE = Path(__file__).parent.parent / "config" / "quick_Live_answers.txt"

# The recorded live session day (fixtures belong to this session).
SESSION_DATE = "2026-12-21"


def read_csv_no_meta(path: Path) -> pd.DataFrame:
    """Read a CSV produced by the engine, skipping its metadata header."""
    return pd.read_csv(path, comment="#")


class FakeHistoricalRepository:
    """Offline stand-in for the Dhan REST repository.

    ``fetch_daily`` aggregates the seeded warm-up frame into daily bars;
    ``fetch_intraday`` raises — the live repository must be seeded via
    ``seed_warmup`` in tests (exactly what the live path does after its
    REST warm-up completes).
    """

    def __init__(self, warmup: pd.DataFrame | None = None) -> None:
        self._warmup = warmup if warmup is not None else pd.DataFrame()

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        raise AssertionError(
            "FakeHistoricalRepository.fetch_intraday called - the test must "
            "seed the LiveFeedRepository with seed_warmup() instead."
        )

    def fetch_daily(self, from_date: str, to_date: str, config=None) -> pd.DataFrame:
        if self._warmup.empty:
            return pd.DataFrame(
                columns=["datetime", "open", "high", "low", "close", "volume"]
            )
        df = self._warmup.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        day = df["datetime"].dt.tz_convert("Asia/Kolkata").dt.date
        grouped = df.groupby(day).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        ).reset_index().rename(columns={"datetime": "datetime"})
        grouped["datetime"] = pd.to_datetime(grouped["datetime"]).dt.tz_localize(
            "Asia/Kolkata"
        )
        start = pd.Timestamp(from_date).tz_localize("Asia/Kolkata")
        end = pd.Timestamp(to_date).tz_localize("Asia/Kolkata") + pd.Timedelta(days=1)
        return grouped[
            (grouped["datetime"] >= start) & (grouped["datetime"] < end)
        ].reset_index(drop=True)


@pytest.fixture
def warmup_df() -> pd.DataFrame:
    return read_csv_no_meta(WARMUP_CSV)


@pytest.fixture
def bars_df() -> pd.DataFrame:
    return read_csv_no_meta(BARS_CSV)


@pytest.fixture
def seeded_repository_factory(tmp_path):
    """Return a factory building a seeded LiveFeedRepository + its store."""

    def _factory(config, include_live: bool = True):
        from trading_engine.candles.store import LiveBarStore
        from trading_engine.market_data.live_repository import LiveFeedRepository

        store = LiveBarStore(str(tmp_path), config=config, logger=None)
        warmup = read_csv_no_meta(WARMUP_CSV)
        repo = LiveFeedRepository(
            historical_repo=FakeHistoricalRepository(warmup),
            bar_store=store,
            config=config,
        )
        repo.seed_warmup(warmup, persist=False)
        if include_live:
            bars = read_csv_no_meta(BARS_CSV)
            for row in bars.to_dict(orient="records"):
                store.append_bar(row)
        return repo, store

    return _factory


class AnswerFeeder:
    """Pops answer lines from a list, mimicking piped stdin."""

    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)

    def __call__(self, prompt: str = "") -> str:
        if not self._answers:
            raise EOFError("answers exhausted")
        return self._answers.pop(0)


@pytest.fixture
def collect_with_answers(monkeypatch):
    """Build a config by driving InputHandler.collect() with answer lines.

    ``answers`` are the collect()-prompt answers (main.py's own choice line
    is NOT included here).
    """

    def _collect(answers: list[str]):
        from trading_engine.prompts.input import InputHandler

        feeder = AnswerFeeder(answers)
        monkeypatch.setattr("builtins.input", feeder)
        return InputHandler().collect()

    return _collect


@pytest.fixture
def quick_live_answers() -> list[str]:
    """All 43 answer lines from the canonical answers file (includes the
    main.py choice line at index 0)."""
    from trading_engine.answers import load_answers

    return load_answers(str(ANSWERS_FILE))


@pytest.fixture
def collect_answers(quick_live_answers) -> list[str]:
    """The 42 answers consumed by InputHandler.collect() (drop main.py's)."""
    return quick_live_answers[1:]


@pytest.fixture
def quick_live_base_config(collect_with_answers, collect_answers):
    """The exact live-feed BacktestConfig the Quick-Live answers produce."""
    return collect_with_answers(collect_answers)


@pytest.fixture
def preset_config_factory():
    """Apply the _run_all_presets per-preset derivation to a base config."""

    def _make(base_config, preset_key: str):
        from trading_engine.risk.presets import (
            RR_PRESETS,
            apply_preset_feature_overrides,
        )

        label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS[str(preset_key)]
        assert p_sl is not None and p_tp is not None and p_rr is not None
        cfg = replace(
            base_config,
            use_atr_sl_tp=bool(p_use_atr),
            atr_sl_mult=float(p_sl),
            atr_tp_mult=float(p_tp),
            risk_reward_ratio=float(p_rr),
            high_winrate_mode=bool(p_high_wr),
        )
        return apply_preset_feature_overrides(cfg, str(preset_key), live=True)

    return _make


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "unit: fast unit tests (no network)")
    config.addinivalue_line(
        "markers", "integration: multi-component tests using recorded data"
    )
    config.addinivalue_line(
        "markers", "regression: equivalence checks against recorded outputs"
    )
