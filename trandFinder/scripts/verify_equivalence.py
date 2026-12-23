"""Compare new-engine output with the ORIGINAL project's output on the same
recorded inputs (the definitive extraction-equivalence check).

Usage::

    python scripts/verify_equivalence.py [path_to_original_project]

Runs preset 10 ("Quick Profit Lock") of the Quick-Live answers configuration
through BOTH engines on the recorded 2026-12-21 session fixtures and asserts
that every signals/trades CSV for 1min..10min is identical. Requires the
original ``ema_backtesting_framework`` project to be importable.

Note: the recorded CSVs inside tests/fixtures were produced by an older
revision of the original source and differ slightly from what the CURRENT
original source emits (see docs/EXTRACTION.md); this script compares current
source vs extracted engine, which must match exactly.
"""

from __future__ import annotations

import builtins
import importlib
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FIXTURES = PROJECT / "tests" / "fixtures"
SESSION_DATE = "2026-12-21"
EQUIVALENT_TFS = ["1min", "2min", "3min", "5min", "10min"]

ORIGINAL_DEFAULT = Path(r"C:\Users\ADMIN\old\ema_backtesting_framework")

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))


def read_csv_no_meta(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def collect_with_answers(input_handler, answers_path: Path):
    """Drive an InputHandler.collect() with the answers file (main.py's own
    choice line excluded)."""
    answers = [
        line
        for line in answers_path.read_text(encoding="utf-8-sig").splitlines()
        if not line.lstrip().startswith("#")
    ][1:]
    feeder = iter(answers)
    real_input = builtins.input

    def fake_input(prompt: str = "") -> str:
        try:
            return next(feeder)
        except StopIteration:
            raise EOFError("answers exhausted")

    builtins.input = fake_input
    try:
        return input_handler().collect()
    finally:
        builtins.input = real_input


class FakeHistoricalRepository:
    """Offline REST stand-in; intraday warm-up must be seeded."""

    def __init__(self, warmup: pd.DataFrame | None = None) -> None:
        self._warmup = warmup if warmup is not None else pd.DataFrame()

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        raise AssertionError("unexpected REST fetch - seed warmup instead")

    def fetch_daily(self, from_date: str, to_date: str, config=None) -> pd.DataFrame:
        if self._warmup.empty:
            return pd.DataFrame(
                columns=["datetime", "open", "high", "low", "close", "volume"]
            )
        df = self._warmup.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        day = df["datetime"].dt.tz_convert("Asia/Kolkata").dt.date
        grouped = (
            df.groupby(day)
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
            )
            .reset_index()
        )
        grouped["datetime"] = pd.to_datetime(grouped["datetime"]).dt.tz_localize(
            "Asia/Kolkata"
        )
        start = pd.Timestamp(from_date).tz_localize("Asia/Kolkata")
        end = pd.Timestamp(to_date).tz_localize("Asia/Kolkata") + pd.Timedelta(days=1)
        return grouped[
            (grouped["datetime"] >= start) & (grouped["datetime"] < end)
        ].reset_index(drop=True)


def run_engine(root_pkg: str, project_root: Path, output_dir: Path) -> dict:
    """Run preset-10 optimization through one engine; return {name: df}."""
    if project_root not in sys.path:
        sys.path.insert(0, str(project_root))

    if root_pkg == "trading_engine":
        prompts = importlib.import_module("trading_engine.prompts.input")
        presets = importlib.import_module("trading_engine.risk.presets")
        optimizer_mod = importlib.import_module("trading_engine.execution.optimizer")
        repo_mod = importlib.import_module("trading_engine.market_data.live_repository")
        store_mod = importlib.import_module("trading_engine.candles.store")
        factory_mod = importlib.import_module("trading_engine.strategies.factory")
        models_mod = importlib.import_module("trading_engine.models")
        tz_mod = importlib.import_module("trading_engine.utils.timezone")
        answers_file = project_root / "config" / "quick_Live_answers.txt"
    else:
        prompts = importlib.import_module("src.ui.input_handler")
        presets = prompts  # RR_PRESETS / apply_preset_feature_overrides live here
        optimizer_mod = importlib.import_module("src.services.timeframe_optimizer")
        repo_mod = importlib.import_module("src.repositories.live_feed_repository")
        store_mod = importlib.import_module("src.services.live_bar_store")
        factory_mod = importlib.import_module("src.factories.strategy_factory")
        models_mod = importlib.import_module("src.models")
        tz_mod = importlib.import_module("src.services.ist_timezone")
        answers_file = project_root / "quick_Live_answers.txt"

    # Freeze the live clock so the forming-bar exclusion matches the recorded
    # session, and pin the recorded warm-up window (the interactive flow
    # derives dates from the real clock, which has moved on since the run).
    frozen_now = pd.Timestamp("2026-12-21 12:26:35").tz_localize(
        "Asia/Kolkata"
    ).to_pydatetime()
    tz_mod.ist_now = lambda: frozen_now

    base_config = collect_with_answers(prompts.InputHandler, answers_file)
    base_config = replace(
        base_config, start_date="2026-12-11", end_date=SESSION_DATE
    )
    _label, _desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = presets.RR_PRESETS["10"]
    cfg = replace(
        base_config,
        use_atr_sl_tp=bool(p_use_atr),
        atr_sl_mult=float(p_sl),
        atr_tp_mult=float(p_tp),
        risk_reward_ratio=float(p_rr),
        high_winrate_mode=bool(p_high_wr),
    )
    cfg = presets.apply_preset_feature_overrides(cfg, "10", live=True)
    cfg = replace(cfg, selected_timeframes=list(models_mod.TimeFrame.optimizer_set()))

    warmup = read_csv_no_meta(FIXTURES / "warmup_1m.csv")
    bars = read_csv_no_meta(FIXTURES / "bars_1m.csv")

    store = store_mod.LiveBarStore(str(output_dir), config=cfg, logger=None)
    repo = repo_mod.LiveFeedRepository(
        historical_repo=FakeHistoricalRepository(warmup),
        bar_store=store,
        config=cfg,
    )
    repo.seed_warmup(warmup, persist=False)
    for row in bars.to_dict(orient="records"):
        store.append_bar(row)

    optimizer = optimizer_mod.TimeframeOptimizer(repo, factory_mod.StrategyFactory())
    summary_df, _top10, trades_by_tf = optimizer.optimize(
        cfg, export_dir=str(output_dir), export_signals=True, export_trades=True,
    )
    assert summary_df is not None and not summary_df.empty, f"{root_pkg}: no summary"

    # Mirror _run_all_presets -> _filter_to_today (today-only live filtering).
    for tf_name, tdf in list(trades_by_tf.items()):
        if tdf is None or tdf.empty:
            continue
        mask = tdf["entry_time"].astype(str).str.startswith(SESSION_DATE)
        trades_by_tf[tf_name] = tdf[mask].reset_index(drop=True).drop_duplicates()
        trades_by_tf[tf_name].to_csv(output_dir / f"trades_{tf_name}.csv", index=False)
        sig_path = output_dir / f"signals_{tf_name}.csv"
        if sig_path.exists():
            sdf = pd.read_csv(sig_path, comment="#")
            if "datetime" in sdf.columns:
                sdf = sdf[
                    sdf["datetime"].astype(str).str.startswith(SESSION_DATE)
                ].reset_index(drop=True)
                sdf.to_csv(sig_path, index=False)

    result: dict = {}
    for tf_name in EQUIVALENT_TFS:
        result[f"signals_{tf_name}"] = read_csv_no_meta(output_dir / f"signals_{tf_name}.csv")
        trades_path = output_dir / f"trades_{tf_name}.csv"
        result[f"trades_{tf_name}"] = (
            read_csv_no_meta(trades_path) if trades_path.exists() else pd.DataFrame()
        )
    return result


def main() -> int:
    original_root = Path(sys.argv[1]) if len(sys.argv) > 1 else ORIGINAL_DEFAULT
    if not (original_root / "src" / "application.py").exists():
        print(f"original project not found at {original_root}")
        return 2

    work = Path(tempfile.mkdtemp(prefix="trandfinder_verify_"))
    try:
        new_dir, old_dir = work / "new", work / "old"
        new_dir.mkdir()
        old_dir.mkdir()

        print("== running extracted engine (trading_engine) ...")
        new_out = run_engine("trading_engine", PROJECT, new_dir)
        print("== running original engine (src) ...")
        old_out = run_engine("src", original_root, old_dir)

        failures = 0
        for key in sorted(new_out):
            a, b = new_out[key], old_out[key]
            # trade_id embeds the per-process session UUID prefix - excluded
            # from equivalence (identical engines still differ there).
            if "trade_id" in a.columns:
                a = a.drop(columns=["trade_id"])
                b = b.drop(columns=["trade_id"])
            if list(a.columns) != list(b.columns):
                print(f"FAIL {key}: column mismatch")
                failures += 1
                continue
            try:
                pd.testing.assert_frame_equal(
                    a.reset_index(drop=True),
                    b.reset_index(drop=True),
                    check_dtype=False,
                    check_exact=False,
                    rtol=1e-9,
                    atol=1e-9,
                )
                print(f"OK   {key} ({len(a)} rows)")
            except AssertionError as exc:
                print(f"FAIL {key}: {exc}")
                failures += 1
        if failures:
            print(f"\n{failures} mismatch(es) - extraction NOT equivalent")
            return 1
        print("\nAll outputs identical: extraction is functionally equivalent.")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
