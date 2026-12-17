"""Integration smoke test: live repository -> TimeframeOptimizer -> reports."""

import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.application import Application
from src.models import BacktestConfig, TimeFrame
from src.services.ist_timezone import IST


class FakeLiveRepository:
    def __init__(self, bars_1m):
        self.bars = bars_1m

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        from src.services.timeframe_optimizer import TimeframeOptimizer
        start = pd.Timestamp(from_date).tz_localize(IST)
        end = pd.Timestamp(to_date).tz_localize(IST) + pd.Timedelta(days=1)
        df = self.bars[(self.bars["datetime"] >= start) & (self.bars["datetime"] < end)]
        df = df.reset_index(drop=True)
        if int(interval) == 1:
            return df
        return TimeframeOptimizer(None, None)._resample(df, f"{int(interval)}min")

    def fetch_daily(self, from_date, to_date, config=None):
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])


def _synthetic_bars(days=2):
    rows = []
    today = datetime.now().date()
    for day_offset in range(days, 0, -1):
        day = today - timedelta(days=day_offset)
        for minute in range(375):
            ts = pd.Timestamp(day).tz_localize(IST) + pd.Timedelta(
                hours=9, minutes=15 + minute
            )
            base = 100.0 + minute * 0.01 + day_offset
            rows.append({
                "datetime": ts,
                "open": base,
                "high": base + 0.5,
                "low": base - 0.5,
                "close": base + 0.2,
                "volume": 1000 + minute,
                "volume_quality": 1.0,
            })
    return pd.DataFrame(rows)


def test_live_iteration_runs_full_pipeline(tmp_path):
    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M1, TimeFrame.M5],
        run_plan="single",
        min_trades_for_ranking=1,
        preset_key="1",
        preset_label="Balanced",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    result = app._run_live_feed_iteration(
        config, FakeLiveRepository(bars), str(tmp_path), 1
    )

    assert result["error"] == ""
    run_dir = result["run_dir"]
    for name in (
        "timeframe_optimization.csv",
        "signals_1min.csv",
        "signals_5min.csv",
        "latest_values.csv",
        "open_positions.csv",
    ):
        assert os.path.isfile(os.path.join(run_dir, name)), name
    assert os.path.isfile(os.path.join(tmp_path, "live_feed_run.log"))
    from src.services.ist_timezone import ist_today
    state_path = os.path.join(str(tmp_path), f"execution_state_{ist_today().isoformat()}.json")
    assert os.path.isfile(state_path)
    import json
    with open(state_path) as fh:
        state = json.load(fh)
    assert set(state) >= {"executed_signals", "open_positions", "closed_positions"}


def test_live_all_presets_iteration(tmp_path):
    import glob

    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)
    out_dir = tmp_path / "all_presets"
    app._run_all_presets(
        config,
        live_mode=True,
        per_scan_side_effects=False,
        base_dir_override=str(out_dir),
        state_dir_override=str(tmp_path),
    )
    assert glob.glob(os.path.join(str(out_dir), "preset_comparison_*.csv"))
    assert os.path.isfile(os.path.join(str(tmp_path), "preset_stability_state_"
                                       + datetime.now().strftime("%Y%m%d") + ".csv"))


def _seed_winner_history(state_dir, winner="1", times_first=None):
    """Seed state files so the stable-winner skip triggers without running
    the warm-up scans that would normally accumulate the #1 tally (the skip
    needs >= STABLE_WINNER_MIN_FIRSTS first-place finishes)."""
    from src.application import STABLE_WINNER_MIN_FIRSTS

    if times_first is None:
        times_first = STABLE_WINNER_MIN_FIRSTS
    today = datetime.now().strftime("%Y%m%d")
    presets = [str(k) for k in range(1, 32) if k != 6]
    rows = [
        {"preset": p, "times_first": times_first if p == winner else 0}
        for p in presets
    ]
    # The stable-winner lookup reads the TOP row of the latest comparison,
    # so the seeded winner must sort first.
    rows.sort(key=lambda r: -int(r["times_first"]))
    hist = os.path.join(str(state_dir), f"preset_winner_history_{today}.csv")
    pd.DataFrame(rows).to_csv(hist, index=False)
    comp = os.path.join(str(state_dir), "preset_comparison_seed.csv")
    pd.DataFrame([
        {**r, "label": f"P{r['preset']}"} for r in rows
    ]).to_csv(comp, index=False)


def test_stable_winner_skip_can_be_disabled(tmp_path, monkeypatch):
    """With a STABLE_WINNER_MIN_FIRSTS-x #1 stable winner the skip optimization
    runs only 3 presets; LIVE_SKIP_PRESETS_ENABLED=false (or config
    stable_winner_skip_enabled=False) restores the full preset sweep."""
    import glob

    # The framework's Config._load_env_files() may have loaded a real .env
    # (e.g. LIVE_SKIP_PRESETS_ENABLED=false) into os.environ during other
    # tests - clear it so the default (config attr) governs this test.
    monkeypatch.delenv("LIVE_SKIP_PRESETS_ENABLED", raising=False)
    monkeypatch.delenv("LIVE_SKIP_MIN_FIRSTS", raising=False)

    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)
    _seed_winner_history(tmp_path)

    def run_scan(scan_dir_name):
        out_dir = tmp_path / scan_dir_name
        app._run_all_presets(
            config,
            live_mode=True,
            per_scan_side_effects=False,
            base_dir_override=str(out_dir),
            state_dir_override=str(tmp_path),
        )
        files = sorted(glob.glob(os.path.join(str(out_dir), "preset_comparison_*.csv")))
        assert files, "no comparison CSV written"
        return pd.read_csv(files[-1], comment="#")

    # Default: stable winner (preset 1) + top 2 runners-up only.
    df = run_scan("scan_default")
    assert len(df) == 3

    # Env override: every preset runs again.
    monkeypatch.setenv("LIVE_SKIP_PRESETS_ENABLED", "false")
    df = run_scan("scan_env_off")
    assert len(df) > 3
    assert set(df["preset"].astype(str)) >= {"1", "14", "31"}

    # Config attribute override works too (no env var).
    from dataclasses import replace as _replace
    monkeypatch.delenv("LIVE_SKIP_PRESETS_ENABLED", raising=False)
    config = _replace(config, stable_winner_skip_enabled=False)
    df = run_scan("scan_attr_off")
    assert len(df) > 3
    assert set(df["preset"].astype(str)) >= {"1", "14", "31"}


def test_execution_state_ledger_keeps_published_opens(tmp_path):
    """A position published as open stays in execution_state across scans
    until an explicit close appears - it never vanishes because the winner
    preset flipped or the re-simulation changed."""
    import json

    from src.services.ist_timezone import ist_today

    day = ist_today()
    state_path = tmp_path / f"execution_state_{day.isoformat()}.json"
    prev = {
        "executed_signals": [],
        "open_positions": [
            {
                "direction": "BUY", "quantity": 1, "entry_price": 25931.25,
                "entry_time": "2026-12-11 14:11:00", "pattern": "Breakout",
                "label": "Ultra Tight Scalp", "best_tf": "1min",
                "stop_loss": None, "target": None, "unrealized_pnl": 0.0,
                "created_at": "2026-12-11 14:11:00",
            }
        ],
        "closed_positions": [],
        "realized_pnl": 0.0, "win_count": 0, "loss_count": 0, "order_count": 1,
        "signal_info": {},
    }
    state_path.write_text(json.dumps(prev))

    export_dir = tmp_path / "run"
    export_dir.mkdir()
    pd.DataFrame(columns=[
        "timeframe", "trade_id", "entry_time", "entry_price", "quantity",
        "trade_type", "exit_time", "exit_price", "pnl", "pnl_pct", "mfe",
        "mae", "mfe_pct", "mae_pct", "pattern", "reason", "breakeven_used",
        "trailing_stop_hit", "corrupted", "is_warmup", "entry_slippage_pct",
        "exit_slippage_pct", "total_slippage_pnl",
    ]).to_csv(export_dir / "trades_1min.csv", index=False)

    winner = {
        "preset": "1", "label": "Balanced (recommended)", "best_tf": "1min",
        "smoothed_score": 0.0, "profit_factor": 0.0, "total_pnl": 0.0,
        "export_dir": str(export_dir),
    }
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                         end_date="2026-01-02")
    Application()._write_backtest_execution_state(
        str(export_dir), day, config=cfg, winner=winner, state_dir=str(tmp_path))

    new_state = json.loads(state_path.read_text())
    opens = new_state["open_positions"]
    assert any(
        p.get("entry_time") == "2026-12-11 14:11:00"
        and abs(float(p.get("entry_price", 0)) - 25931.25) < 1e-9
        for p in opens
    ), f"published open position was dropped: {opens}"


def test_stale_open_positions_not_published_in_live_mode(tmp_path):
    """Live mode: open positions whose entry fired more than
    live_feed_open_max_age_minutes ago are not published to execution_state
    (a newly promoted winner brings its whole-day simulation with it)."""
    import json
    from datetime import timedelta

    from src.services.ist_timezone import ist_today

    day = ist_today()
    app = Application()
    now_naive = app._now().replace(tzinfo=None)
    recent = (now_naive - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
    old = (now_naive - timedelta(minutes=90)).strftime("%Y-%m-%d %H:%M:%S")

    export_dir = tmp_path / "run"
    export_dir.mkdir()
    pd.DataFrame([
        ["1min", "t1", old, 25800.0, 1, "SELL", "", "", "", "SELL"],
        ["1min", "t2", recent, 25790.0, 1, "BUY", "", "", "", "BUY"],
    ], columns=[
        "timeframe", "trade_id", "entry_time", "entry_price", "quantity",
        "trade_type", "exit_time", "exit_price", "pnl", "reason",
    ]).to_csv(export_dir / "trades_1min.csv", index=False)

    winner = {
        "preset": "1", "label": "Balanced (recommended)", "best_tf": "1min",
        "smoothed_score": 0.0, "profit_factor": 0.0, "total_pnl": 0.0,
        "export_dir": str(export_dir),
    }
    # Signal rows: one stale (same 90-min-old timestamp), one fresh.
    pd.DataFrame([
        [old + "+05:30", -1, 25800.0],
        [recent + "+05:30", 1, 25790.0],
    ], columns=["datetime", "signal", "entry_price"]).to_csv(
        export_dir / "signals_1min.csv", index=False)
    # A recent closed trade so the ledger realized pnl is non-zero.
    pd.DataFrame([
        ["1min", "t3", recent, 25790.0, 1, "BUY",
         (now_naive - timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S"),
         25800.0, 10.0, "Target"],
    ], columns=[
        "timeframe", "trade_id", "entry_time", "entry_price", "quantity",
        "trade_type", "exit_time", "exit_price", "pnl", "reason",
    ]).to_csv(export_dir / "trades_1min.csv", mode="a", header=False, index=False)

    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02",
        live_feed_enabled=True, live_feed_open_max_age_minutes=10,
    )
    app._write_backtest_execution_state(
        str(export_dir), day, config=cfg, winner=winner, state_dir=str(tmp_path))

    state = json.loads((tmp_path / f"execution_state_{day.isoformat()}.json").read_text())
    published = [p.get("entry_time") for p in state["open_positions"]]
    assert recent in published, f"fresh open was not published: {published}"
    assert old not in published, f"stale open was published: {published}"

    # executed_signals: stale signal rows are filtered out too.
    sig_keys = [e.get("key") for e in state["executed_signals"]]
    assert any(recent[:16] in k for k in sig_keys), f"fresh signal missing: {sig_keys}"
    assert not any(old[:16] in k for k in sig_keys), f"stale signal present: {sig_keys}"

    # signal_info.total_pnl mirrors the ledger realized pnl, not stale stats.
    assert state["signal_info"]["total_pnl"] == 10.0
    assert all(e["total_pnl"] == 10.0 for e in state["executed_signals"])

    # Disabled filter (<=0): the old open IS published (legacy behaviour).
    cfg0 = BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-01-02",
        live_feed_enabled=True, live_feed_open_max_age_minutes=0,
    )
    app._write_backtest_execution_state(
        str(export_dir), day, config=cfg0, winner=winner, state_dir=str(tmp_path))
    state0 = json.loads((tmp_path / f"execution_state_{day.isoformat()}.json").read_text())
    published0 = [p.get("entry_time") for p in state0["open_positions"]]
    assert old in published0


def test_early_execution_state_write_after_stable_winner(tmp_path, monkeypatch):
    """With a stable winner, its execution state is written as soon as its
    row completes - before the rest of the full sweep - so the live bridge
    sees exits within seconds of bar close instead of after all presets."""
    monkeypatch.setenv("LIVE_SKIP_PRESETS_ENABLED", "false")
    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)
    _seed_winner_history(tmp_path, winner="14")

    from src.services.timeframe_optimizer import TimeframeOptimizer as _TO
    original_optimize = _TO.optimize
    state = {"optimize_calls": 0, "writes": []}

    def counting_optimize(self, *args, **kwargs):
        state["optimize_calls"] += 1
        return original_optimize(self, *args, **kwargs)

    monkeypatch.setattr(_TO, "optimize", counting_optimize)

    original_write = app._write_backtest_execution_state

    def spy_write(*args, **kwargs):
        state["writes"].append({
            "winner": (kwargs.get("winner") or {}).get("preset"),
            "optimize_calls_so_far": state["optimize_calls"],
        })
        return original_write(*args, **kwargs)

    monkeypatch.setattr(app, "_write_backtest_execution_state", spy_write)

    app._run_all_presets(
        config,
        live_mode=True,
        per_scan_side_effects=False,
        base_dir_override=str(tmp_path / "scan"),
        state_dir_override=str(tmp_path),
    )

    assert state["writes"], "no execution-state write happened"
    # First write: the stable winner, immediately after its own row.
    assert state["writes"][0]["winner"] == "14"
    assert state["writes"][0]["optimize_calls_so_far"] == 1
    # The rest of the sweep still ran afterwards.
    assert state["optimize_calls"] > 1


def test_live_all_presets_iteration_writes_execution_state(tmp_path, monkeypatch):
    from src.services.ist_timezone import ist_today

    # Gate disabled so this plumbing test does not depend on synthetic edge.
    monkeypatch.setenv("LIVE_MIN_PROFIT_FACTOR", "0")
    monkeypatch.setenv("LIVE_MIN_SMOOTHED_SCORE", "0")
    bars = _synthetic_bars()
    config = BacktestConfig(
        symbol="NIFTY",
        start_date=str(bars["datetime"].min().date()),
        end_date=str(bars["datetime"].max().date()),
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=[TimeFrame.M15],
        run_plan="gradual",
        run_all_presets=True,
        min_trades_for_ranking=1,
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    app = Application()
    app.container._live_feed_repository = FakeLiveRepository(bars)
    result = app._run_live_feed_iteration(config, FakeLiveRepository(bars), str(tmp_path), 1)

    assert result["error"] == ""
    assert os.path.isfile(
        os.path.join(str(tmp_path), f"execution_state_{ist_today().isoformat()}.json")
    )


def test_trigger_bar_alignment():
    cfg = BacktestConfig(symbol="NIFTY", start_date="2026-11-09", end_date="2026-11-10")
    ts = lambda hhmm: pd.Timestamp(f"2026-11-10 {hhmm}").tz_localize(IST)

    assert Application._is_live_trigger_bar(ts("09:15"), 1, cfg) is True
    assert Application._is_live_trigger_bar(ts("09:19"), 5, cfg) is True
    assert Application._is_live_trigger_bar(ts("09:20"), 5, cfg) is False
    assert Application._is_live_trigger_bar(ts("09:29"), 15, cfg) is True
    assert Application._is_live_trigger_bar(ts("09:30"), 15, cfg) is False
def test_exec_state_clears_stale_open_positions(tmp_path):
    """Stale execution files must never keep showing a phantom open
    position: when the helper is called it clears open_positions but keeps
    the closed-position history."""
    import json

    path = os.path.join(str(tmp_path), "execution_state_2026-12-01.json")
    data = {
        "open_positions": [{"direction": "BUY", "entry_price": 26076.3,
                            "created_at": "2026-12-01 09:30:00"}],
        "closed_positions": [{"direction": "BUY", "exit_reason": "Stop loss"}],
        "realized_pnl": -112.3,
    }
    with open(path, "w") as f:
        json.dump(data, f)

    assert Application._exec_state_clear_stale_open(path) is True
    with open(path) as f:
        reloaded = json.load(f)
    assert reloaded["open_positions"] == []
    assert len(reloaded["closed_positions"]) == 1  # history preserved

    # Second call: nothing open left -> no rewrite.
    assert Application._exec_state_clear_stale_open(path) is False

    # Missing file -> False.
    assert Application._exec_state_clear_stale_open(
        os.path.join(str(tmp_path), "nope.json")) is False


def _exec_state_file(tmp_path, day):
    return os.path.join(str(tmp_path), f"execution_state_{day.isoformat()}.json")


def _write_exec_state(path, open_positions=(), closed_positions=()):
    import json
    data = {
        "open_positions": list(open_positions),
        "closed_positions": list(closed_positions),
        "realized_pnl": 0.0,
    }
    with open(path, "w") as f:
        json.dump(data, f)


def test_exec_state_ledger_end_to_end(tmp_path):
    """_write_backtest_execution_state is a persistent ledger: published open
    positions survive across scans (no-winner scans leave the file untouched,
    a winner with no trades carries the previous opens forward) and only an
    explicit matching close removes them."""
    import json
    from datetime import date as _date

    app = Application()
    day = _date(2026, 12, 1)
    state_path = _exec_state_file(tmp_path, day)
    config = BacktestConfig(symbol="NIFTY", start_date="2026-11-25",
                            end_date="2026-12-01")

    # --- Scenario A: no winner -> file untouched, opens preserved.
    _write_exec_state(state_path, open_positions=[{
        "direction": "BUY", "entry_price": 26076.3,
        "entry_time": "2026-12-01 09:30:00", "label": "Legacy RR=2",
        "best_tf": "5min", "created_at": "2026-12-01 09:30:00",
    }], closed_positions=[{"direction": "BUY", "exit_reason": "Stop loss"}])
    app._write_backtest_execution_state(
        str(tmp_path), day, config, winner=None, state_dir=str(tmp_path))
    with open(state_path) as f:
        after = json.load(f)
    assert len(after["open_positions"]) == 1                # kept, not cleared
    assert len(after["closed_positions"]) == 1              # history kept

    # --- Scenario B: winner exists but has no trades -> opens carried forward.
    _write_exec_state(state_path, open_positions=[{
        "direction": "BUY", "entry_price": 26076.3,
        "entry_time": "2026-12-01 09:30:00", "label": "Legacy RR=2",
        "best_tf": "5min",
    }])
    empty_dir = os.path.join(str(tmp_path), "no_trades")
    os.makedirs(empty_dir, exist_ok=True)
    app._write_backtest_execution_state(
        str(tmp_path), day, config,
        winner={"export_dir": empty_dir, "best_tf": "5min",
                "label": "Legacy RR=2", "preset": "4"},
        state_dir=str(tmp_path))
    with open(state_path) as f:
        after = json.load(f)
    assert len(after["open_positions"]) == 1                # carried forward

    # --- Scenario C: winner with a closed trade -> normal overwrite.
    # The closed trade matches the carried open's key, so the open is
    # dropped and the close is recorded.
    trade_dir = os.path.join(str(tmp_path), "trades")
    os.makedirs(trade_dir, exist_ok=True)
    with open(os.path.join(trade_dir, "trades_5min.csv"), "w") as f:
        f.write(
            "trade_type,entry_price,pnl,exit_time,exit_price,quantity,"
            "entry_time,pattern,reason\n"
            "BUY,26076.3,-109.95,2026-12-01 10:05:00,25964.0,1,"
            "2026-12-01 09:30:00,Breakout,Stop loss\n"
        )
    app._write_backtest_execution_state(
        str(tmp_path), day, config,
        winner={"export_dir": trade_dir, "best_tf": "5min",
                "label": "Legacy RR=2", "preset": "4",
                "smoothed_score": 1.0, "profit_factor": 1.0, "total_pnl": 1.0},
        state_dir=str(tmp_path))
    with open(state_path) as f:
        after = json.load(f)
    assert len(after["closed_positions"]) == 1
    assert after["open_positions"] == []                    # matched close removed it
    closed = after["closed_positions"][0]
    assert closed["exit_reason"] == "Stop loss"
    assert closed["exit_time"] == "2026-12-01 10:05:00"
    assert closed["entry_price"] == 26076.3
