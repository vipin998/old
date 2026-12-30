"""Acceptance tests for the errors-log remediation contract.

Covers the cases pinned in ``impromentDocs/__Download errorslogs.md__.md``:
trailing-stop typing at the config boundary, typed task outcomes (no silent
zero-profit masquerading), NO_VALID_TIMEFRAME/PARTIAL sweep finalization with
exits-only execution state, and atomic CSV exports with bounded retry +
manifest validation.
"""

from __future__ import annotations

import json
import math
import os
import threading
from datetime import date

import pandas as pd
import pytest

from trading_engine.engine import Application
from trading_engine.models import BacktestConfig, TaskStatus
from trading_engine.models.task_status import (
    SWEEP_STATUS_NO_VALID_TIMEFRAME,
    SWEEP_STATUS_OK,
    SWEEP_STATUS_PARTIAL,
    summarize_summary_statuses,
)
from trading_engine.engine.winner_selection import filter_failed_task_rows
from trading_engine.utils.guards import (
    parse_trail_after,
    parse_trailing_pct,
)
from trading_engine.storage import session as session_mod
from trading_engine.storage.session import (
    ExportWriteError,
    publish_export_manifest,
    verify_export_manifest,
    write_csv_with_metadata,
)

# ---------------------------------------------------------------------------
# P0: trailing-stop typing (contract section 3)
# ---------------------------------------------------------------------------


class TestParseTrailAfter:
    def test_numeric_string(self):
        assert parse_trail_after("2.0") == 2.0

    def test_float(self):
        assert parse_trail_after(2.0) == 2.0

    def test_zero_is_valid(self):
        assert parse_trail_after(0) == 0.0

    def test_none_uses_default(self):
        assert parse_trail_after(None, default=0.5) == 0.5
        assert parse_trail_after("", default=0.5) == 0.5

    def test_bad_string_rejected(self):
        with pytest.raises(ValueError):
            parse_trail_after("bad")

    def test_nan_rejected(self):
        with pytest.raises(ValueError):
            parse_trail_after(float("nan"))

    def test_infinity_rejected(self):
        with pytest.raises(ValueError):
            parse_trail_after(float("inf"))

    def test_bool_rejected(self):
        with pytest.raises(ValueError):
            parse_trail_after(True)

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            parse_trail_after(-0.1)

    def test_parse_trailing_pct_bool_rejected(self):
        with pytest.raises(ValueError):
            parse_trailing_pct(True, field="trail_distance_pct")


class TestInvalidTrailingPresetMarkedConfigInvalid:
    def _preset_cfg(self, trail_value):
        cfg = BacktestConfig(
            symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-24",
            trailing_stop={
                "enabled": True,
                "trail_after_profit_pct": trail_value,
                "trail_distance_pct": 0.3,
            },
        )
        return cfg

    def test_bad_trail_after_marks_preset_config_invalid(self):
        from trading_engine.execution.preset_runner import build_preset_config
        from trading_engine.utils.validation import validate_config

        cfg = self._preset_cfg("bad")
        with pytest.raises(ValueError):
            build_preset_config(
                cfg, "33", "Trend Runner", "desc", 1.0, 2.0, 2.0,
                True, False, live_mode=False,
            )

    def test_valid_trail_after_passes_validation(self):
        from trading_engine.utils.validation import validate_config

        cfg = self._preset_cfg("2.0")
        issues = validate_config(cfg)
        trailing_errors = [
            e for e in issues.errors
            if "trail" in e.message.lower() or "trail" in (e.param or "").lower()
        ]
        assert trailing_errors == []


# ---------------------------------------------------------------------------
# Typed task outcomes (contract section 7)
# ---------------------------------------------------------------------------


class TestTypedTaskOutcomes:
    def test_summarize_all_failed_is_no_valid_timeframe(self):
        summary = pd.DataFrame([
            {"timeframe": "4h", "status": "INSUFFICIENT_DATA",
             "error_code": "WARMUP_SHORT"},
            {"timeframe": "1h", "status": "INSUFFICIENT_DATA",
             "error_code": "WARMUP_SHORT"},
        ])
        outcome = summarize_summary_statuses(summary)
        assert outcome["status"] == SWEEP_STATUS_NO_VALID_TIMEFRAME
        assert set(outcome["failed_timeframes"]) == {"4h", "1h"}
        assert outcome["ok_timeframes"] == []

    def test_summarize_mixed_is_partial(self):
        summary = pd.DataFrame([
            {"timeframe": "1min", "status": "OK", "error_code": ""},
            {"timeframe": "4h", "status": "INSUFFICIENT_DATA",
             "error_code": "WARMUP_SHORT"},
        ])
        outcome = summarize_summary_statuses(summary)
        assert outcome["status"] == SWEEP_STATUS_PARTIAL
        assert outcome["ok_timeframes"] == ["1min"]

    def test_summarize_all_ok(self):
        summary = pd.DataFrame([
            {"timeframe": "1min", "status": "OK", "error_code": ""},
        ])
        assert summarize_summary_statuses(summary)["status"] == SWEEP_STATUS_OK

    def test_filter_failed_task_rows(self):
        df = pd.DataFrame([
            {"preset": "1", "task_status": "OK"},
            {"preset": "2", "task_status": "EXPORT_FAILED"},
            {"preset": "3", "task_status": "INSUFFICIENT_DATA"},
            {"preset": "4", "task_status": "CONFIG_INVALID"},
        ])
        kept = filter_failed_task_rows(df)
        assert kept["preset"].tolist() == ["1"]

    def test_filter_legacy_frame_untouched(self):
        df = pd.DataFrame([{"preset": "1", "status": "ACTIVE"}])
        assert filter_failed_task_rows(df).equals(df)

    def test_preset_failure_record_is_typed(self):
        app = Application()
        results = []
        app._record_preset_failure(
            "7", "Reversal", "desc", TaskStatus.INSUFFICIENT_DATA, "17 < 30 bars",
            str("exports/p7"), results,
            error_code="WARMUP_SHORT", traceback_id="tb-1",
            failed_timeframes=["4h"],
        )
        row = results[0]
        assert row["task_status"] == "INSUFFICIENT_DATA"
        assert row["failed"] is True
        assert row["failed_timeframes"] == "4h"
        assert row["error_code"] == "WARMUP_SHORT"
        assert row["traceback_id"] == "tb-1"
        # Failed rows never survive the ranking filter.
        assert filter_failed_task_rows(pd.DataFrame([row])).empty


# ---------------------------------------------------------------------------
# Sweep finalization: NO_VALID_TIMEFRAME / PARTIAL (contract sections 2, 5, 7)
# ---------------------------------------------------------------------------


class TestSweepFinalizeNoValidTimeframe:
    def test_no_rankable_results_exits_only_and_manifest(self, tmp_path):
        app = Application()
        results = []
        app._record_preset_failure(
            "1", "Preset1", "d", TaskStatus.INSUFFICIENT_DATA,
            "17 bars < 30 required", str(tmp_path / "run" / "p1"), results,
            error_code="WARMUP_SHORT", failed_timeframes=["4h"],
        )
        app._finalize_preset_sweep(
            results, [], self._cfg(), live_mode=False,
            per_day_date=date(2026, 12, 24),
            per_scan_side_effects=False,
            base_dir=str(tmp_path / "run"), state_dir=str(tmp_path),
            meta={"expected_presets": ["1", "2"], "skipped_presets": [],
                  "aliases": {}},
        )
        manifest_path = tmp_path / "sweep_manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["status"] == SWEEP_STATUS_NO_VALID_TIMEFRAME
        assert manifest["entries_allowed"] is False
        assert manifest["winner"] == ""
        assert manifest["missing_presets"] == ["2"]
        assert manifest["failed_presets"][0]["error_code"] == "WARMUP_SHORT"
        assert manifest["failed_presets"][0]["failed_timeframes"] == ["4h"]

        # Exits-only execution state published; entries blocked.
        state_path = tmp_path / "execution_state_2026-12-24.json"
        assert state_path.exists()
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert state["partial"] is True
        assert state["no_valid_timeframe"] is True
        assert state["open_positions"] == []
        assert state["closed_positions"] == []

    def test_partial_sweep_never_promotes_winner(self, tmp_path, monkeypatch):
        app = Application()
        ok_row = {
            "preset": "1", "label": "Preset1", "best_tf": "1min",
            "win_rate_pct": 60.0, "total_trades": 5, "total_pnl": 100.0,
            "total_closed_pnl": 80.0, "profit_factor": 1.5,
            "export_dir": str(tmp_path / "run" / "p1"),
            "_stability_metrics": {"closed_trades": 5},
            "_history_metrics": {}, "_has_open_positions": False,
            "task_status": "OK", "failed": False, "partial": False,
        }
        results = [dict(ok_row)]
        app._record_preset_failure(
            "2", "Preset2", "d", TaskStatus.EXPORT_FAILED, "manifest mismatch",
            str(tmp_path / "run" / "p2"), results, error_code="EXPORT_FAILED",
        )
        monkeypatch.setattr(
            app, "_apply_stability_engine_to_results",
            lambda results, base_dir, live_mode, **kw: pd.DataFrame(
                [dict(ok_row, times_first=0)]
            ),
        )
        monkeypatch.setattr(app, "_write_comparison_csv_with_boundaries",
                            lambda *a, **k: None)
        monkeypatch.setattr(app, "_print_active_signal_table",
                            lambda *a, **k: None)
        app._finalize_preset_sweep(
            results, [], self._cfg(), live_mode=True, per_day_date=None,
            per_scan_side_effects=False,
            base_dir=str(tmp_path / "run"), state_dir=str(tmp_path),
            meta={"expected_presets": ["1", "2"], "skipped_presets": [],
                  "aliases": {}},
        )
        manifest = json.loads(
            (tmp_path / "sweep_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["status"] == SWEEP_STATUS_PARTIAL
        assert manifest["entries_allowed"] is False
        # The rankable preset stays a candidate but is NOT promoted to winner.
        assert manifest["winner_candidate"] == "1"
        assert manifest["winner"] == ""
        assert manifest["failed_presets"][0]["preset"] == "2"

    @staticmethod
    def _cfg() -> BacktestConfig:
        return BacktestConfig(
            symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-24",
        )


class TestExitsOnlyStatePreservesLedger:
    def test_exits_only_preserves_open_positions(self, tmp_path):
        from datetime import date as _date

        app = Application()
        state_dir = str(tmp_path)
        prev = {
            "executed_signals": [],
            "open_positions": [{
                "direction": "BUY", "quantity": 1, "entry_price": 25600.0,
                "entry_time": "2026-12-24 09:45:00", "preset": "33",
                "best_tf": "5min", "label": "Trend Runner", "pattern": "Pin Bar",
                "trade_id": "2026-12-24 09:45:00|33|5min|BUY",
            }],
            "closed_positions": [],
            "realized_pnl": 0.0, "win_count": 0, "loss_count": 0,
            "order_count": 1,
            "signal_info": {"preset": "33", "label": "Trend Runner",
                            "best_tf": "5min"},
            "promotion_history": [], "write_count": 3,
            "partial": False,
        }
        os.makedirs(state_dir, exist_ok=True)
        with open(os.path.join(state_dir, "execution_state_2026-12-24.json"),
                  "w", encoding="utf-8") as handle:
            json.dump(prev, handle)
        path = app._write_backtest_execution_state(
            state_dir, _date(2026, 12, 24), self._cfg(), winner=None,
            state_dir=state_dir, partial=True, no_valid_timeframe=True,
        )
        assert path is not None
        state = json.loads(
            open(os.path.join(state_dir, "execution_state_2026-12-24.json"),
                 encoding="utf-8").read()
        )
        assert state["partial"] is True
        assert state["no_valid_timeframe"] is True
        assert len(state["open_positions"]) == 1
        assert state["open_positions"][0]["preset"] == "33"
        assert state["signal_info"]["preset"] == "33"
        assert state["write_count"] == 4

    @staticmethod
    def _cfg() -> BacktestConfig:
        return BacktestConfig(
            symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-24",
        )


# ---------------------------------------------------------------------------
# Atomic CSV exports, retry and manifest (contract sections 5, 6)
# ---------------------------------------------------------------------------


class TestAtomicExport:
    def test_retries_transient_sharing_violation(self, tmp_path, monkeypatch):
        dest = tmp_path / "out" / "signals_1min.csv"
        calls = {"n": 0}
        real_replace = os.replace

        def flaky_replace(src, dst):
            calls["n"] += 1
            if calls["n"] <= 2:
                err = PermissionError(13, "sharing violation")
                err.winerror = 32
                raise err
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", flaky_replace)
        session_mod._atomic_export(
            str(dest), lambda h: h.write("a,b\n1,2\n"),
            owner_task="p1:1min:csv", retry_delays=(0.0, 0.0),
        )
        assert calls["n"] == 3
        assert dest.read_text(encoding="utf-8") == "a,b\n1,2\n"

    def test_permanent_acl_fails_fast_preserves_previous(self, tmp_path,
                                                         monkeypatch):
        dest = tmp_path / "signals_1min.csv"
        dest.write_text("previous-good", encoding="utf-8")

        def deny(src, dst):
            err = PermissionError(13, "access denied")
            err.winerror = 5
            raise err

        monkeypatch.setattr(os, "replace", deny)
        with pytest.raises(ExportWriteError) as exc_info:
            session_mod._atomic_export(
                str(dest), lambda h: h.write("new"),
                owner_task="p1:1min:csv",
            )
        assert exc_info.value.attempts == 1
        assert dest.read_text(encoding="utf-8") == "previous-good"
        assert list(tmp_path.glob("*.tmp")) == []

    def test_interrupted_write_cleans_temp(self, tmp_path):
        dest = tmp_path / "signals_1min.csv"
        dest.write_text("previous-good", encoding="utf-8")

        def boom(handle):
            handle.write("partial")
            raise RuntimeError("interrupted")

        with pytest.raises(RuntimeError):
            session_mod._atomic_export(str(dest), boom, owner_task="t")
        assert dest.read_text(encoding="utf-8") == "previous-good"
        assert list(tmp_path.glob("*.tmp")) == []

    def test_concurrent_writers_no_partial_csv(self, tmp_path):
        errors: list = []

        def writer(n):
            try:
                path = tmp_path / f"signals_{n}.csv"
                write_csv_with_metadata(
                    str(path),
                    pd.DataFrame({"a": range(n + 1), "b": ["x"] * (n + 1)}),
                    add_metadata=False, owner_task=f"w{n}",
                )
            except Exception as exc:  # pragma: no cover - failure reporting
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert errors == []
        for n in range(12):
            frame = pd.read_csv(tmp_path / f"signals_{n}.csv", comment="#")
            assert len(frame) == n + 1


class TestExportManifest:
    def test_required_missing_fails_and_optional_not_generated(self, tmp_path):
        manifest = publish_export_manifest(
            str(tmp_path),
            preset_id="7", timeframe="1min",
            required_files=[str(tmp_path / "signals_1min.csv")],
            optional_files=[str(tmp_path / "trades_1min.csv")],
        )
        assert manifest["status"] == "FAILED"
        assert manifest["files"]["signals_1min.csv"]["status"] == "MISSING"
        assert manifest["files"]["trades_1min.csv"]["status"] == "NOT_GENERATED"

        ok, errors, _ = verify_export_manifest(str(tmp_path))
        assert ok is False
        assert any("missing" in e for e in errors)

    def test_manifest_ok_then_tamper_detected(self, tmp_path):
        path = tmp_path / "signals_1min.csv"
        frame = pd.DataFrame({"a": [1, 2, 3]})
        write_csv_with_metadata(str(path), frame, add_metadata=False,
                                owner_task="p1:1min")
        manifest = publish_export_manifest(
            str(tmp_path), preset_id="1", timeframe="1min",
            required_files=[str(path)],
            expected_rows={"signals_1min.csv": 3},
        )
        assert manifest["status"] == "OK"
        ok, errors, _ = verify_export_manifest(str(tmp_path))
        assert ok is True, errors

        # Replay restart / external tamper: content changes underneath.
        path.write_text("a\n1\n2\n", encoding="utf-8")
        ok, errors, _ = verify_export_manifest(str(tmp_path))
        assert ok is False
        assert any("mismatch" in e for e in errors)

    def test_manifest_row_count_mismatch_fails(self, tmp_path):
        path = tmp_path / "signals_1min.csv"
        write_csv_with_metadata(
            str(path), pd.DataFrame({"a": [1, 2]}), add_metadata=False,
        )
        manifest = publish_export_manifest(
            str(tmp_path), preset_id="1", timeframe="1min",
            required_files=[str(path)],
            expected_rows={"signals_1min.csv": 5},
        )
        assert manifest["status"] == "FAILED"
        assert manifest["files"]["signals_1min.csv"]["status"] == "MISMATCH"
