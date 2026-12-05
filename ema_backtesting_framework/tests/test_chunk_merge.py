"""
Unit tests for parallel chunk fetch reassembly and merge integrity.

Scenarios:
  - out-of-order chunk completion is reassembled by chunk index
  - sort-after-merge guarantees a monotonic, in-order DataFrame
  - overlap dedup removes duplicate bars at chunk boundaries
  - missing chunk policy: skip / abort / retry
"""
import os
import sys
import time

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories.dhan_repository import DhanRepository, NonRetryableDhanError


class _Config:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _make_repo(max_retries=2, max_concurrency=4):
    repo = object.__new__(DhanRepository)
    repo.max_concurrency = max_concurrency
    repo.max_retries = max_retries
    return repo


def _frame(start, n_bars):
    idx = pd.date_range(start, periods=n_bars, freq="1min")
    return pd.DataFrame({
        "datetime": idx,
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 1.0,
        "volume": 1.0,
    })


class TestChunkMerge:

    def test_reassembles_by_chunk_index_not_completion_order(self):
        chunks = [("2024-01-01", "2024-01-07"),
                  ("2024-01-08", "2024-01-14"),
                  ("2024-01-15", "2024-01-21")]
        frames = {
            0: _frame("2024-01-01 09:15", 3),
            1: _frame("2024-01-08 09:15", 3),
            2: _frame("2024-01-15 09:15", 3),
        }

        def fetch(a, b):
            # Make chunk 2 complete first and chunk 0 last.
            if a.startswith("2024-01-15"):
                time.sleep(0.0)
            elif a.startswith("2024-01-08"):
                time.sleep(0.03)
            else:
                time.sleep(0.06)
            return frames[[i for i, (x, _) in enumerate(chunks) if x == a][0]]

        repo = _make_repo()
        ordered, missing = repo._run_parallel(fetch, chunks)

        assert missing == []
        assert list(ordered.keys()) == [0, 1, 2]

        df = repo._assemble_chunks(ordered, missing, 1, None)
        assert df["datetime"].is_monotonic_increasing
        assert df["datetime"].iloc[0] == pd.Timestamp("2024-01-01 09:15")
        assert df["datetime"].iloc[-1] == pd.Timestamp("2024-01-15 09:17")

    def test_sort_after_merge_fixes_out_of_order_frames(self):
        # Chunk 2 (later dates) placed before chunk 0 in the ordered dict.
        ordered = {
            2: _frame("2024-01-15 09:15", 3),
            0: _frame("2024-01-01 09:15", 3),
            1: _frame("2024-01-08 09:15", 3),
        }
        repo = _make_repo()
        df = repo._assemble_chunks(ordered, [], 1, _Config(chunk_sort_after_merge=True))
        assert df["datetime"].is_monotonic_increasing
        assert df["datetime"].iloc[0] == pd.Timestamp("2024-01-01 09:15")

    def test_overlap_dedup_keeps_first(self):
        ordered = {
            0: _frame("2024-01-01 09:15", 3),   # 09:15, 09:16, 09:17
            1: _frame("2024-01-01 09:17", 3),   # 09:17 (dup), 09:18, 09:19
        }
        repo = _make_repo()
        df = repo._assemble_chunks(ordered, [], 1, _Config(chunk_overlap_dedup=True))
        assert df["datetime"].is_unique
        assert len(df) == 5

    def test_missing_chunk_skip_policy(self):
        chunks = [("a", "b"), ("c", "d"), ("e", "f")]
        frames = {
            0: _frame("2024-01-01 09:15", 2),
            1: _frame("2024-01-02 09:15", 2),
            2: _frame("2024-01-03 09:15", 2),
        }

        def fetch(a, b):
            if a == "c":
                raise RuntimeError("boom")
            return frames[[i for i, (x, _) in enumerate(chunks) if x == a][0]]

        repo = _make_repo()
        ordered, missing = repo._run_parallel(fetch, chunks, config=_Config(chunk_missing_policy="skip"))
        assert missing == [1]
        df = repo._assemble_chunks(ordered, missing, 1, _Config(chunk_missing_policy="skip"))
        assert len(df) == 4

    def test_missing_chunk_abort_policy(self):
        chunks = [("a", "b"), ("c", "d")]

        def fetch(a, b):
            raise RuntimeError("boom")

        repo = _make_repo()
        with pytest.raises(RuntimeError):
            repo._run_parallel(fetch, chunks, config=_Config(chunk_missing_policy="abort"))

    def test_missing_chunk_retry_policy(self):
        chunks = [("a", "b"), ("c", "d")]
        frames = {
            0: _frame("2024-01-01 09:15", 2),
            1: _frame("2024-01-02 09:15", 2),
        }
        calls = {"c": 0}

        def fetch(a, b):
            if a == "c":
                calls["c"] += 1
                if calls["c"] == 1:
                    raise RuntimeError("transient")
            return frames[[i for i, (x, _) in enumerate(chunks) if x == a][0]]

        repo = _make_repo(max_retries=2)
        ordered, missing = repo._run_parallel(fetch, chunks, config=_Config(chunk_missing_policy="retry"))
        assert calls["c"] == 2
        assert missing == []
        assert sorted(ordered.keys()) == [0, 1]

    def test_chunk_retry_uses_configured_retry_count(self):
        chunks = [("a", "b"), ("c", "d")]
        calls = {"c": 0}

        def fetch(a, b):
            if a == "c":
                calls["c"] += 1
                raise RuntimeError("still failing")
            return _frame("2024-01-01 09:15", 2)

        repo = _make_repo(max_retries=10)
        ordered, missing = repo._run_parallel(
            fetch, chunks,
            config=_Config(chunk_missing_policy="retry", chunk_retry_count=2),
        )
        assert calls["c"] == 3          # initial attempt + 2 configured retries
        assert missing == [1]

    def test_replay_fetch_chunks_by_trading_day(self):
        repo = object.__new__(DhanRepository)
        repo.chunk_days_1m = 7
        repo.chunk_days_1h = 60
        repo.security_id = "13"
        repo.exchange_segment = "NSE_FNO"
        repo.instrument_type = "INDEX"
        captured = []

        def fake_parallel(fetch, chunks, config=None):
            captured.extend(chunks)
            return {}, []

        repo._run_parallel = fake_parallel
        repo._assemble_chunks = lambda *args, **kwargs: pd.DataFrame()

        cfg = _Config(
            replay_enabled=True,
            replay_chunk_days=1,
            nse_holidays_path="config/does_not_exist.csv",
        )
        repo._fetch_intraday_raw("2026-11-15", "2026-11-19", 1, cfg)

        assert captured == [
            ("2026-11-16", "2026-11-16"),
            ("2026-11-17", "2026-11-17"),
            ("2026-11-18", "2026-11-18"),
            ("2026-11-19", "2026-11-19"),
        ]

    def test_non_replay_fetch_keeps_env_chunk_size(self):
        repo = object.__new__(DhanRepository)
        repo.chunk_days_1m = 7
        repo.chunk_days_1h = 60
        repo.security_id = "13"
        repo.exchange_segment = "NSE_FNO"
        repo.instrument_type = "INDEX"
        captured = []

        def fake_parallel(fetch, chunks, config=None):
            captured.extend(chunks)
            return {}, []

        repo._run_parallel = fake_parallel
        repo._assemble_chunks = lambda *args, **kwargs: pd.DataFrame()

        cfg = _Config(replay_enabled=False)
        repo._fetch_intraday_raw("2026-11-15", "2026-11-19", 1, cfg)

        assert captured == [("2026-11-15", "2026-11-19")]

    def test_non_retryable_chunk_error_is_not_retried(self):
        def fetch(a, b):
            raise NonRetryableDhanError("DH-902: Data APIs plan required")

        repo = _make_repo(max_retries=10)
        with pytest.raises(NonRetryableDhanError):
            repo._run_parallel(
                fetch, [("a", "b")],
                config=_Config(chunk_missing_policy="retry", chunk_retry_count=3),
            )

    def test_call_sdk_does_not_retry_plan_error(self):
        class _Limiter:
            def wait(self):
                return None

        class _Dhan:
            def __init__(self):
                self.calls = 0

            def intraday_minute_data(self, **kwargs):
                self.calls += 1
                return {
                    "status": "failure",
                    "remarks": {
                        "error_code": "DH-902",
                        "error_type": "Invalid_Access",
                        "error_message": "This API requires a Data APIs Plan",
                    },
                }

        repo = _make_repo(max_retries=6)
        repo._limiter = _Limiter()
        repo.base_backoff_sec = 0.0
        repo.max_backoff_sec = 0.0
        repo._dhan = _Dhan()

        with pytest.raises(NonRetryableDhanError):
            repo._call_sdk("intraday_minute_data")
        assert repo._dhan.calls == 1
