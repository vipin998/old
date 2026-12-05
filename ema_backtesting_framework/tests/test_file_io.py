"""
Unit tests for robust file I/O helpers (Windows file-lock resilience).

Covers:
  - read_bytes / read_text / read_json / read_csv round-trips
  - retry on transient PermissionError with backoff
  - in-process cache (single read, subsequent readers hit memory)
  - read_first_line
"""
import json
import os
import pandas as pd
import pytest
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services import file_io as fio


@pytest.fixture(autouse=True)
def _clear_cache():
    fio.clear_cache()
    yield
    fio.clear_cache()


class TestFileIO:

    def test_read_text_roundtrip(self, tmp_path):
        p = tmp_path / "a.txt"
        p.write_text("hello world", encoding="utf-8")
        assert fio.read_text(str(p)) == "hello world"

    def test_read_json_roundtrip(self, tmp_path):
        p = tmp_path / "a.json"
        p.write_text(json.dumps({"x": 1, "y": [2, 3]}), encoding="utf-8")
        data = fio.read_json(str(p))
        assert data == {"x": 1, "y": [2, 3]}

    def test_read_csv_roundtrip(self, tmp_path):
        p = tmp_path / "a.csv"
        p.write_text("date,holiday\n2024-01-26,Republic Day\n", encoding="utf-8")
        df = fio.read_csv(str(p))
        assert list(df.columns) == ["date", "holiday"]
        assert len(df) == 1

    def test_read_first_line(self, tmp_path):
        p = tmp_path / "a.csv"
        p.write_text("# session_id: abc123\ncol1,col2\n1,2\n", encoding="utf-8")
        assert fio.read_first_line(str(p)) == "# session_id: abc123"

    def test_retry_on_permission_error(self, tmp_path, monkeypatch):
        p = tmp_path / "locked.txt"
        p.write_text("recovered", encoding="utf-8")

        real_open = fio.os.open
        calls = {"n": 0}

        def flaky_open(path, flags, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("file is locked by another process")
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(fio.os, "open", flaky_open)
        data = fio.read_bytes(str(p), retry_attempts=3, backoff_ms=1)
        assert data == b"recovered"
        assert calls["n"] == 2

    def test_retry_exhausted_raises(self, tmp_path, monkeypatch):
        p = tmp_path / "locked.txt"
        p.write_text("x", encoding="utf-8")

        def always_locked(path, flags, *args, **kwargs):
            raise PermissionError("locked")

        monkeypatch.setattr(fio.os, "open", always_locked)
        with pytest.raises(PermissionError):
            fio.read_bytes(str(p), retry_attempts=3, backoff_ms=1)

    def test_cached_json_reads_once(self, tmp_path, monkeypatch):
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps({"k": "v"}), encoding="utf-8")

        real_read_json = fio.read_json
        calls = {"n": 0}

        def counting_read_json(path, retry_attempts=3, backoff_ms=100):
            calls["n"] += 1
            return real_read_json(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)

        monkeypatch.setattr(fio, "read_json", counting_read_json)

        a = fio.cached_json(str(p))
        b = fio.cached_json(str(p))
        assert a == {"k": "v"}
        assert b == a
        assert calls["n"] == 1

    def test_clear_cache_forces_reread(self, tmp_path, monkeypatch):
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps({"k": "v"}), encoding="utf-8")

        real_read_json = fio.read_json
        calls = {"n": 0}

        def counting_read_json(path, retry_attempts=3, backoff_ms=100):
            calls["n"] += 1
            return real_read_json(path, retry_attempts=retry_attempts, backoff_ms=backoff_ms)

        monkeypatch.setattr(fio, "read_json", counting_read_json)

        fio.cached_json(str(p))
        fio.clear_cache()
        fio.cached_json(str(p))
        assert calls["n"] == 2
