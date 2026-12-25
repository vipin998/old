"""Unit tests for the answers-file parser/feeder."""

from __future__ import annotations

from pathlib import Path

import pytest

from trading_engine.answers import (
    feed_answers,
    is_comment_line,
    load_answers,
    read_answer_lines,
)


def test_is_comment_line() -> None:
    assert is_comment_line("# full comment")
    assert is_comment_line("   # indented comment")
    assert not is_comment_line("")
    assert not is_comment_line("1")
    assert not is_comment_line(" 1")


def test_blank_lines_are_preserved() -> None:
    text = "# comment\n1\n\n2\n   # another comment\n\n3\n"
    assert read_answer_lines(text) == ["1", "", "2", "", "3"]


def test_trailing_blank_answer_is_preserved() -> None:
    """The Quick-Live file ends with a blank answer (blocked patterns) -
    it must survive parsing and reach the prompt."""
    text = "# comment\nY\n\n"
    assert read_answer_lines(text) == ["Y", ""]
    assert feed_answers(read_answer_lines(text)) == "Y\n\n"


def test_no_phantom_answer_from_terminating_newline() -> None:
    """A file ending in a plain newline has no extra blank line."""
    assert read_answer_lines("# comment\nY\n") == ["Y"]
    assert feed_answers(read_answer_lines("# comment\nY\n")) == "Y\n"


def test_crlf_line_endings() -> None:
    text = "# c\r\n1\r\n\r\n2\r\n"
    assert read_answer_lines(text) == ["1", "", "2"]


def test_feed_answers_joins_lines() -> None:
    assert feed_answers(["a", "", "b"]) == "a\n\nb\n"


def test_load_answers_missing_file() -> None:
    with pytest.raises(OSError):
        load_answers("does_not_exist_answers.txt")


def test_resolve_answers_path_fallbacks(tmp_path, monkeypatch) -> None:
    from trading_engine.answers import resolve_answers_path

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    canonical = tmp_path / "config" / "quick_Live_answers.txt"
    canonical.write_text("1\n", encoding="utf-8")

    # No explicit path -> canonical config file.
    assert resolve_answers_path().resolve() == canonical

    # Explicit CWD-relative path wins over config/<path>.
    root_copy = tmp_path / "quick_Live_answers.txt"
    root_copy.write_text("2\n", encoding="utf-8")
    assert resolve_answers_path("quick_Live_answers.txt").resolve() == root_copy

    # Unknown name falls back to config/<name>, then canonical.
    other = tmp_path / "config" / "other.txt"
    other.write_text("3\n", encoding="utf-8")
    assert resolve_answers_path("other.txt").resolve() == other

    # Missing everywhere -> returns the first candidate so open() errors clearly.
    assert resolve_answers_path("nope.txt") == Path("nope.txt")
def test_quick_live_answers_file_contract(quick_live_answers) -> None:
    """The canonical answers file must keep its exact stdin contract:
    46 answer lines, first one answering main.py's menu, 45 for collect()
    (including the DATA_MODE prompt; replay date/speed are EOF-safe and
    answered via env for non-interactive HISTORICAL runs)."""
    assert len(quick_live_answers) == 46
    assert quick_live_answers[0] == "1"
    # The collect() answers must start with the blank symbol + data source 2.
    assert quick_live_answers[1] == ""
    assert quick_live_answers[2] == "2"
    # Blank lines that mean "accept default" are present in the contract.
    assert "" in quick_live_answers
    # The last three lines answer the data-mode prompt (LIVE default) plus
    # the replay date/speed prompts (unused in LIVE mode).
    assert quick_live_answers[-1] == ""
