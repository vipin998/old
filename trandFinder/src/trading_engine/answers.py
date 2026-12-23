"""Answers-file parser and feeder (Quick-Live stdin contract).

Equivalent of the original project's ``run_answers.py``. Comment lines
(``#``) are stripped; **blank lines are meaningful answers** ("accept the
default") and are preserved exactly.

Two entry points:

* :func:`read_answers` returns the parsed answer lines (no subprocess) —
  used by tests and by callers that want to drive the prompts directly.
* :func:`main` runs the engine as a subprocess with the answers fed to its
  stdin, matching the original ``python run_answers.py quick_Live_answers.txt``
  behaviour.
"""

from __future__ import annotations

import subprocess  # nosec B404 - fixed-argv subprocess to run the engine's own module
import sys
from pathlib import Path
from typing import Iterable


def is_comment_line(line: str) -> bool:
    """True when the line is a comment (first non-blank char is '#')."""
    return line.lstrip().startswith("#")


def read_answer_lines(text: str) -> list[str]:
    """Return the answer lines from an answers-file body.

    Mirrors the original feeder exactly: file lines minus comment lines.
    Blank lines are kept (they answer "accept the default"), including a
    trailing blank line, and the file's terminating newline does not create
    a phantom extra answer.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]  # the file's terminating newline, not a line
    return [line for line in lines if not is_comment_line(line)]


def load_answers(path: str) -> list[str]:
    """Load and parse an answers file into its answer lines."""
    return read_answer_lines(Path(path).read_text(encoding="utf-8-sig"))


def resolve_answers_path(explicit: str | None = None) -> Path:
    """Resolve the answers file, accepting the original project's usage.

    Candidates, in order:

    1. the explicit path (e.g. ``quick_Live_answers.txt``),
    2. ``config/<path>`` (the canonical location in this project),
    3. ``config/quick_Live_answers.txt`` (default).

    Every candidate is checked against the current working directory first
    and the project root second, so the runner works from any directory.

    Returns the first existing candidate, or the first candidate so the
    caller's ``open()`` raises a clear OSError (an explicit-but-missing path
    never silently falls back to the default).
    """
    project_root = Path(__file__).resolve().parents[2]

    def _relative_candidates(relative: Path) -> list[Path]:
        candidates = [relative, project_root / relative]
        deduped: list[Path] = []
        seen = set()
        for candidate in candidates:
            key = candidate.resolve()
            if key not in seen:
                seen.add(key)
                deduped.append(candidate)
        return deduped

    if explicit:
        first = _relative_candidates(Path(explicit)) + _relative_candidates(
            Path("config") / explicit
        )
    else:
        first = _relative_candidates(Path("config") / "quick_Live_answers.txt")
    for candidate in first:
        if candidate.is_file():
            return candidate
    return first[0]


def feed_answers(lines: Iterable[str]) -> str:
    """Join answer lines into the stdin payload for a prompt-driven run.

    Every line keeps its terminating newline (like the original feeder),
    so a trailing blank answer still reaches the final prompt.
    """
    joined = "\n".join(lines)
    return joined + "\n" if joined else ""


def main(argv: list[str] | None = None) -> int:
    argv = list(argv) if argv is not None else sys.argv[1:]
    explicit = argv[0] if argv else None
    target = argv[1] if len(argv) > 1 else None
    path = resolve_answers_path(explicit)
    try:
        payload = feed_answers(load_answers(str(path)))
    except OSError as exc:
        print(f"trading_engine.answers: cannot read answers file {path}: {exc}")
        return 2
    cmd = [sys.executable, "-m", "trading_engine"]
    if target:
        cmd.append(target)
    # nosec B404 B603 - fixed argv (sys.executable + module name), no shell,
    # and the answers payload flows through stdin, never into the command.
    proc = subprocess.run(cmd, input=payload, text=True)  # nosec B603
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
