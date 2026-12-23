"""Convenience entry point matching the original project's usage.

The original project was started with::

    python run_answers.py quick_Live_answers.txt

This shim keeps that command working. The answers file is resolved against,
in order: the given path, ``config/<path>``, then the canonical
``config/quick_Live_answers.txt`` (see
:func:`trading_engine.answers.resolve_answers_path`).
"""

from __future__ import annotations

import sys

from trading_engine.answers import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
