#!/usr/bin/env python3
"""Compatibility entrypoint for the modular research pipeline.

The implementation lives in ``src/bankruptcy_research``.  This wrapper keeps
the original command style working:

    .venv/bin/python bankruptcy_research.py run ...
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    """Make the local src/ package importable without requiring installation."""

    src = Path(__file__).resolve().parent / "src"
    sys.path.insert(0, str(src))


def main() -> None:
    """Delegate execution to the package CLI."""

    _ensure_src_on_path()
    from bankruptcy_research.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
