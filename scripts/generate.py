#!/usr/bin/env python3
"""CLI wrapper to run the SynGen synthetic data generation pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from syngen.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
