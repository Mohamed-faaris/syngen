"""Backward-compatible import path for the standalone CLI adapter."""
from syngen_interfaces.cli import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
