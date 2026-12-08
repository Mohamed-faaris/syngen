"""Command-line interface for SynGen."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from syngen.config.loader import load_pipeline_config
from syngen.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="syngen",
        description="Config-driven 3D-to-2D synthetic data pipeline for white-shelf object detection.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to master YAML config (e.g., configs/pipeline.yaml).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override any config parameter via dot-notation, e.g. --set runtime.backend=blenderproc",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_pipeline_config(args.config, overrides=args.overrides)
    summary = run_pipeline(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
