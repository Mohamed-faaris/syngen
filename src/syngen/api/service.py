"""Stable in-process generation service for external programs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from syngen.config.loader import load_pipeline_config
from syngen.pipeline import run_pipeline


@dataclass(frozen=True)
class GenerationRequest:
    config_path: str
    overrides: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationResult:
    output_dir: str
    summary: dict[str, Any]


class SynGenService:
    """Generate and return a verified dataset; contains no training/evaluation logic."""

    def generate(self, request: GenerationRequest) -> GenerationResult:
        config_path = Path(request.config_path).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError("SynGen config not found: {}".format(config_path))
        cfg = load_pipeline_config(str(config_path), overrides=list(request.overrides))
        summary = run_pipeline(cfg)
        return GenerationResult(str(Path(cfg.output_dir).resolve()), summary)
