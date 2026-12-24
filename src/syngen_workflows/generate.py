"""Reusable dataset-generation workflow built on the public SynGen SDK."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from syngen import GenerationResult, SynGen


def generate_dataset(
    config_path: str,
    *,
    num_images: Optional[int] = None,
    backend: Optional[str] = None,
    output_dir: Optional[str] = None,
    seed: Optional[int] = None,
    formats: Optional[Sequence[str]] = None,
    overrides: Sequence[str] = (),
) -> GenerationResult:
    """Generate a dataset using the configured pipeline.

    The workflow deliberately delegates rendering and annotation to the existing
    pipeline; it only translates common user inputs into config overrides.
    """
    if not config_path:
        raise ValueError("config_path is required")
    config_file = Path(config_path).expanduser()
    if not config_file.is_file():
        raise FileNotFoundError("SynGen config not found: {}".format(config_file))
    if num_images is not None and num_images <= 0:
        raise ValueError("num_images must be greater than zero")
    if seed is not None and seed < 0:
        raise ValueError("seed must be non-negative")
    supported_formats = {"coco", "yolo", "instance_masks"}
    if formats is not None:
        raw_formats = [formats] if isinstance(formats, str) else formats
        selected_formats = [str(item).strip().lower() for item in raw_formats]
        unknown = sorted(set(selected_formats) - supported_formats)
        if unknown:
            raise ValueError(
                "Unsupported generation format(s): {}. Supported formats: {}".format(
                    ", ".join(unknown), ", ".join(sorted(supported_formats))
                )
            )
        if not selected_formats:
            raise ValueError("formats must contain at least one format")
        if len(selected_formats) != len(set(selected_formats)):
            raise ValueError("formats must not contain duplicates")
    else:
        selected_formats = None

    pipeline_overrides = list(overrides)
    if num_images is not None:
        pipeline_overrides.append("runtime.num_images={}".format(int(num_images)))
    if backend is not None:
        pipeline_overrides.append("runtime.backend={}".format(backend))
    if output_dir is not None:
        pipeline_overrides.append("output_dir={}".format(json.dumps(str(Path(output_dir).expanduser()))))
    if seed is not None:
        pipeline_overrides.append("runtime.seed={}".format(int(seed)))
    if selected_formats is not None:
        for format_name in sorted(supported_formats):
            pipeline_overrides.append(
                "annotations.formats.{}={}".format(
                    format_name, str(format_name in selected_formats).lower()
                )
            )

    with SynGen(discover_plugins=False) as sdk:
        return sdk.generate(config_path=str(config_file.resolve()), overrides=pipeline_overrides)
