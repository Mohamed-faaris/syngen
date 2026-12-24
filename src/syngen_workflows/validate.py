"""Dataset and pipeline-config validation workflows."""
from __future__ import annotations

from typing import Any, Dict

from syngen import DatasetBundle
from syngen.config.loader import load_pipeline_config


def validate_dataset(dataset: DatasetBundle) -> Dict[str, Any]:
    """Validate a DatasetBundle and return compact, machine-readable counts."""
    if not isinstance(dataset, DatasetBundle):
        return {"valid": False, "errors": ["dataset must be a DatasetBundle"]}
    try:
        dataset.validate()
    except (TypeError, ValueError) as exc:
        return {"valid": False, "errors": [str(exc)]}

    split_counts = {name: 0 for name in ("train", "val", "test")}
    object_count = 0
    for frame in dataset.frames:
        split_counts[frame.split] += 1
        object_count += len(frame.objects)
    return {
        "valid": True,
        "dataset": dataset.name,
        "frame_count": len(dataset.frames),
        "object_count": object_count,
        "split_counts": split_counts,
        "errors": [],
    }


def validate_pipeline_config(config_path: str) -> Dict[str, Any]:
    """Load the complete multi-file pipeline config and report its key settings."""
    config = load_pipeline_config(config_path)
    return {
        "valid": True,
        "project_name": config.project_name,
        "output_dir": config.output_dir,
        "num_images": config.runtime.num_images,
        "backend": config.runtime.backend,
        "resolution": {
            "width": config.runtime.resolution.width,
            "height": config.runtime.resolution.height,
        },
    }
