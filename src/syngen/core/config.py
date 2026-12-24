"""Built-in SDK defaults and layered configuration loading."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Optional
import yaml

DEFAULT_CONFIG = {
    "coordinate_system": {"reference_frame": "base_link", "handedness": "right",
                          "position_unit": "meter", "rotation_format": "quaternion_xyzw"},
    "rendering": {"backend": "lightweight", "device": "auto"},
    "ground_truth": {"modalities": ["depth", "masks", "poses"]},
    "export": {"formats": ["coco", "yolo", "benchmark_6d", "bop"]},
    "plugins": {"discover": True},
}

def _merge(base: dict, update: Mapping[str, Any]) -> dict:
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result

def load_sdk_config(config: Optional[str | Path | Mapping[str, Any]] = None,
                    overrides: Optional[Mapping[str, Any]] = None) -> dict:
    """Merge built-in defaults, optional custom YAML/mapping, then runtime overrides."""
    resolved = deepcopy(DEFAULT_CONFIG)
    if config is not None:
        if isinstance(config, Mapping):
            custom = dict(config)
        else:
            path = Path(config).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError("SynGen SDK configuration not found: {}".format(path))
            with path.open("r", encoding="utf-8") as stream:
                custom = yaml.safe_load(stream) or {}
            if not isinstance(custom, dict):
                raise ValueError("SynGen SDK configuration must contain a YAML mapping")
        resolved = _merge(resolved, custom)
    if overrides:
        resolved = _merge(resolved, overrides)
    return resolved
