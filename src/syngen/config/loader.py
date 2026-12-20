"""YAML configuration loader with relative path resolution and CLI overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from syngen.config.schemas import (
    AnnotationsConfig,
    EnvironmentPresetConfig,
    ModelsConfig,
    PipelineConfig,
    RandomizationConfig,
    RuntimeConfig,
    WeightedEnvironmentConfig,
)


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _resolve_path(base_dir: Path, raw_path: str) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def _parse_override_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Merge nested environment/shelf/preset mappings; preset values win."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _apply_dot_override(data: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cursor: Any = data
    for key in keys[:-1]:
        if isinstance(cursor, list):
            try:
                idx = int(key)
                cursor = cursor[idx]
            except (ValueError, IndexError) as exc:
                raise KeyError(f"Invalid list index '{key}' in override '{dotted_key}'") from exc
        elif isinstance(cursor, dict) and key in cursor:
            cursor = cursor[key]
        else:
            raise KeyError(f"Invalid override key '{dotted_key}' (missing segment '{key}')")

    leaf = keys[-1]
    if isinstance(cursor, list):
        try:
            cursor[int(leaf)] = value
        except (ValueError, IndexError) as exc:
            raise KeyError(f"Invalid list index '{leaf}' in override '{dotted_key}'") from exc
    elif isinstance(cursor, dict):
        cursor[leaf] = value
    else:
        raise KeyError(f"Cannot set '{dotted_key}': parent is not a mapping or list")


def load_pipeline_config(
    master_config_path: str | Path,
    overrides: Optional[Iterable[str]] = None,
) -> PipelineConfig:
    """Load and validate the full PipelineConfig from a master YAML file.

    Args:
        master_config_path: Path to pipeline.yaml.
        overrides: Optional list of 'section.key=value' overrides (e.g. 'runtime.backend=blenderproc').
    """
    master_path = Path(master_config_path).resolve()
    base_dir = master_path.parent
    master = _read_yaml(master_path)

    runtime_raw = _read_yaml(base_dir / master["runtime_config"])
    models_raw = _read_yaml(base_dir / master["models_config"])
    rand_raw = _read_yaml(base_dir / master["randomization_config"])
    ann_raw = _read_yaml(base_dir / master["annotations_config"])

    # Resolve model and HDRI paths relative to their respective config files
    models_base = (base_dir / master["models_config"]).resolve().parent
    for model in models_raw.get("target_models", []):
        model["path"] = _resolve_path(models_base, model["path"])
    for dist in models_raw.get("distractors", {}).get("custom_models", []):
        dist["path"] = _resolve_path(models_base, dist["path"])

    rand_base = (base_dir / master["randomization_config"]).resolve().parent
    hdri_dir = rand_raw.get("lighting", {}).get("hdri_dir")
    if hdri_dir:
        rand_raw["lighting"]["hdri_dir"] = _resolve_path(rand_base, hdri_dir)

    env_entries: List[Dict[str, Any]] = []
    for entry in master.get("environments", []):
        if "config" in entry:  # Backwards-compatible flat preset format.
            env_path = (base_dir / entry["config"]).resolve()
            preset_data = _read_yaml(env_path)
            env_name = entry.get("environment", preset_data.get("name", "default"))
            shelf_name = entry.get("shelf", "default")
            preset_name = entry.get("preset", preset_data.get("name", env_path.stem))
        else:
            env_name = entry["environment"]
            shelf_name = entry["shelf"]
            preset_name = entry["preset"]
            env_root = base_dir / "environments" / env_name
            env_data = _read_yaml(env_root / "environment.yaml")
            shelf_path = (
                base_dir / entry["shelf_config"]
                if entry.get("shelf_config")
                else env_root / "shelves" / shelf_name / "shelf.yaml"
            )
            preset_path = (
                base_dir / entry["preset_config"]
                if entry.get("preset_config")
                else env_root / "shelves" / shelf_name / "presets" / f"{preset_name}.yaml"
            )
            shelf_data = _read_yaml(shelf_path.resolve())
            preset_data_override = _read_yaml(preset_path.resolve())
            preset_data = _deep_merge(env_data, shelf_data)
            preset_data = _deep_merge(preset_data, preset_data_override)
            # Keep the environment independent while reusing a shared shelf/preset library.
            preset_data["name"] = preset_name
            preset_data["environment_name"] = env_name
            preset_data["description"] = env_data.get(
                "description", preset_data_override.get("description", "")
            )
        env_entries.append({
            "environment_name": env_name,
            "shelf_name": shelf_name,
            "preset_name": preset_name,
            "preset": preset_data,
            "weight": entry.get("weight", 1.0),
        })

    output_dir = master["output_dir"]
    if not Path(output_dir).is_absolute():
        # Resolve relative to repository root (parent of configs/) when configs/ is used
        repo_root = base_dir.parent if base_dir.name == "configs" else base_dir
        output_dir = str((repo_root / output_dir).resolve())

    assembled: Dict[str, Any] = {
        "project_name": master["project_name"],
        "output_dir": output_dir,
        "config_root": str(base_dir),
        "runtime": runtime_raw,
        "models": models_raw,
        "randomization": rand_raw,
        "annotations": ann_raw,
        "environments": env_entries,
        "camera_calibration": master.get("camera_calibration"),
    }

    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Override must use key=value syntax, got '{item}'")
            k, v = item.split("=", 1)
            _apply_dot_override(assembled, k.strip(), _parse_override_value(v.strip()))

    return PipelineConfig(
        project_name=assembled["project_name"],
        output_dir=assembled["output_dir"],
        config_root=assembled["config_root"],
        runtime=RuntimeConfig(**assembled["runtime"]),
        models=ModelsConfig(**assembled["models"]),
        randomization=RandomizationConfig(**assembled["randomization"]),
        annotations=AnnotationsConfig(**assembled["annotations"]),
        environments=[
            WeightedEnvironmentConfig(
                environment_name=e["environment_name"],
                shelf_name=e["shelf_name"],
                preset_name=e["preset_name"],
                preset=EnvironmentPresetConfig(**e["preset"]),
                weight=e["weight"],
            )
            for e in assembled["environments"]
        ],
        camera_calibration=assembled.get("camera_calibration"),
    )
