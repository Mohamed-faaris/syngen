"""Application service for deterministic scene generation."""
from __future__ import annotations

from typing import Dict
from importlib import metadata
import inspect

from syngen.assets.gltf_loader import LoadedMesh
from syngen.config.schemas import EnvironmentPresetConfig, PipelineConfig
from syngen.placement.layout import plan_scene
from .contracts import SceneArtifact
from syngen.scenario import scenario_from_plan


class SceneGenerator:
    """Owns ScenePlan generation and keeps renderer dependencies out of planning."""

    name = "syngen.scene-generator"
    version = "1.0"

    def generate(self, frame_index: int, split: str, seed: int,
                 cfg: PipelineConfig, env_preset: EnvironmentPresetConfig,
                 loaded_targets: Dict[str, LoadedMesh],
                 loaded_distractors: Dict[str, LoadedMesh]) -> SceneArtifact:
        plan = plan_scene(frame_index, split, seed, cfg, env_preset,
                          loaded_targets, loaded_distractors)
        return SceneArtifact(
            plan=plan,
            target_asset_names=tuple(sorted(loaded_targets)),
            distractor_asset_names=tuple(sorted(loaded_distractors)),
            metadata={
                "generator": self.name,
                "generator_version": self.version,
                "instance_registry": [
                    {
                        "instance_id": int(obj.instance_id),
                        "class_id": int(obj.class_id),
                        "class_name": obj.name,
                        "asset": obj.model_path,
                    }
                    for obj in plan.objects
                    if obj.is_target and obj.class_id is not None and obj.instance_id > 0
                ],
            },
            scenario=scenario_from_plan(plan),
        )


class SceneGeneratorRegistry:
    """Explicit registry for scene-generation strategies/plugins."""

    def __init__(self):
        self._plugins = {}

    def register(self, plugin):
        if plugin.name in self._plugins:
            raise ValueError("Scene generator plugin already registered: {}".format(plugin.name))
        self._plugins[plugin.name] = plugin

    def get(self, name):
        try:
            return self._plugins[name]
        except KeyError as exc:
            raise KeyError("Unknown scene generator plugin: {}".format(name)) from exc

    def names(self):
        return tuple(sorted(self._plugins))

    def discover(self, group: str = "syngen.scene_generators"):
        """Discover installed scene-generator plugins from Python entry points."""
        try:
            entries = metadata.entry_points(group=group)
        except TypeError:  # Python 3.9 compatibility
            entries = metadata.entry_points().get(group, ())
        loaded = []
        for entry in entries:
            candidate = entry.load()
            plugin = candidate() if inspect.isclass(candidate) or (callable(candidate) and not hasattr(candidate, "generate")) else candidate
            if not hasattr(plugin, "name") or not callable(getattr(plugin, "generate", None)):
                raise TypeError("Entry point {} must provide name and generate()".format(entry.name))
            if plugin.name not in self._plugins:
                self.register(plugin)
                loaded.append(plugin.name)
        return tuple(loaded)
