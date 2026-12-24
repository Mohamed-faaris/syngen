"""Standalone public scene-generation API."""
from __future__ import annotations
from typing import Any, Optional
from syngen.scene_generator.service import SceneGenerator, SceneGeneratorRegistry

class SceneAPI:
    """Public facade over scene generation; does not require the SynGen manager."""
    def __init__(self, generator: Optional[Any] = None,
                 registry: Optional[SceneGeneratorRegistry] = None) -> None:
        self.generator = generator if generator is not None else SceneGenerator()
        self._owns_generator = generator is None
        self.registry = registry if registry is not None else SceneGeneratorRegistry()
        if not self.registry.names():
            self.registry.register(self.generator)

    def generate(self, *args: Any, **kwargs: Any):
        return self.generator.generate(*args, **kwargs)

    def plan(self, *args: Any, **kwargs: Any):
        """Create a ScenePlan directly without compiling or rendering it."""
        from syngen.placement.layout import plan_scene
        return plan_scene(*args, **kwargs)

    def build_environment(self, room):
        """Build environment geometry from a room/environment specification."""
        from syngen.environments import build_environment_geometry
        return build_environment_geometry(room)

    def register_environment_fixture(self, kind: str, builder):
        from syngen.environments import register_environment_fixture
        register_environment_fixture(kind, builder)

    def load_asset(self, path: str, name: Optional[str] = None, **kwargs):
        """Load and normalize a GLB/GLTF asset through the shared asset loader."""
        from pathlib import Path
        from syngen.assets.gltf_loader import load_gltf_mesh
        return load_gltf_mesh(path=path, name=name or Path(path).stem, **kwargs)

    def register_generator(self, generator: Any) -> None:
        self.registry.register(generator)

    def discover_plugins(self):
        return self.registry.discover()

    def use_generator(self, name: str) -> None:
        self.generator = self.registry.get(name)

    def close(self) -> None:
        if self._owns_generator:
            close = getattr(self.generator, "close", None)
            if callable(close):
                close()
