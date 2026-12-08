"""Procedural white-shelf environment and retail lighting builders."""

from syngen.environments.lighting import SceneLighting, kelvin_to_rgb, sample_scene_lighting
from syngen.environments.shelf_builder import ShelfBoxPart, ShelfSceneGeometry, build_shelf_geometry

__all__ = [
    "SceneLighting",
    "ShelfBoxPart",
    "ShelfSceneGeometry",
    "build_shelf_geometry",
    "kelvin_to_rgb",
    "sample_scene_lighting",
]
