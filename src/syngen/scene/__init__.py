"""Public Scene API and reusable scene-building primitives."""
from .api import SceneAPI
from syngen.assets import AssetCatalog, AssetMetadata, LoadedMesh, MeshPrimitive, load_gltf_mesh
from syngen.placement import CameraPose, PlacedObject, ScenePlan, plan_scene
from syngen.environments import (
    SceneLighting, ShelfSceneGeometry, build_shelf_geometry, sample_scene_lighting,
    build_environment_geometry, register_environment_fixture, discover_environment_fixtures,
)
from syngen.scene_generator.contracts import SceneArtifact
from syngen.scene_generator.service import SceneGenerator, SceneGeneratorRegistry
__all__ = [
    "SceneAPI", "AssetCatalog", "AssetMetadata", "LoadedMesh", "MeshPrimitive", "load_gltf_mesh",
    "CameraPose", "PlacedObject", "ScenePlan", "plan_scene", "SceneLighting",
    "ShelfSceneGeometry", "build_shelf_geometry", "sample_scene_lighting",
    "build_environment_geometry", "register_environment_fixture", "discover_environment_fixtures",
    "SceneArtifact", "SceneGenerator", "SceneGeneratorRegistry",
]
