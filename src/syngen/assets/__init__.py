"""3D asset loading and provenance utilities."""
from syngen.assets.gltf_loader import LoadedMesh, MeshPrimitive, load_gltf_mesh
from .catalog import AssetCatalog
from .metadata import AssetMetadata, build_asset_metadata

__all__ = [
    "LoadedMesh", "MeshPrimitive", "load_gltf_mesh",
    "AssetCatalog", "AssetMetadata", "build_asset_metadata",
]
