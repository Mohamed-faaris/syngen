"""glTF 2.0 (.glb / .gltf) loader supporting trimesh and a pure-Python fallback.

Always normalizes the loaded mesh so its bottom rests at Z=0, centered in X/Y
(Z-up coordinate system used across both lightweight and BlenderProc backends).
"""

from __future__ import annotations

import base64
import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


@dataclass
class MeshPrimitive:
    """Single triangle mesh primitive with optional texture and PBR parameters."""

    vertices: np.ndarray            # (N, 3) float32 in Z-up meters
    faces: np.ndarray               # (M, 3) int32
    normals: np.ndarray             # (N, 3) float32
    uvs: Optional[np.ndarray] = None  # (N, 2) float32
    base_color_rgb: Tuple[float, float, float] = (0.95, 0.95, 0.95)
    texture_rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8, decoded in sRGB
    texture_alpha: Optional[np.ndarray] = None  # (H, W) uint8 linear alpha
    normal_texture_rgb: Optional[np.ndarray] = None  # tangent-space normal map
    metallic_roughness_texture_rgb: Optional[np.ndarray] = None  # glTF B=metallic, G=roughness
    occlusion_texture_rgb: Optional[np.ndarray] = None  # glTF R channel
    emissive_texture_rgb: Optional[np.ndarray] = None  # decoded in sRGB
    emissive_factor: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_color_alpha: float = 1.0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    normal_texture_scale: float = 1.0
    occlusion_strength: float = 1.0
    roughness: float = 0.5
    metallic: float = 0.0
    # glTF sampler state. Defaults are the glTF defaults: linear filtering,
    # repeat wrapping. Keep these on the primitive so all renderers agree.
    texture_min_filter: int = 9729  # GL_LINEAR
    texture_mag_filter: int = 9729  # GL_LINEAR
    texture_wrap_s: int = 10497     # GL_REPEAT
    texture_wrap_t: int = 10497     # GL_REPEAT
    double_sided: bool = False


@dataclass
class LoadedMesh:
    """Normalized 3D asset composed of one or more MeshPrimitives."""

    name: str
    source_path: str
    primitives: List[MeshPrimitive] = field(default_factory=list)
    bounds_min: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    bounds_max: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))

    @property
    def extents(self) -> np.ndarray:
        return self.bounds_max - self.bounds_min


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices, dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths < 1e-8, 1.0, lengths)
    return (normals / lengths).astype(np.float32)


def _normalize_primitives(
    primitives: List[MeshPrimitive],
    up_axis: str,
    scale: float,
    target_height_m: Optional[float],
) -> Tuple[List[MeshPrimitive], np.ndarray, np.ndarray]:
    """Convert Y-up to Z-up if needed, apply scale, center XY, and place base at Z=0."""
    # Y-up (glTF standard) -> Z-up rotation: (x, y, z) -> (x, -z, y)
    for prim in primitives:
        v = prim.vertices.astype(np.float32)
        n = prim.normals.astype(np.float32)
        if up_axis.upper() == "Y":
            v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
            n = np.stack([n[:, 0], -n[:, 2], n[:, 1]], axis=1)
        prim.vertices = v
        prim.normals = n

    all_verts = np.concatenate([p.vertices for p in primitives], axis=0)
    vmin = all_verts.min(axis=0)
    vmax = all_verts.max(axis=0)
    height = float(vmax[2] - vmin[2])

    effective_scale = float(scale)
    if target_height_m is not None and height > 1e-6:
        effective_scale = float(target_height_m) / height

    center_xy = 0.5 * (vmin[:2] + vmax[:2])
    z_min = vmin[2]

    for prim in primitives:
        v = prim.vertices.copy()
        v[:, 0] = (v[:, 0] - center_xy[0]) * effective_scale
        v[:, 1] = (v[:, 1] - center_xy[1]) * effective_scale
        v[:, 2] = (v[:, 2] - z_min) * effective_scale
        prim.vertices = v.astype(np.float32)

    all_norm = np.concatenate([p.vertices for p in primitives], axis=0)
    return primitives, all_norm.min(axis=0), all_norm.max(axis=0)


def _read_gltf_chunks(path: Path) -> Tuple[Dict[str, Any], Optional[bytes]]:
    raw = path.read_bytes()
    if path.suffix.lower() == ".glb" or raw[:4] == b"glTF":
        magic, version, _length = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF" or version != 2:
            raise ValueError(f"Unsupported GLB header in {path}")
        offset = 12
        json_data: Optional[Dict[str, Any]] = None
        bin_blob: Optional[bytes] = None
        while offset < len(raw):
            chunk_len, chunk_type = struct.unpack_from("<I4s", raw, offset)
            offset += 8
            chunk_bytes = raw[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_type == b"JSON":
                json_data = json.loads(chunk_bytes.decode("utf-8"))
            elif chunk_type == b"BIN\x00":
                bin_blob = chunk_bytes
        if json_data is None:
            raise ValueError(f"GLB missing JSON chunk: {path}")
        return json_data, bin_blob

    return json.loads(raw.decode("utf-8")), None


def _load_buffer_bytes(
    gltf: Dict[str, Any],
    bin_blob: Optional[bytes],
    base_dir: Path,
) -> List[bytes]:
    buffers: List[bytes] = []
    for idx, buf in enumerate(gltf.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            if idx == 0 and bin_blob is not None:
                buffers.append(bin_blob)
            else:
                raise ValueError(f"Buffer {idx} missing URI and BIN chunk")
        elif uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            buffers.append((base_dir / uri).read_bytes())
    return buffers


def _read_accessor(
    gltf: Dict[str, Any],
    buffers: List[bytes],
    accessor_idx: int,
) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    dtype = np.dtype(_COMPONENT_DTYPE[acc["componentType"]])
    num_comp = _TYPE_COUNT[acc["type"]]
    count = acc["count"]
    byte_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    byte_stride = bv.get("byteStride")
    elem_size = dtype.itemsize * num_comp

    if byte_stride and byte_stride != elem_size:
        out = np.empty((count, num_comp), dtype=dtype)
        for i in range(count):
            start = byte_offset + i * byte_stride
            out[i] = np.frombuffer(buf, dtype=dtype, count=num_comp, offset=start)
        return out if num_comp > 1 else out.reshape(count)

    arr = np.frombuffer(buf, dtype=dtype, count=count * num_comp, offset=byte_offset)
    if num_comp > 1:
        return arr.reshape((count, num_comp)).copy()
    return arr.copy()


def _load_texture_image(
    gltf: Dict[str, Any],
    buffers: List[bytes],
    base_dir: Path,
    texture_idx: int,
) -> Optional[np.ndarray]:
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    if texture_idx >= len(textures):
        return None
    src_idx = textures[texture_idx].get("source")
    if src_idx is None or src_idx >= len(images):
        return None
    img_def = images[src_idx]
    img_bytes: Optional[bytes] = None
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][img_def["bufferView"]]
        start = bv.get("byteOffset", 0)
        end = start + bv["byteLength"]
        img_bytes = buffers[bv["buffer"]][start:end]
    elif "uri" in img_def:
        uri = img_def["uri"]
        if uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            img_bytes = base64.b64decode(b64)
        else:
            img_bytes = (base_dir / uri).read_bytes()
    if img_bytes is None:
        return None
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return np.asarray(pil_img, dtype=np.uint8)


def _load_texture_channel(
    gltf: Dict[str, Any], buffers: List[bytes], base_dir: Path,
    texture_idx: int, channel: str,
) -> Optional[np.ndarray]:
    """Load one channel from a glTF texture without colour-space conversion."""
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    if texture_idx < 0 or texture_idx >= len(textures):
        return None
    source = textures[texture_idx].get("source")
    if source is None or source < 0 or source >= len(images):
        return None
    image = images[source]
    payload = None
    if "bufferView" in image:
        view = gltf["bufferViews"][image["bufferView"]]
        start = int(view.get("byteOffset", 0))
        payload = buffers[view["buffer"]][start:start + int(view["byteLength"])]
    elif "uri" in image:
        uri = image["uri"]
        payload = (base64.b64decode(uri.split(",", 1)[1]) if uri.startswith("data:")
                   else (base_dir / uri).read_bytes())
    if payload is None:
        return None
    with Image.open(io.BytesIO(payload)) as source_image:
        if channel == "A":
            if "A" not in source_image.getbands() and "transparency" not in source_image.info:
                return None
            rgba = np.asarray(source_image.convert("RGBA"), dtype=np.uint8)
            return rgba[:, :, 3].copy()
        return np.asarray(source_image.convert("RGB"), dtype=np.uint8).copy()


def _node_matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float32).reshape((4, 4), order="F")
    mat = np.eye(4, dtype=np.float32)
    t = node.get("translation", [0.0, 0.0, 0.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    r = node.get("rotation")
    if r is not None:
        qx, qy, qz, qw = r
        rot = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float32,
        )
    else:
        rot = np.eye(3, dtype=np.float32)
    mat[:3, :3] = rot * np.array(s, dtype=np.float32)[None, :]
    mat[:3, 3] = np.array(t, dtype=np.float32)
    return mat


def _load_pure_python_gltf(path: Path) -> List[MeshPrimitive]:
    gltf, bin_blob = _read_gltf_chunks(path)
    buffers = _load_buffer_bytes(gltf, bin_blob, path.parent)
    materials = gltf.get("materials", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])

    # Compute world transforms for all mesh-bearing nodes
    node_transforms: List[Tuple[int, np.ndarray]] = []
    if nodes:
        scenes = gltf.get("scenes", [])
        scene_idx = gltf.get("scene", 0)
        roots = scenes[scene_idx].get("nodes", list(range(len(nodes)))) if scenes else list(range(len(nodes)))

        def _walk(node_idx: int, parent_mat: np.ndarray) -> None:
            node = nodes[node_idx]
            world = parent_mat @ _node_matrix(node)
            if "mesh" in node:
                node_transforms.append((node["mesh"], world))
            for child in node.get("children", []):
                _walk(child, world)

        for r in roots:
            _walk(r, np.eye(4, dtype=np.float32))
    else:
        for mesh_idx in range(len(meshes)):
            node_transforms.append((mesh_idx, np.eye(4, dtype=np.float32)))

    primitives: List[MeshPrimitive] = []
    for mesh_idx, world in node_transforms:
        mesh = meshes[mesh_idx]
        normal_mat = np.linalg.inv(world[:3, :3]).T if np.linalg.det(world[:3, :3]) != 0 else np.eye(3)
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            verts = _read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float32)
            verts_h = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float32)], axis=1)
            verts = (verts_h @ world.T)[:, :3].astype(np.float32)

            if "indices" in prim:
                indices = _read_accessor(gltf, buffers, prim["indices"]).astype(np.int32)
                faces = indices.reshape((-1, 3))
            else:
                faces = np.arange(len(verts), dtype=np.int32).reshape((-1, 3))

            if "NORMAL" in attrs:
                norms = _read_accessor(gltf, buffers, attrs["NORMAL"]).astype(np.float32)
                norms = (norms @ normal_mat.T).astype(np.float32)
                lens = np.linalg.norm(norms, axis=1, keepdims=True)
                norms = norms / np.where(lens < 1e-8, 1.0, lens)
            else:
                norms = _compute_vertex_normals(verts, faces)

            uvs = None
            if "TEXCOORD_0" in attrs:
                uvs = _read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32)

            base_color = (0.95, 0.95, 0.95)
            texture_rgb = None
            texture_alpha = None
            normal_texture_rgb = None
            metallic_roughness_texture_rgb = None
            occlusion_texture_rgb = None
            emissive_texture_rgb = None
            emissive_factor = (0.0, 0.0, 0.0)
            base_color_alpha = 1.0
            alpha_mode = "OPAQUE"
            alpha_cutoff = 0.5
            normal_texture_scale = 1.0
            occlusion_strength = 1.0
            roughness = 0.5
            metallic = 0.0
            texture_min_filter = 9729
            texture_mag_filter = 9729
            texture_wrap_s = 10497
            texture_wrap_t = 10497
            double_sided = False
            mat_idx = prim.get("material")
            if mat_idx is not None and mat_idx < len(materials):
                material = materials[mat_idx]
                double_sided = bool(material.get("doubleSided", False))
                pbr = material.get("pbrMetallicRoughness", {})
                if "baseColorFactor" in pbr:
                    c = pbr["baseColorFactor"]
                    base_color = (float(c[0]), float(c[1]), float(c[2]))
                    base_color_alpha = float(c[3]) if len(c) > 3 else 1.0
                roughness = float(pbr.get("roughnessFactor", 0.5))
                metallic = float(pbr.get("metallicFactor", 0.0))
                if "baseColorTexture" in pbr:
                    tex_idx = pbr["baseColorTexture"]["index"]
                    texture_rgb = _load_texture_image(gltf, buffers, path.parent, tex_idx)
                    texture_alpha = _load_texture_channel(gltf, buffers, path.parent, tex_idx, "A")
                    texture_defs = gltf.get("textures", [])
                    if 0 <= tex_idx < len(texture_defs):
                        sampler_idx = texture_defs[tex_idx].get("sampler")
                        samplers = gltf.get("samplers", [])
                        if sampler_idx is not None and 0 <= sampler_idx < len(samplers):
                            sampler = samplers[sampler_idx]
                            texture_min_filter = int(sampler.get("minFilter", 9729))
                            texture_mag_filter = int(sampler.get("magFilter", 9729))
                            texture_wrap_s = int(sampler.get("wrapS", 10497))
                            texture_wrap_t = int(sampler.get("wrapT", 10497))
                mr_info = pbr.get("metallicRoughnessTexture")
                if mr_info:
                    metallic_roughness_texture_rgb = _load_texture_image(
                        gltf, buffers, path.parent, int(mr_info["index"]))
                normal_info = material.get("normalTexture")
                if normal_info:
                    normal_texture_rgb = _load_texture_image(
                        gltf, buffers, path.parent, int(normal_info["index"]))
                    normal_texture_scale = float(normal_info.get("scale", 1.0))
                occlusion_info = material.get("occlusionTexture")
                if occlusion_info:
                    occlusion_texture_rgb = _load_texture_image(
                        gltf, buffers, path.parent, int(occlusion_info["index"]))
                    occlusion_strength = float(occlusion_info.get("strength", 1.0))
                if "emissiveFactor" in material:
                    emissive_factor = tuple(float(v) for v in material["emissiveFactor"][:3])
                emissive_info = material.get("emissiveTexture")
                if emissive_info:
                    emissive_texture_rgb = _load_texture_image(
                        gltf, buffers, path.parent, int(emissive_info["index"]))
                alpha_mode = str(material.get("alphaMode", "OPAQUE")).upper()
                alpha_cutoff = float(material.get("alphaCutoff", 0.5))
                double_sided = bool(material.get("doubleSided", False))

            primitives.append(
                MeshPrimitive(
                    vertices=verts,
                    faces=faces,
                    normals=norms,
                    uvs=uvs,
                    base_color_rgb=base_color,
                    texture_rgb=texture_rgb,
                    texture_alpha=texture_alpha,
                    normal_texture_rgb=normal_texture_rgb,
                    metallic_roughness_texture_rgb=metallic_roughness_texture_rgb,
                    occlusion_texture_rgb=occlusion_texture_rgb,
                    emissive_texture_rgb=emissive_texture_rgb,
                    emissive_factor=emissive_factor,
                    base_color_alpha=base_color_alpha,
                    alpha_mode=alpha_mode,
                    alpha_cutoff=alpha_cutoff,
                    normal_texture_scale=normal_texture_scale,
                    occlusion_strength=occlusion_strength,
                    roughness=roughness,
                    metallic=metallic,
                    texture_min_filter=texture_min_filter,
                    texture_mag_filter=texture_mag_filter,
                    texture_wrap_s=texture_wrap_s,
                    texture_wrap_t=texture_wrap_t,
                    double_sided=double_sided,
                )
            )
    if not primitives:
        raise ValueError(f"No valid triangle primitives found in {path}")
    return primitives


def load_gltf_mesh(
    path: str | Path,
    name: str,
    up_axis: str = "Y",
    scale: float = 1.0,
    target_height_m: Optional[float] = None,
) -> LoadedMesh:
    """Load a .glb or .gltf asset and normalize it to Z-up resting on Z=0."""
    mesh_path = Path(path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"3D model not found: {mesh_path}")

    # Pure-Python glTF 2.0 parser guarantees consistent PBR & texture access with zero native GL dependency
    primitives = _load_pure_python_gltf(mesh_path)
    primitives, vmin, vmax = _normalize_primitives(
        primitives=primitives,
        up_axis=up_axis,
        scale=scale,
        target_height_m=target_height_m,
    )
    return LoadedMesh(
        name=name,
        source_path=str(mesh_path),
        primitives=primitives,
        bounds_min=vmin,
        bounds_max=vmax,
    )
