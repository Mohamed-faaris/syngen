"""Compile renderer-neutral ScenePlans into shared drawable primitives."""

from __future__ import annotations

from typing import Dict, List
import math

import numpy as np

from syngen.assets.gltf_loader import LoadedMesh, MeshPrimitive
from syngen.backends.software.rasterizer import (
    _DrawableItem, _box_mesh, _euler_xyz_matrix, _transform_primitive, _transform_primitive_group,
)
from syngen.placement.layout import ScenePlan


def _cylinder_mesh(center, size, color, roughness, metallic, segments=18):
    cx, cy, cz = center
    rx, ry, height = size[0] * 0.5, size[1] * 0.5, size[2]
    vertices, normals, faces = [], [], []
    for i in range(segments):
        a0 = 2.0 * math.pi * i / segments
        a1 = 2.0 * math.pi * (i + 1) / segments
        p0 = (math.cos(a0), math.sin(a0))
        p1 = (math.cos(a1), math.sin(a1))
        base = len(vertices)
        for x, y, z, nx, ny in (
            (p0[0], p0[1], -0.5, p0[0], p0[1]),
            (p1[0], p1[1], -0.5, p1[0], p1[1]),
            (p1[0], p1[1], 0.5, p1[0], p1[1]),
            (p0[0], p0[1], 0.5, p0[0], p0[1]),
        ):
            vertices.append((cx + x * rx, cy + y * ry, cz + z * height))
            normals.append((nx, ny, 0.0))
        faces.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
        # Flat-shaded top and bottom caps.
        top_center = len(vertices)
        vertices.append((cx, cy, cz + height * 0.5)); normals.append((0, 0, 1))
        top_a = len(vertices); vertices.append((cx + p0[0] * rx, cy + p0[1] * ry, cz + height * 0.5)); normals.append((0, 0, 1))
        top_b = len(vertices); vertices.append((cx + p1[0] * rx, cy + p1[1] * ry, cz + height * 0.5)); normals.append((0, 0, 1))
        faces.append((top_center, top_a, top_b))
        bottom_center = len(vertices)
        vertices.append((cx, cy, cz - height * 0.5)); normals.append((0, 0, -1))
        bottom_a = len(vertices); vertices.append((cx + p1[0] * rx, cy + p1[1] * ry, cz - height * 0.5)); normals.append((0, 0, -1))
        bottom_b = len(vertices); vertices.append((cx + p0[0] * rx, cy + p0[1] * ry, cz - height * 0.5)); normals.append((0, 0, -1))
        faces.append((bottom_center, bottom_a, bottom_b))
    return MeshPrimitive(
        vertices=np.asarray(vertices, np.float32),
        faces=np.asarray(faces, np.int32),
        normals=np.asarray(normals, np.float32),
        base_color_rgb=tuple(color), roughness=roughness, metallic=metallic,
    )


def _sphere_mesh(center, size, color, roughness, metallic, rings=10, segments=16):
    cx, cy, cz = center
    rx, ry, rz = (float(v) * 0.5 for v in size)
    vertices, normals, faces = [], [], []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        for seg in range(segments):
            theta = 2.0 * math.pi * seg / segments
            nx = math.sin(phi) * math.cos(theta)
            ny = math.sin(phi) * math.sin(theta)
            nz = math.cos(phi)
            vertices.append((cx + rx * nx, cy + ry * ny, cz + rz * nz))
            normal = np.asarray((nx / max(rx, 1e-8), ny / max(ry, 1e-8), nz / max(rz, 1e-8)), np.float32)
            normal /= max(float(np.linalg.norm(normal)), 1e-8)
            normals.append(normal)
    for ring in range(rings):
        for seg in range(segments):
            a = ring * segments + seg
            b = ring * segments + (seg + 1) % segments
            c = (ring + 1) * segments + (seg + 1) % segments
            d = (ring + 1) * segments + seg
            faces.extend(((a, b, c), (a, c, d)))
    return MeshPrimitive(
        vertices=np.asarray(vertices, np.float32),
        faces=np.asarray(faces, np.int32),
        normals=np.asarray(normals, np.float32),
        base_color_rgb=tuple(color), roughness=roughness, metallic=metallic,
        double_sided=True,
    )


def _environment_part_mesh(part):
    center = tuple(part["center"])
    size = tuple(part["size"])
    color = tuple(part["color_rgb"])
    roughness = float(part.get("roughness", 0.65))
    metallic = float(part.get("metallic", 0.0))
    shape = part.get("shape", "box")
    if shape == "sphere":
        mesh = _sphere_mesh(center, size, color, roughness, metallic)
    elif shape == "cylinder":
        mesh = _cylinder_mesh(center, size, color, roughness, metallic)
    else:
        mesh = _box_mesh(center, size, color, roughness, metallic)
    rotation = part.get("rotation_rad", (0.0, 0.0, 0.0))
    if any(abs(float(value)) > 1e-7 for value in rotation):
        matrix = _euler_xyz_matrix(*[float(value) for value in rotation])
        pivot = np.asarray(center, np.float32)
        mesh.vertices = (mesh.vertices - pivot[None, :]) @ matrix.T + pivot[None, :]
        mesh.normals = mesh.normals @ matrix.T
    return mesh


def collect_drawables(
    plan: ScenePlan,
    loaded_targets: Dict[str, LoadedMesh],
    loaded_distractors: Dict[str, LoadedMesh],
) -> List[_DrawableItem]:
    items: List[_DrawableItem] = []

    # The room builder expands environment-level layouts into box parts once.
    # Blender Eevee, Cycles, and raster backends consume identical room geometry.
    room = plan.environment or {}
    room_parts = room.get("geometry_parts", [])
    if not room_parts:
        from syngen.environments.room_builder import build_environment_geometry
        room_parts = build_environment_geometry(room)
    for part in room_parts:
        items.append(_DrawableItem(
            primitive=_environment_part_mesh(part),
            instance_id=0,
        ))

    # Shelf plinth, matching the full room/shelf scene used by Cycles.
    surface_type = (plan.environment or {}).get("surface_type", "shelf")
    base_z = min(plan.shelf.tier_top_z) - 0.04 if plan.shelf.tier_top_z else 0.0
    if surface_type == "shelf" and base_z > 0.02:
        items.append(
            _DrawableItem(
                primitive=_box_mesh(
                    center=(0.0, 0.0, base_z * 0.5),
                    size=(plan.shelf.shelf_width, plan.shelf.shelf_depth, base_z),
                    color_rgb=(0.84, 0.85, 0.87),
                    roughness=0.50,
                    metallic=0.10,
                ),
                instance_id=0,
            )
        )

    # Shelf structure (instance_id = 0)
    for part in plan.shelf.parts:
        items.append(
            _DrawableItem(
                primitive=_box_mesh(
                    center=part.center,
                    size=part.size,
                    color_rgb=part.color_rgb,
                    roughness=part.roughness,
                    metallic=part.metallic,
                ),
                instance_id=0,
            )
        )

    # Target 3D models & distractors
    for obj in plan.objects:
        if obj.model_path is None and obj.procedural_size is not None:
            sx, sy, sz = obj.procedural_size
            prim = _box_mesh(
                center=(0.0, 0.0, 0.5 * sz),
                size=(sx, sy, sz),
                color_rgb=obj.procedural_color_rgb or (0.9, 0.9, 0.9),
                roughness=0.55,
                metallic=0.0,
            )
            items.append(
                _DrawableItem(
                    primitive=_transform_primitive(
                        prim, obj.position, obj.yaw_rad, 1.0,
                        roll_rad=obj.roll_rad, pitch_rad=obj.pitch_rad,
                    ),
                    instance_id=obj.instance_id,
                )
            )
        else:
            mesh = (
                loaded_targets.get(obj.name)
                if obj.is_target
                else loaded_distractors.get(obj.name)
            )
            if mesh is None:
                continue
            transformed_primitives = _transform_primitive_group(
                mesh.primitives,
                obj.position,
                obj.yaw_rad,
                obj.pbr_value_scale,
                roll_rad=obj.roll_rad,
                pitch_rad=obj.pitch_rad,
            )
            for prim in transformed_primitives:
                items.append(_DrawableItem(primitive=prim, instance_id=obj.instance_id))
    return items
