"""Compile renderer-neutral ScenePlans into shared drawable primitives."""

from __future__ import annotations

from typing import Dict, List

from syngen.assets.gltf_loader import LoadedMesh
from syngen.backends.software.rasterizer import (
    _DrawableItem, _box_mesh, _transform_primitive, _transform_primitive_group,
)
from syngen.placement.layout import ScenePlan


def collect_drawables(
    plan: ScenePlan,
    loaded_targets: Dict[str, LoadedMesh],
    loaded_distractors: Dict[str, LoadedMesh],
) -> List[_DrawableItem]:
    items: List[_DrawableItem] = []

    # Shared room enclosure, matching the Cycles/Blender scene: floor, ceiling,
    # side walls, and the wall behind the camera. This keeps the raster backends
    # from rendering the shelf and products against an empty gray void.
    room_parts = [
        ((0.0, 1.5, -0.025), (8.0, 8.0, 0.05), (0.76, 0.77, 0.79), 0.65, 0.0),
        ((0.0, 1.5, 2.80), (8.0, 8.0, 0.05), (0.95, 0.95, 0.95), 0.85, 0.0),
        ((-2.8, 1.0, 1.4), (0.05, 8.0, 3.0), (0.88, 0.89, 0.90), 0.80, 0.0),
        ((2.8, 1.0, 1.4), (0.05, 8.0, 3.0), (0.88, 0.89, 0.90), 0.80, 0.0),
        ((0.0, 3.5, 1.4), (8.0, 0.05, 3.0), (0.90, 0.91, 0.92), 0.80, 0.0),
    ]
    for center, size, color, roughness, metallic in room_parts:
        items.append(
            _DrawableItem(
                primitive=_box_mesh(
                    center=center,
                    size=size,
                    color_rgb=color,
                    roughness=roughness,
                    metallic=metallic,
                ),
                instance_id=0,
            )
        )

    # Shelf plinth, matching the full room/shelf scene used by Cycles.
    base_z = min(plan.shelf.tier_top_z) - 0.04 if plan.shelf.tier_top_z else 0.0
    if base_z > 0.02:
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
