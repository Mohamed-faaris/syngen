"""Compile renderer-neutral ScenePlans into shared drawable primitives."""

from __future__ import annotations

from typing import Dict, List

from syngen.assets.gltf_loader import LoadedMesh
from syngen.backends.software.rasterizer import _DrawableItem, _box_mesh, _transform_primitive
from syngen.placement.layout import ScenePlan


def collect_drawables(
    plan: ScenePlan,
    loaded_targets: Dict[str, LoadedMesh],
    loaded_distractors: Dict[str, LoadedMesh],
) -> List[_DrawableItem]:
    items: List[_DrawableItem] = []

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
                    primitive=_transform_primitive(prim, obj.position, obj.yaw_rad, 1.0),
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
            for prim in mesh.primitives:
                items.append(
                    _DrawableItem(
                        primitive=_transform_primitive(
                            prim, obj.position, obj.yaw_rad, obj.pbr_value_scale
                        ),
                        instance_id=obj.instance_id,
                    )
                )
    return items
