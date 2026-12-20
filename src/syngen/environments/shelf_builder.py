"""Procedural white-shelf geometry generator shared across both backends.

Coordinate convention (Z-up, right-handed):
- X: left (-) to right (+) along shelf width
- Y: back (-) to front (+) toward the camera/aisle
- Z: floor (0) to ceiling (+)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from syngen.config.schemas import EnvironmentPresetConfig, MaterialSpecConfig


@dataclass
class ShelfBoxPart:
    """Axis-aligned box primitive representing a structural part of the shelf."""

    name: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    color_rgb: Tuple[float, float, float]
    roughness: float
    metallic: float
    is_collider: bool = True


@dataclass
class ShelfSceneGeometry:
    preset_name: str
    parts: List[ShelfBoxPart]
    tier_top_z: List[float]
    shelf_width: float
    shelf_depth: float
    tier_spacing: float


def _sample_material(
    spec: MaterialSpecConfig,
    rng: np.random.Generator,
) -> Tuple[Tuple[float, float, float], float, float]:
    jitter = rng.uniform(-spec.color_jitter, spec.color_jitter, size=3)
    rgb = tuple(float(np.clip(c + j, 0.02, 0.99)) for c, j in zip(spec.base_color_rgb, jitter))
    rough = float(rng.uniform(*spec.roughness_range))
    metal = float(rng.uniform(*spec.metallic_range))
    return rgb, rough, metal


def build_shelf_geometry(
    preset: EnvironmentPresetConfig,
    rng: np.random.Generator,
) -> ShelfSceneGeometry:
    """Construct procedural white shelf boards, back panel, rails, and dividers."""
    s = preset.shelf
    m = preset.materials
    shelf_rgb, shelf_rough, shelf_metal = _sample_material(m.shelf_surface, rng)
    back_rgb, back_rough, back_metal = _sample_material(m.back_panel, rng)
    up_rgb, up_rough, up_metal = _sample_material(m.uprights, rng)
    wall_rgb, wall_rough, wall_metal = _sample_material(m.background_wall, rng)

    parts: List[ShelfBoxPart] = []
    tier_top_z: List[float] = []

    # One shared shelf builder supports multiple structural families. Presets select
    # the construction style; dimensions and materials remain data-driven.
    structure_style = getattr(s, "structure_style", "gondola")
    total_boards = s.num_tiers + 1
    for idx in range(total_boards):
        board_bottom = s.base_height_m + idx * s.tier_spacing_m
        board_center_z = board_bottom + 0.5 * s.board_thickness_m
        board_top = board_bottom + s.board_thickness_m
        if idx < s.num_tiers:
            tier_top_z.append(board_top)

        if structure_style == "wire":
            # Slatted/wire shelf surface: narrow full-depth bars instead of a solid board.
            slat_count = max(9, int(s.width_m / 0.075))
            for slat_idx in range(slat_count):
                x = -0.5 * s.width_m + (slat_idx + 0.5) * s.width_m / slat_count
                parts.append(ShelfBoxPart(
                    name=f"wire_slat_{idx}_{slat_idx}",
                    center=(x, 0.0, board_center_z),
                    size=(min(0.014, s.width_m / slat_count * 0.55), s.depth_m, s.board_thickness_m),
                    color_rgb=shelf_rgb, roughness=shelf_rough, metallic=max(0.35, shelf_metal),
                    is_collider=True,
                ))
        else:
            parts.append(ShelfBoxPart(
                name=f"shelf_board_{idx}",
                center=(0.0, 0.0, board_center_z),
                size=(s.width_m, s.depth_m, s.board_thickness_m),
                color_rgb=shelf_rgb, roughness=shelf_rough, metallic=shelf_metal,
                is_collider=True,
            ))

        if structure_style == "industrial" and idx < s.num_tiers:
            # Heavy front/rear load beams under every storage tier.
            beam_h = max(0.045, s.board_thickness_m * 1.8)
            for beam_name, y in (("front", 0.5 * s.depth_m - 0.025), ("rear", -0.5 * s.depth_m + 0.025)):
                parts.append(ShelfBoxPart(
                    name=f"storage_beam_{idx}_{beam_name}",
                    center=(0.0, y, board_center_z - 0.5 * beam_h),
                    size=(s.width_m + 0.035, 0.05, beam_h),
                    color_rgb=up_rgb, roughness=up_rough, metallic=max(0.45, up_metal),
                    is_collider=True,
                ))

        # Price-tag rail along the front lip of each shelf board
        if s.has_price_rail and idx < s.num_tiers:
            rail_h = min(0.036, s.board_thickness_m * 1.35)
            rail_d = 0.008
            parts.append(
                ShelfBoxPart(
                    name=f"price_rail_{idx}",
                    center=(0.0, 0.5 * s.depth_m + 0.5 * rail_d, board_center_z),
                    size=(s.width_m, rail_d, rail_h),
                    color_rgb=s.price_rail_color_rgb,
                    roughness=0.25,
                    metallic=0.05,
                    is_collider=False,
                )
            )

        # Optional shelf dividers on active tiers
        if s.has_dividers and s.divider_count > 0 and idx < s.num_tiers:
            div_h = min(0.09, s.tier_spacing_m * 0.28)
            div_t = 0.005
            for d_idx in range(1, s.divider_count + 1):
                frac = d_idx / (s.divider_count + 1)
                x_pos = -0.5 * s.width_m + frac * s.width_m
                parts.append(
                    ShelfBoxPart(
                        name=f"divider_{idx}_{d_idx}",
                        center=(x_pos, 0.0, board_top + 0.5 * div_h),
                        size=(div_t, s.depth_m * 0.92, div_h),
                        color_rgb=(0.90, 0.92, 0.94),
                        roughness=0.18,
                        metallic=0.05,
                        is_collider=False,
                    )
                )

    total_height = s.num_tiers * s.tier_spacing_m + s.board_thickness_m
    mid_z = s.base_height_m + 0.5 * total_height

    # Back panel
    if s.has_back_panel and s.back_panel_style != "open":
        panel_t = 0.015
        parts.append(
            ShelfBoxPart(
                name="shelf_back_panel",
                center=(0.0, -0.5 * s.depth_m - 0.5 * panel_t, mid_z),
                size=(s.width_m + 0.04, panel_t, total_height + 0.06),
                color_rgb=back_rgb,
                roughness=back_rough,
                metallic=back_metal,
                is_collider=True,
            )
        )

    # Upright framing differs by construction family.
    if s.has_side_uprights:
        post_w = 0.052 if structure_style == "industrial" else 0.032
        post_depth = 0.052 if structure_style == "industrial" else 0.06
        for side_name, sign in [("left", -1.0), ("right", 1.0)]:
            x = sign * (0.5 * s.width_m + 0.5 * post_w)
            if structure_style == "industrial":
                for depth_name, y in (("front", 0.5 * s.depth_m - 0.025), ("rear", -0.5 * s.depth_m + 0.025)):
                    parts.append(ShelfBoxPart(
                        name=f"industrial_post_{side_name}_{depth_name}",
                        center=(x, y, mid_z), size=(post_w, post_depth, total_height + 0.12),
                        color_rgb=up_rgb, roughness=up_rough, metallic=max(0.45, up_metal),
                        is_collider=True,
                    ))
            elif structure_style == "wood_cabinet":
                parts.append(ShelfBoxPart(
                    name=f"cabinet_side_{side_name}",
                    center=(x, 0.0, mid_z), size=(post_w, s.depth_m, total_height + 0.10),
                    color_rgb=up_rgb, roughness=up_rough, metallic=up_metal, is_collider=True,
                ))
            else:
                parts.append(ShelfBoxPart(
                    name=f"upright_{side_name}",
                    center=(x, -0.5 * s.depth_m + 0.04, mid_z),
                    size=(post_w, post_depth, total_height + 0.10),
                    color_rgb=up_rgb, roughness=up_rough, metallic=up_metal, is_collider=True,
                ))

    # Distant store background wall so camera edges never see empty void
    parts.append(
        ShelfBoxPart(
            name="background_wall",
            center=(0.0, -0.5 * s.depth_m - 0.35, mid_z),
            size=(s.width_m * 3.5, 0.05, total_height * 2.5),
            color_rgb=wall_rgb,
            roughness=wall_rough,
            metallic=wall_metal,
            is_collider=False,
        )
    )

    return ShelfSceneGeometry(
        preset_name=preset.name,
        parts=parts,
        tier_top_z=tier_top_z,
        shelf_width=s.width_m,
        shelf_depth=s.depth_m,
        tier_spacing=s.tier_spacing_m,
    )
