"""Collision-free shelf object layout, stacking, distractors, and camera pose sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from syngen.assets.gltf_loader import LoadedMesh
from syngen.config.schemas import EnvironmentPresetConfig, PipelineConfig
from syngen.environments.lighting import SceneLighting, sample_scene_lighting
from syngen.environments.shelf_builder import ShelfSceneGeometry, build_shelf_geometry


@dataclass
class PlacedObject:
    instance_id: int               # Unique non-zero ID for target objects; 0 for distractors
    class_id: Optional[int]        # Target class ID or None for distractors
    name: str
    is_target: bool
    model_path: Optional[str]      # Path to .glb/.gltf or None for procedural box
    procedural_size: Optional[Tuple[float, float, float]] = None
    procedural_color_rgb: Optional[Tuple[float, float, float]] = None
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # Base center (x, y, z)
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    scale: float = 1.0
    target_height_m: Optional[float] = None
    up_axis: str = "Y"
    extents: Tuple[float, float, float] = (0.15, 0.15, 0.15)
    pbr_roughness_delta: float = 0.0
    pbr_metallic_delta: float = 0.0
    pbr_value_scale: float = 1.0


@dataclass
class CameraPose:
    position: Tuple[float, float, float]
    look_at: Tuple[float, float, float]
    fov_deg: float
    roll_deg: float


@dataclass
class ScenePlan:
    frame_index: int
    split: str
    seed: int
    environment_name: str
    shelf: ShelfSceneGeometry
    lighting: SceneLighting
    objects: List[PlacedObject] = field(default_factory=list)
    camera: Optional[CameraPose] = None


def _rotated_footprint(sx: float, sy: float, yaw: float) -> Tuple[float, float]:
    c = abs(math.cos(yaw))
    s = abs(math.sin(yaw))
    return (sx * c + sy * s, sx * s + sy * c)


def _overlaps_2d(
    x: float,
    y: float,
    w: float,
    d: float,
    occupied: List[Tuple[float, float, float, float]],
    spacing: float,
) -> bool:
    for ox, oy, ow, od in occupied:
        if abs(x - ox) < 0.5 * (w + ow) + spacing and abs(y - oy) < 0.5 * (d + od) + spacing:
            return True
    return False


def _sample_yaw(cfg: PipelineConfig, rng: np.random.Generator) -> float:
    p = cfg.randomization.placement
    if rng.random() < p.full_rotation_prob:
        return float(rng.uniform(-math.pi, math.pi))
    yaw_deg = float(rng.uniform(*p.yaw_jitter_deg_range))
    return math.radians(yaw_deg)


def plan_scene(
    frame_index: int,
    split: str,
    seed: int,
    cfg: PipelineConfig,
    env_preset: EnvironmentPresetConfig,
    loaded_targets: Dict[str, LoadedMesh],
    loaded_distractors: Dict[str, LoadedMesh],
) -> ScenePlan:
    """Create a complete, deterministic ScenePlan for one rendered frame."""
    rng = np.random.default_rng(seed)
    shelf = build_shelf_geometry(env_preset, rng)
    lighting = sample_scene_lighting(env_preset, cfg.randomization.lighting, shelf.tier_top_z, rng)

    p_cfg = cfg.randomization.placement
    occupied_by_tier: Dict[int, List[Tuple[float, float, float, float]]] = {
        i: [] for i in range(len(shelf.tier_top_z))
    }
    # Pre-register shelf dividers so boxes never intersect dividers
    if env_preset.shelf.has_dividers and env_preset.shelf.divider_count > 0:
        for tier_i in range(len(shelf.tier_top_z)):
            for d_idx in range(1, env_preset.shelf.divider_count + 1):
                frac = d_idx / (env_preset.shelf.divider_count + 1)
                x_div = -0.5 * shelf.shelf_width + frac * shelf.shelf_width
                occupied_by_tier[tier_i].append((x_div, 0.0, 0.015, shelf.shelf_depth))
    objects: List[PlacedObject] = []
    next_instance_id = 1

    # Pick one primary shelf tier per frame (matching a robot arm approaching one shelf bay)
    focus_tier = int(rng.choice(len(shelf.tier_top_z)))
    active_tiers = list(range(len(shelf.tier_top_z)))
    row_aligned = rng.random() < p_cfg.row_alignment_prob

    # 1. Place target 3D models concentrated on the focused shelf bay
    for t_cfg in cfg.models.target_models:
        mesh = loaded_targets[t_cfg.name]
        ext = tuple(float(v) for v in mesh.extents)
        count = int(rng.integers(t_cfg.instances_per_scene.min, t_cfg.instances_per_scene.max + 1))
        placed_targets_this_model: List[Tuple[int, PlacedObject]] = []
        # Cluster targets within a reachable bay zone so the wrist camera frames multiple boxes
        bay_center_x = float(rng.uniform(-0.22 * shelf.shelf_width, 0.22 * shelf.shelf_width))
        bay_half_span = min(0.28, 0.35 * shelf.shelf_width)

        for _ in range(count):
            tier_idx = focus_tier
            tier_z = shelf.tier_top_z[tier_idx]
            max_clear_h = shelf.tier_spacing - env_preset.shelf.board_thickness_m - 0.01

            # Optional stacking onto an already-placed identical box
            stacked = False
            if (
                t_cfg.allow_stacking
                and t_cfg.max_stack_height > 1
                and placed_targets_this_model
                and ext[2] * 2.0 < max_clear_h
                and rng.random() < 0.25
            ):
                base_tier, base_obj = placed_targets_this_model[int(rng.integers(0, len(placed_targets_this_model)))]
                stack_z = base_obj.position[2] + base_obj.extents[2]
                if stack_z + ext[2] < shelf.tier_top_z[base_tier] + max_clear_h:
                    yaw = base_obj.yaw_rad + math.radians(float(rng.uniform(-6.0, 6.0)))
                    obj = PlacedObject(
                        instance_id=next_instance_id,
                        class_id=t_cfg.class_id,
                        name=t_cfg.name,
                        is_target=True,
                        model_path=t_cfg.path,
                        position=(
                            base_obj.position[0] + float(rng.uniform(-0.006, 0.006)),
                            base_obj.position[1] + float(rng.uniform(-0.006, 0.006)),
                            stack_z,
                        ),
                        yaw_rad=yaw,
                        scale=t_cfg.scale,
                        target_height_m=t_cfg.target_height_m,
                        up_axis=t_cfg.up_axis,
                        extents=ext,
                        pbr_roughness_delta=float(rng.uniform(*t_cfg.pbr_jitter.roughness_delta)),
                        pbr_metallic_delta=float(rng.uniform(*t_cfg.pbr_jitter.metallic_delta)),
                        pbr_value_scale=float(rng.uniform(*t_cfg.pbr_jitter.base_color_value_scale)),
                    )
                    objects.append(obj)
                    next_instance_id += 1
                    stacked = True

            if stacked:
                continue

            # Place directly on the focused shelf bay with diverse 3D orientations
            for _attempt in range(50):
                yaw = math.radians(float(rng.uniform(-10.0, 10.0))) if row_aligned else _sample_yaw(cfg, rng)
                roll_rad, pitch_rad = 0.0, 0.0
                eff_ext = ext
                r_orient = rng.random()
                if not row_aligned and r_orient < p_cfg.lying_flat_prob:
                    # Lying flat on front or back face (swap Y and Z)
                    roll_rad = float(rng.choice([-0.5 * math.pi, 0.5 * math.pi]))
                    eff_ext = (ext[0], ext[2], ext[1])
                elif not row_aligned and r_orient < p_cfg.lying_flat_prob + p_cfg.side_lying_prob:
                    # Lying on narrow side (swap X and Z)
                    pitch_rad = float(rng.choice([-0.5 * math.pi, 0.5 * math.pi]))
                    eff_ext = (ext[2], ext[1], ext[0])

                fw, fd = _rotated_footprint(eff_ext[0], eff_ext[1], yaw)
                half_x = max(0.01, 0.5 * shelf.shelf_width - p_cfg.edge_margin_m - 0.5 * fw)
                half_y = max(0.01, 0.5 * shelf.shelf_depth - p_cfg.edge_margin_m - 0.5 * fd)
                x_lo = max(-half_x, bay_center_x - bay_half_span)
                x_hi = min(half_x, bay_center_x + bay_half_span)
                x = float(rng.uniform(x_lo, x_hi)) if x_hi > x_lo else float(rng.uniform(-half_x, half_x))
                y_raw = float(rng.uniform(-half_y, half_y))
                y = float(np.clip(y_raw * (1.0 - p_cfg.front_bias) + half_y * p_cfg.front_bias, -half_y, half_y))
                if not _overlaps_2d(x, y, fw, fd, occupied_by_tier[tier_idx], p_cfg.min_spacing_m):
                    occupied_by_tier[tier_idx].append((x, y, fw, fd))
                    obj = PlacedObject(
                        instance_id=next_instance_id,
                        class_id=t_cfg.class_id,
                        name=t_cfg.name,
                        is_target=True,
                        model_path=t_cfg.path,
                        position=(x, y, tier_z),
                        roll_rad=roll_rad,
                        pitch_rad=pitch_rad,
                        yaw_rad=yaw,
                        scale=t_cfg.scale,
                        target_height_m=t_cfg.target_height_m,
                        up_axis=t_cfg.up_axis,
                        extents=eff_ext,
                        pbr_roughness_delta=float(rng.uniform(*t_cfg.pbr_jitter.roughness_delta)),
                        pbr_metallic_delta=float(rng.uniform(*t_cfg.pbr_jitter.metallic_delta)),
                        pbr_value_scale=float(rng.uniform(*t_cfg.pbr_jitter.base_color_value_scale)),
                    )
                    objects.append(obj)
                    placed_targets_this_model.append((tier_idx, obj))
                    next_instance_id += 1
                    break

    # 2. Place procedural white/blue hard-negative distractors & optional custom distractor models
    d_cfg = cfg.models.distractors
    if d_cfg.enabled:
        proc = d_cfg.procedural_hard_negatives
        if proc.enabled and proc.color_palette_rgb:
            min_d, max_d = proc.count_range
            scaled_max = max(min_d, int(round(max_d * env_preset.clutter_multiplier)))
            num_dist = int(rng.integers(min_d, scaled_max + 1)) if scaled_max > min_d else min_d
            max_clear_h = shelf.tier_spacing - env_preset.shelf.board_thickness_m - 0.02

            for d_idx in range(num_dist):
                tier_idx = int(rng.choice(active_tiers))
                tier_z = shelf.tier_top_z[tier_idx]
                w = float(rng.uniform(*proc.size_range_m.width))
                h = float(min(max_clear_h, rng.uniform(*proc.size_range_m.height)))
                d = float(rng.uniform(*proc.size_range_m.depth))
                color = proc.color_palette_rgb[int(rng.integers(0, len(proc.color_palette_rgb)))]
                for _attempt in range(25):
                    yaw = math.radians(float(rng.uniform(-15.0, 15.0)))
                    fw, fd = _rotated_footprint(w, d, yaw)
                    half_x = max(0.01, 0.5 * shelf.shelf_width - p_cfg.edge_margin_m - 0.5 * fw)
                    half_y = max(0.01, 0.5 * shelf.shelf_depth - p_cfg.edge_margin_m - 0.5 * fd)
                    x = float(rng.uniform(-half_x, half_x))
                    y = float(rng.uniform(-half_y, half_y))
                    if not _overlaps_2d(x, y, fw, fd, occupied_by_tier[tier_idx], p_cfg.min_spacing_m):
                        occupied_by_tier[tier_idx].append((x, y, fw, fd))
                        objects.append(
                            PlacedObject(
                                instance_id=0,
                                class_id=None,
                                name=f"distractor_box_{d_idx}",
                                is_target=False,
                                model_path=None,
                                procedural_size=(w, d, h),
                                procedural_color_rgb=color,
                                position=(x, y, tier_z),
                                yaw_rad=yaw,
                                extents=(w, d, h),
                            )
                        )
                        break

        for custom_dist in d_cfg.custom_models:
            if custom_dist.name not in loaded_distractors:
                continue
            mesh = loaded_distractors[custom_dist.name]
            ext = tuple(float(v) for v in mesh.extents)
            d_count = int(
                rng.integers(
                    custom_dist.instances_per_scene.min,
                    custom_dist.instances_per_scene.max + 1,
                )
            )
            for _ in range(d_count):
                # Place 75% on the focused shelf bay so distractors appear alongside target boxes
                tier_idx = focus_tier if (rng.random() < 0.75 or len(active_tiers) == 1) else int(rng.choice(active_tiers))
                tier_z = shelf.tier_top_z[tier_idx]
                for _attempt in range(30):
                    yaw = math.radians(float(rng.uniform(-40.0, 40.0)))
                    fw, fd = _rotated_footprint(ext[0], ext[1], yaw)
                    half_x = max(0.01, 0.5 * shelf.shelf_width - p_cfg.edge_margin_m - 0.5 * fw)
                    half_y = max(0.01, 0.5 * shelf.shelf_depth - p_cfg.edge_margin_m - 0.5 * fd)
                    x = float(rng.uniform(-half_x, half_x))
                    y = float(rng.uniform(-half_y, half_y))
                    if not _overlaps_2d(x, y, fw, fd, occupied_by_tier[tier_idx], p_cfg.min_spacing_m):
                        occupied_by_tier[tier_idx].append((x, y, fw, fd))
                        objects.append(
                            PlacedObject(
                                instance_id=0,
                                class_id=None,
                                name=custom_dist.name,
                                is_target=False,
                                model_path=custom_dist.path,
                                position=(x, y, tier_z),
                                yaw_rad=yaw,
                                scale=custom_dist.scale,
                                target_height_m=custom_dist.target_height_m,
                                up_axis=custom_dist.up_axis,
                                extents=ext,
                            )
                        )
                        break

    # 3. Sample camera pose looking toward the placed targets (or shelf center)
    cam_cfg = cfg.randomization.camera
    target_positions = [
        (o.position[0], o.position[1], o.position[2] + 0.5 * o.extents[2])
        for o in objects
        if o.is_target
    ]
    if target_positions:
        anchor = np.mean(np.array(target_positions, dtype=np.float32), axis=0)
    else:
        anchor = np.array([0.0, 0.0, shelf.tier_top_z[focus_tier] + 0.05], dtype=np.float32)

    jitter = np.array(
        [
            rng.uniform(-cam_cfg.look_at_jitter_m[0], cam_cfg.look_at_jitter_m[0]),
            rng.uniform(-cam_cfg.look_at_jitter_m[1], cam_cfg.look_at_jitter_m[1]),
            rng.uniform(-cam_cfg.look_at_jitter_m[2], cam_cfg.look_at_jitter_m[2]),
        ],
        dtype=np.float32,
    )
    look_at = anchor + jitter

    dist = float(rng.uniform(*cam_cfg.distance_m_range))
    azim = math.radians(float(rng.uniform(*cam_cfg.azimuth_deg_range)))
    elev = math.radians(float(rng.uniform(*cam_cfg.elevation_deg_range)))
    cam_x = float(look_at[0] + dist * math.cos(elev) * math.sin(azim))
    # Keep robot wrist camera clearly in front of the shelf lip and strictly below the upper shelf underside
    min_cam_y = 0.5 * shelf.shelf_depth + 0.14
    cam_y = float(max(min_cam_y, look_at[1] + dist * math.cos(elev) * math.cos(azim)))
    tier_floor_z = shelf.tier_top_z[focus_tier]
    upper_board_bottom_z = tier_floor_z + shelf.tier_spacing - env_preset.shelf.board_thickness_m
    raw_cam_z = float(look_at[2] + dist * math.sin(elev))
    # Ensure unobstructed line-of-sight into the shelf bay without clipping the upper shelf board
    cam_z = float(np.clip(raw_cam_z, tier_floor_z + 0.06, upper_board_bottom_z - 0.045))

    camera = CameraPose(
        position=(cam_x, cam_y, cam_z),
        look_at=(float(look_at[0]), float(look_at[1]), float(look_at[2])),
        fov_deg=float(rng.uniform(*cam_cfg.fov_deg_range)),
        roll_deg=float(rng.uniform(*cam_cfg.roll_deg_range)),
    )

    return ScenePlan(
        frame_index=frame_index,
        split=split,
        seed=seed,
        environment_name=env_preset.name,
        shelf=shelf,
        lighting=lighting,
        objects=objects,
        camera=camera,
    )
