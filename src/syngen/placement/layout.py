"""Collision-free 3D shelf object layout, stacking, distractors, and robot-arm camera sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from syngen.assets.gltf_loader import LoadedMesh
from syngen.config.schemas import EnvironmentPresetConfig, PipelineConfig
from syngen.environments.lighting import SceneLighting, sample_scene_lighting
from syngen.environments.shelf_builder import ShelfSceneGeometry, build_shelf_geometry
from syngen.environments.room_builder import build_environment_geometry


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
    pose_position: Optional[Tuple[float, float, float]] = None  # object-local origin expressed in scene/base frame
    model_dimensions: Optional[Tuple[float, float, float]] = None  # unrotated object-local extents


@dataclass
class CameraPose:
    position: Tuple[float, float, float]
    look_at: Tuple[float, float, float]
    fov_deg: float
    roll_deg: float
    # Optional calibrated pinhole intrinsics, expressed in pixels at the
    # calibration resolution. When present they take precedence over FOV.
    fx: Optional[float] = None
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    calibration_width: Optional[int] = None
    calibration_height: Optional[int] = None

    def intrinsics(self, width: int, height: int) -> Tuple[float, float, float, float]:
        """Return (fx, fy, cx, cy) scaled to the requested output resolution."""
        calibrated = (self.fx, self.fy, self.cx, self.cy)
        if any(value is not None for value in calibrated):
            if any(value is None for value in calibrated):
                raise ValueError("Camera calibration requires fx, fy, cx and cy")
            if not self.calibration_width or not self.calibration_height:
                raise ValueError("Camera calibration requires calibration_width and calibration_height")
            if int(self.calibration_width) <= 0 or int(self.calibration_height) <= 0:
                raise ValueError("Camera calibration dimensions must be positive")
            if min(float(self.fx), float(self.fy)) <= 0:
                raise ValueError("Camera focal lengths must be positive")
            if float(self.cx) > float(self.calibration_width) or float(self.cy) > float(self.calibration_height):
                raise ValueError("Camera principal point must lie within the calibration image")
            sx = float(width) / float(self.calibration_width)
            sy = float(height) / float(self.calibration_height)
            return (float(self.fx) * sx, float(self.fy) * sy,
                    float(self.cx) * sx, float(self.cy) * sy)
        fy = 0.5 * float(height) / math.tan(math.radians(float(self.fov_deg)) * 0.5)
        return (fy, fy, float(width) * 0.5, float(height) * 0.5)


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
    environment: Dict[str, Any] = field(default_factory=dict)


# 3D occupied box record: (cx, cy, z_min, z_max, width_x, depth_y)
OccupiedBox3D = Tuple[float, float, float, float, float, float]


def _rotated_footprint(sx: float, sy: float, yaw: float) -> Tuple[float, float]:
    c = abs(math.cos(yaw))
    s = abs(math.sin(yaw))
    return (sx * c + sy * s, sx * s + sy * c)


def _within_shelf_bounds(
    x: float,
    y: float,
    z_min: float,
    z_max: float,
    fw: float,
    fd: float,
    shelf: ShelfSceneGeometry,
    board_thickness: float,
    tier_z: float,
    edge_margin: float,
) -> bool:
    half_x = 0.5 * shelf.shelf_width - edge_margin
    half_y = 0.5 * shelf.shelf_depth - edge_margin
    max_z = tier_z + shelf.tier_spacing - board_thickness - 0.012
    if abs(x) + 0.5 * fw > half_x:
        return False
    if abs(y) + 0.5 * fd > half_y:
        return False
    if z_min < tier_z - 1e-4 or z_max > max_z:
        return False
    return True


def _overlaps_3d(
    x: float,
    y: float,
    z_min: float,
    z_max: float,
    fw: float,
    fd: float,
    occupied: List[OccupiedBox3D],
    spacing: float,
    z_eps: float = 1e-3,
) -> bool:
    """Return True if the candidate 3D AABB intersects any occupied 3D box (with XY spacing)."""
    for ox, oy, oz0, oz1, ow, od in occupied:
        if z_max <= oz0 + z_eps or z_min >= oz1 - z_eps:
            continue
        if abs(x - ox) < 0.5 * (fw + ow) + spacing and abs(y - oy) < 0.5 * (fd + od) + spacing:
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
    """Create a complete, deterministic, 3D collision-free ScenePlan for one rendered frame."""
    rng = np.random.default_rng(seed)
    room_config = (
        env_preset.room.model_dump()
        if hasattr(env_preset.room, "model_dump")
        else env_preset.room.dict()
    )
    surface_type = room_config.get("surface_type", "shelf")
    if surface_type == "shelf":
        shelf = build_shelf_geometry(env_preset, rng)
    else:
        from syngen.environments.shelf_builder import ShelfSceneGeometry
        shelf = ShelfSceneGeometry(
            preset_name=env_preset.name,
            parts=[],
            tier_top_z=[float(room_config.get("surface_top_z_m", 0.0))],
            shelf_width=float(room_config.get("surface_width_m", 1.2)),
            shelf_depth=float(room_config.get("surface_depth_m", 0.45)),
            tier_spacing=float(room_config.get("surface_clearance_m", 2.0)),
        )
    lighting = sample_scene_lighting(env_preset, cfg.randomization.lighting, shelf.tier_top_z, rng)

    p_cfg = cfg.randomization.placement
    board_t = env_preset.shelf.board_thickness_m
    occupied_by_tier: Dict[int, List[OccupiedBox3D]] = {
        i: [] for i in range(len(shelf.tier_top_z))
    }

    # Pre-register shelf dividers in 3D so neither ground nor stacked objects ever intersect them
    if env_preset.shelf.has_dividers and env_preset.shelf.divider_count > 0:
        div_h = min(0.09, shelf.tier_spacing * 0.28)
        for tier_i, tz in enumerate(shelf.tier_top_z):
            for d_idx in range(1, env_preset.shelf.divider_count + 1):
                frac = d_idx / (env_preset.shelf.divider_count + 1)
                x_div = -0.5 * shelf.shelf_width + frac * shelf.shelf_width
                occupied_by_tier[tier_i].append((x_div, 0.0, tz, tz + div_h, 0.016, shelf.shelf_depth))

    objects: List[PlacedObject] = []
    next_instance_id = 1

    # Pick one primary shelf tier per frame (matching a robot arm approaching one shelf bay)
    focus_tier = int(rng.choice(len(shelf.tier_top_z)))
    active_tiers = list(range(len(shelf.tier_top_z)))
    row_aligned = rng.random() < p_cfg.row_alignment_prob

    # 1. Place target 3D models on the focused shelf bay with strict 3D collision checks
    for t_cfg in cfg.models.target_models:
        mesh = loaded_targets[t_cfg.name]
        ext = tuple(float(v) for v in mesh.extents)
        count = int(rng.integers(t_cfg.instances_per_scene.min, t_cfg.instances_per_scene.max + 1))
        placed_targets_this_model: List[Tuple[int, PlacedObject, int]] = []  # (tier, obj, stack_level)
        bay_center_x = float(rng.uniform(-0.22 * shelf.shelf_width, 0.22 * shelf.shelf_width))
        bay_half_span = min(0.28, 0.35 * shelf.shelf_width)

        for _ in range(count):
            tier_idx = focus_tier
            tier_z = shelf.tier_top_z[tier_idx]
            max_clear_h = shelf.tier_spacing - board_t - 0.015

            # Optional stacking onto an already-placed upright box (checked in 3D!)
            stacked = False
            stack_candidates = [
                (bt, bo, lvl)
                for (bt, bo, lvl) in placed_targets_this_model
                if lvl < t_cfg.max_stack_height and abs(bo.roll_rad) < 1e-3 and abs(bo.pitch_rad) < 1e-3
            ]
            if t_cfg.allow_stacking and stack_candidates and rng.random() < 0.25:
                base_tier, base_obj, base_lvl = stack_candidates[int(rng.integers(0, len(stack_candidates)))]
                stack_z0 = base_obj.position[2] + base_obj.extents[2]
                stack_z1 = stack_z0 + ext[2]
                yaw = base_obj.yaw_rad + math.radians(float(rng.uniform(-5.0, 5.0)))
                sx = base_obj.position[0] + float(rng.uniform(-0.005, 0.005))
                sy = base_obj.position[1] + float(rng.uniform(-0.005, 0.005))
                fw, fd = _rotated_footprint(ext[0], ext[1], yaw)
                if _within_shelf_bounds(
                    sx, sy, stack_z0, stack_z1, fw, fd, shelf, board_t, shelf.tier_top_z[base_tier], p_cfg.edge_margin_m
                ) and not _overlaps_3d(
                    sx, sy, stack_z0, stack_z1, fw, fd, occupied_by_tier[base_tier], p_cfg.min_spacing_m
                ):
                    occupied_by_tier[base_tier].append((sx, sy, stack_z0, stack_z1, fw, fd))
                    obj = PlacedObject(
                        instance_id=next_instance_id,
                        class_id=t_cfg.class_id,
                        name=t_cfg.name,
                        is_target=True,
                        model_path=t_cfg.path,
                        position=(sx, sy, stack_z0),
                        yaw_rad=yaw,
                        scale=t_cfg.scale,
                        target_height_m=t_cfg.target_height_m,
                        up_axis=t_cfg.up_axis,
                        extents=ext,
                        model_dimensions=ext,
                        pbr_roughness_delta=float(rng.uniform(*t_cfg.pbr_jitter.roughness_delta)),
                        pbr_metallic_delta=float(rng.uniform(*t_cfg.pbr_jitter.metallic_delta)),
                        pbr_value_scale=float(rng.uniform(*t_cfg.pbr_jitter.base_color_value_scale)),
                    )
                    objects.append(obj)
                    placed_targets_this_model.append((base_tier, obj, base_lvl + 1))
                    next_instance_id += 1
                    stacked = True

            if stacked:
                continue

            # Place directly on the focused shelf bay with diverse 3D orientations
            for _attempt in range(60):
                yaw = math.radians(float(rng.uniform(-10.0, 10.0))) if row_aligned else _sample_yaw(cfg, rng)
                roll_rad, pitch_rad = 0.0, 0.0
                eff_ext = ext
                r_orient = rng.random()
                if not row_aligned and r_orient < p_cfg.lying_flat_prob:
                    roll_rad = float(rng.choice([-0.5 * math.pi, 0.5 * math.pi]))
                    eff_ext = (ext[0], ext[2], ext[1])
                elif not row_aligned and r_orient < p_cfg.lying_flat_prob + p_cfg.side_lying_prob:
                    pitch_rad = float(rng.choice([-0.5 * math.pi, 0.5 * math.pi]))
                    eff_ext = (ext[2], ext[1], ext[0])

                if eff_ext[2] > max_clear_h:
                    continue

                fw, fd = _rotated_footprint(eff_ext[0], eff_ext[1], yaw)
                half_x = 0.5 * shelf.shelf_width - p_cfg.edge_margin_m - 0.5 * fw
                half_y = 0.5 * shelf.shelf_depth - p_cfg.edge_margin_m - 0.5 * fd
                if half_x <= 0.005 or half_y <= 0.005:
                    continue

                x_lo = max(-half_x, bay_center_x - bay_half_span)
                x_hi = min(half_x, bay_center_x + bay_half_span)
                x = float(rng.uniform(x_lo, x_hi)) if x_hi > x_lo else float(rng.uniform(-half_x, half_x))
                y_raw = float(rng.uniform(-half_y, half_y))
                y = float(np.clip(y_raw * (1.0 - p_cfg.front_bias) + half_y * p_cfg.front_bias, -half_y, half_y))
                z0, z1 = tier_z, tier_z + eff_ext[2]

                if _within_shelf_bounds(
                    x, y, z0, z1, fw, fd, shelf, board_t, tier_z, p_cfg.edge_margin_m
                ) and not _overlaps_3d(x, y, z0, z1, fw, fd, occupied_by_tier[tier_idx], p_cfg.min_spacing_m):
                    occupied_by_tier[tier_idx].append((x, y, z0, z1, fw, fd))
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
                        model_dimensions=ext,
                        pbr_roughness_delta=float(rng.uniform(*t_cfg.pbr_jitter.roughness_delta)),
                        pbr_metallic_delta=float(rng.uniform(*t_cfg.pbr_jitter.metallic_delta)),
                        pbr_value_scale=float(rng.uniform(*t_cfg.pbr_jitter.base_color_value_scale)),
                    )
                    objects.append(obj)
                    placed_targets_this_model.append((tier_idx, obj, 1))
                    next_instance_id += 1
                    break

    # 2. Place procedural & real 3D retail distractors with strict 3D collision checks
    d_cfg = cfg.models.distractors
    if d_cfg.enabled:
        proc = d_cfg.procedural_hard_negatives
        if proc.enabled and proc.color_palette_rgb:
            min_d, max_d = proc.count_range
            scaled_max = max(min_d, int(round(max_d * env_preset.clutter_multiplier)))
            num_dist = int(rng.integers(min_d, scaled_max + 1)) if scaled_max > min_d else min_d
            max_clear_h = shelf.tier_spacing - board_t - 0.02

            for d_idx in range(num_dist):
                tier_idx = int(rng.choice(active_tiers))
                tier_z = shelf.tier_top_z[tier_idx]
                w = float(rng.uniform(*proc.size_range_m.width))
                h = float(min(max_clear_h, rng.uniform(*proc.size_range_m.height)))
                d = float(rng.uniform(*proc.size_range_m.depth))
                color = proc.color_palette_rgb[int(rng.integers(0, len(proc.color_palette_rgb)))]
                for _attempt in range(30):
                    yaw = math.radians(float(rng.uniform(-20.0, 20.0)))
                    fw, fd = _rotated_footprint(w, d, yaw)
                    half_x = 0.5 * shelf.shelf_width - p_cfg.edge_margin_m - 0.5 * fw
                    half_y = 0.5 * shelf.shelf_depth - p_cfg.edge_margin_m - 0.5 * fd
                    if half_x <= 0.005 or half_y <= 0.005:
                        continue
                    x = float(rng.uniform(-half_x, half_x))
                    y = float(rng.uniform(-half_y, half_y))
                    z0, z1 = tier_z, tier_z + h
                    if _within_shelf_bounds(
                        x, y, z0, z1, fw, fd, shelf, board_t, tier_z, p_cfg.edge_margin_m
                    ) and not _overlaps_3d(x, y, z0, z1, fw, fd, occupied_by_tier[tier_idx], p_cfg.min_spacing_m):
                        occupied_by_tier[tier_idx].append((x, y, z0, z1, fw, fd))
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
                                model_dimensions=(w, d, h),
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
                tier_idx = focus_tier if (rng.random() < 0.75 or len(active_tiers) == 1) else int(rng.choice(active_tiers))
                tier_z = shelf.tier_top_z[tier_idx]
                for _attempt in range(40):
                    yaw = math.radians(float(rng.uniform(-40.0, 40.0)))
                    # Extra 10% safety padding on complex organic/bag meshes so curved edges never clip
                    fw, fd = _rotated_footprint(ext[0] * 1.10, ext[1] * 1.10, yaw)
                    half_x = 0.5 * shelf.shelf_width - p_cfg.edge_margin_m - 0.5 * fw
                    half_y = 0.5 * shelf.shelf_depth - p_cfg.edge_margin_m - 0.5 * fd
                    if half_x <= 0.005 or half_y <= 0.005:
                        continue
                    x = float(rng.uniform(-half_x, half_x))
                    y = float(rng.uniform(-half_y, half_y))
                    z0, z1 = tier_z, tier_z + ext[2]
                    if _within_shelf_bounds(
                        x, y, z0, z1, fw, fd, shelf, board_t, tier_z, p_cfg.edge_margin_m
                    ) and not _overlaps_3d(x, y, z0, z1, fw, fd, occupied_by_tier[tier_idx], p_cfg.min_spacing_m):
                        occupied_by_tier[tier_idx].append((x, y, z0, z1, fw, fd))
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
                                model_dimensions=ext,
                            )
                        )
                        break

    # 3. Sample robot arm wrist camera pose looking toward the placed targets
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
    min_cam_y = 0.5 * shelf.shelf_depth + 0.14
    cam_y = float(max(min_cam_y, look_at[1] + dist * math.cos(elev) * math.cos(azim)))
    tier_floor_z = shelf.tier_top_z[focus_tier]
    upper_board_bottom_z = tier_floor_z + shelf.tier_spacing - board_t
    raw_cam_z = float(look_at[2] + dist * math.sin(elev))
    # Keep robot wrist camera clear of the upper shelf underside
    cam_z = float(np.clip(raw_cam_z, tier_floor_z + 0.06, upper_board_bottom_z - 0.045))

    camera = CameraPose(
        position=(cam_x, cam_y, cam_z),
        look_at=(float(look_at[0]), float(look_at[1]), float(look_at[2])),
        fov_deg=float(rng.uniform(*cam_cfg.fov_deg_range)),
        roll_deg=float(rng.uniform(*cam_cfg.roll_deg_range)),
        fx=(cfg.camera_calibration.fx if cfg.camera_calibration else None),
        fy=(cfg.camera_calibration.fy if cfg.camera_calibration else None),
        cx=(cfg.camera_calibration.cx if cfg.camera_calibration else None),
        cy=(cfg.camera_calibration.cy if cfg.camera_calibration else None),
        calibration_width=(cfg.camera_calibration.width if cfg.camera_calibration else None),
        calibration_height=(cfg.camera_calibration.height if cfg.camera_calibration else None),
    )

    room_config["geometry_parts"] = build_environment_geometry(room_config)

    # Preserve the exact object-local origin transform. ScenePlan.position is
    # the ground-contact placement point; after rotation, the renderer offsets
    # the imported model pivot so its rotated bounds rest on that point.
    for obj in objects:
        mesh = loaded_targets.get(obj.name) or loaded_distractors.get(obj.name)
        if mesh is not None and mesh.primitives:
            vertices = np.concatenate([primitive.vertices for primitive in mesh.primitives], axis=0).astype(np.float64)
        else:
            sx, sy, sz = (obj.procedural_size or obj.extents)
            vertices = np.array([
                [x, y, z] for x in (-0.5 * sx, 0.5 * sx)
                for y in (-0.5 * sy, 0.5 * sy) for z in (0.0, sz)
            ], dtype=np.float64)
        cr, sr = math.cos(obj.roll_rad), math.sin(obj.roll_rad)
        cp, sp = math.cos(obj.pitch_rad), math.sin(obj.pitch_rad)
        cy, syaw = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        rz = np.array([[cy, -syaw, 0], [syaw, cy, 0], [0, 0, 1]], dtype=np.float64)
        rotated_vertices = vertices @ (rz @ ry @ rx).T
        bounds_min = rotated_vertices.min(axis=0)
        bounds_max = rotated_vertices.max(axis=0)
        px, py, pz = obj.position
        obj.pose_position = (
            float(px - 0.5 * (bounds_min[0] + bounds_max[0])),
            float(py - 0.5 * (bounds_min[1] + bounds_max[1])),
            float(pz - bounds_min[2]),
        )

    return ScenePlan(
        frame_index=frame_index,
        split=split,
        seed=seed,
        environment_name=env_preset.environment_name,
        shelf=shelf,
        lighting=lighting,
        objects=objects,
        camera=camera,
        environment=room_config,
    )
