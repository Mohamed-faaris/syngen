"""Procedural environment-room geometry shared by Blender and raster renderers.

Room layouts are environment-level data. The selected shelf and its preset remain
independent and can be reused in any environment.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple
from importlib import metadata


_FIXTURE_BUILDERS: Dict[str, Callable[[Dict[str, Any]], List[Dict[str, Any]]]] = {}


def register_environment_fixture(kind: str, builder: Callable[[Dict[str, Any]], List[Dict[str, Any]]]) -> None:
    """Register an external fixture type without modifying SynGen core geometry code."""
    key = kind.strip()
    if not key:
        raise ValueError("Fixture kind must not be empty")
    if key in _FIXTURE_BUILDERS:
        raise ValueError("Fixture builder already registered: {}".format(key))
    if not callable(builder):
        raise TypeError("Fixture builder must be callable")
    _FIXTURE_BUILDERS[key] = builder


def discover_environment_fixtures(group: str = "syngen.environment_fixtures") -> Tuple[str, ...]:
    """Load installed fixture builders from Python package entry points.

    Each entry point must resolve to a callable accepting one fixture mapping
    and returning a list of normalized geometry-part mappings.
    """
    try:
        entries = metadata.entry_points(group=group)
    except TypeError:  # Python 3.9 compatibility
        entries = metadata.entry_points().get(group, ())
    loaded = []
    for entry in entries:
        builder = entry.load()
        if not callable(builder):
            raise TypeError("Fixture entry point {} is not callable".format(entry.name))
        if entry.name not in _FIXTURE_BUILDERS:
            register_environment_fixture(entry.name, builder)
            loaded.append(entry.name)
    return tuple(loaded)


def _part(name: str, center: Sequence[float], size: Sequence[float],
          color: Sequence[float], roughness: float = 0.65,
          metallic: float = 0.0, shape: str = "box",
          rotation_rad: Sequence[float] = (0.0, 0.0, 0.0)) -> Dict[str, Any]:
    return {
        "name": name,
        "center": [float(v) for v in center],
        "size": [float(v) for v in size],
        "color_rgb": [float(v) for v in color],
        "roughness": float(roughness),
        "metallic": float(metallic),
        "shape": shape,
        "rotation_rad": [float(v) for v in rotation_rad],
    }


def _expand_fixture(fixture: Dict[str, Any]) -> List[Dict[str, Any]]:
    name = str(fixture["name"])
    kind = str(fixture.get("kind", "box"))
    custom_builder = _FIXTURE_BUILDERS.get(kind)
    if custom_builder is not None:
        return custom_builder(fixture)
    cx, cy, cz = (float(v) for v in fixture["center"])
    width, depth, height = (float(v) for v in fixture["size"])
    color = fixture["color_rgb"]
    rough = float(fixture.get("roughness", 0.65))
    metal = float(fixture.get("metallic", 0.0))
    parts: List[Dict[str, Any]] = []

    if kind == "box":
        return [_part(name, (cx, cy, cz), (width, depth, height), color, rough, metal)]

    if kind in {"shelf_bank", "server_rack"}:
        tiers = max(2, int(fixture.get("tier_count", 5)))
        frame_color = fixture.get("frame_color_rgb") or color
        deck_color = fixture.get("deck_color_rgb") or color
        post_w = max(0.035, min(0.07, width * 0.035))
        board_t = max(0.025, min(0.055, height / (tiers * 28)))
        back_t = max(0.018, width * 0.012) if fixture.get("back_panel", False) else 0.0
        item_palette = fixture.get("item_colors_rgb") or [
            [0.72, 0.28, 0.16], [0.16, 0.36, 0.62], [0.80, 0.67, 0.28],
            [0.34, 0.58, 0.30], [0.76, 0.76, 0.72], [0.52, 0.34, 0.22],
        ]
        # Four structural uprights make the room fixture visibly rack-like.
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                parts.append(_part(
                    f"{name}_post_{'l' if sx < 0 else 'r'}_{'back' if sy < 0 else 'front'}",
                    (cx + sx * (width * 0.5 - post_w * 0.5),
                     cy + sy * (depth * 0.5 - post_w * 0.5), cz),
                    (post_w, post_w, height), frame_color, rough, max(metal, 0.35),
                ))
        if back_t:
            parts.append(_part(f"{name}_back", (cx, cy - depth * 0.5 + back_t * 0.5, cz),
                               (width - post_w, back_t, height * 0.96),
                               fixture.get("back_color_rgb") or color, rough, metal))
        for idx in range(tiers):
            z = cz - height * 0.5 + (idx + 0.45) * height / tiers
            parts.append(_part(f"{name}_tier_{idx+1}", (cx, cy, z),
                               (width - post_w, depth - post_w, board_t),
                               deck_color, rough, metal))
            if fixture.get("front_beams", True):
                beam_h = board_t * 1.25
                parts.append(_part(f"{name}_beam_{idx+1}",
                                   (cx, cy + depth * 0.5 - post_w * 0.5, z),
                                   (width - post_w, post_w, beam_h),
                                   frame_color, rough, max(metal, 0.3)))
            if fixture.get("display_items", False):
                item_count = max(4, min(12, int(depth / 1.10)))
                item_depth = min(0.40, depth / item_count * 0.72)
                item_width = min(width * 0.72, 0.78)
                item_height = min(0.34, max(0.14, height / tiers * 0.48))
                for item_idx in range(item_count):
                    item_y = cy - depth * 0.5 + (item_idx + 0.5) * depth / item_count
                    item_color = item_palette[(item_idx + idx) % len(item_palette)]
                    # Alternate package sizes and colours across tiers.
                    scale = 0.78 if item_idx % 3 == 0 else 1.0
                    parts.append(_part(
                        f"{name}_stock_{idx+1}_{item_idx+1}",
                        (cx, item_y, z + board_t * 0.5 + item_height * scale * 0.5),
                        (item_width * scale, item_depth, item_height * scale),
                        item_color, 0.58, 0.0,
                    ))
        return parts

    if kind == "conveyor":
        belt_h = max(0.055, min(0.12, height * 0.16))
        belt_z = cz + height * 0.5 - belt_h * 0.5
        parts.append(_part(f"{name}_belt", (cx, cy, belt_z),
                           (width, depth, belt_h),
                           fixture.get("belt_color_rgb") or [0.12, 0.14, 0.16],
                           0.76, 0.08))
        rail_w = max(0.025, min(0.05, width * 0.025))
        for sx in (-1.0, 1.0):
            parts.append(_part(f"{name}_side_rail",
                               (cx + sx * (width * 0.5 - rail_w * 0.5), cy,
                                belt_z + belt_h * 0.45),
                               (rail_w, depth, belt_h * 0.8),
                               color, rough, max(metal, 0.35)))
        leg_h = max(0.08, height - belt_h)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                parts.append(_part(f"{name}_leg",
                                   (cx + sx * (width * 0.5 - rail_w),
                                    cy + sy * (depth * 0.5 - rail_w),
                                    cz - height * 0.5 + leg_h * 0.5),
                                   (rail_w, rail_w, leg_h), color, rough, max(metal, 0.35)))
        return parts

    if kind == "pallet_stack":
        pallet_h = max(0.09, min(0.16, height * 0.18))
        deck_color = fixture.get("pallet_color_rgb") or [0.44, 0.29, 0.15]
        for idx in range(5):
            x = cx - width * 0.42 + idx * width * 0.21
            parts.append(_part(f"{name}_pallet_slat_{idx}", (x, cy, cz - height * 0.5 + pallet_h * 0.5),
                               (width * 0.13, depth, pallet_h), deck_color, 0.84, 0.0))
        cargo_h = max(0.1, height - pallet_h)
        cargo_z = cz - height * 0.5 + pallet_h + cargo_h * 0.5
        cargo_color = fixture.get("cargo_color_rgb") or color
        parts.append(_part(f"{name}_cargo", (cx, cy, cargo_z),
                           (width * 0.94, depth * 0.94, cargo_h), cargo_color, 0.82, 0.0))
        return parts

    if kind in {"checkout", "workbench", "packing_table"}:
        body_h = height * 0.82
        top_h = max(0.035, height * 0.08)
        parts.append(_part(f"{name}_body", (cx, cy, cz - top_h * 0.5),
                           (width, depth, body_h), color, rough, metal))
        parts.append(_part(f"{name}_top", (cx, cy, cz + height * 0.5 - top_h * 0.5),
                           (width * 1.03, depth * 1.03, top_h),
                           fixture.get("top_color_rgb") or [0.18, 0.20, 0.22],
                           min(rough, 0.35), max(metal, 0.08)))
        if kind == "checkout":
            scanner_w = min(width * 0.22, 0.28)
            parts.append(_part(f"{name}_scanner", (cx - width * 0.24, cy, cz + height * 0.5 + 0.012),
                               (scanner_w, depth * 0.42, 0.018), [0.06, 0.08, 0.10], 0.12, 0.25))
        return parts

    if kind == "clutter_pile":
        import hashlib
        import math
        import numpy as np

        seed = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        count = int(fixture.get("object_count", 78))
        layer_count = max(1, int(fixture.get("layer_count", 3)))
        palette = fixture.get("item_colors_rgb") or [
            [0.53, 0.36, 0.66], [0.39, 0.61, 0.43], [0.70, 0.48, 0.56],
            [0.63, 0.70, 0.29], [0.30, 0.34, 0.69], [0.73, 0.56, 0.42],
            [0.48, 0.58, 0.57], [0.80, 0.80, 0.74], [0.30, 0.31, 0.34],
        ]
        # Dense staggered cells, not a flat scatter: each higher layer is inset
        # and slightly sparser so the result reads as a piled mound.
        layers = []
        remaining = count
        for layer_idx in range(layer_count):
            fraction = (layer_count - layer_idx) / layer_count
            cols = max(3, int(round((width / 0.49) * (0.72 + 0.28 * fraction))))
            rows = max(2, int(round((depth / 0.48) * (0.72 + 0.28 * fraction))))
            capacity = cols * rows
            layer_quota = min(remaining, max(1, int(round(count * (0.55 if layer_idx == 0 else 0.45 / max(1, layer_count - 1))))))
            if layer_idx == layer_count - 1:
                layer_quota = remaining
            candidates = [(ix, iy) for iy in range(rows) for ix in range(cols)]
            rng.shuffle(candidates)
            layers.append((layer_idx, cols, rows, candidates[:min(layer_quota, capacity)]))
            remaining -= min(layer_quota, capacity)
        if remaining > 0:
            layer_idx = layer_count
            cols = max(3, int(width / 0.42))
            rows = max(2, int(depth / 0.42))
            candidates = [(ix, iy) for iy in range(rows) for ix in range(cols)]
            rng.shuffle(candidates)
            layers.append((layer_idx, cols, rows, candidates[:remaining]))

        object_index = 0
        layer_step = height / max(2.0, layer_count + 0.55)
        for layer_idx, cols, rows, cells in layers:
            inset_x = width * 0.07 * layer_idx
            inset_y = depth * 0.06 * layer_idx
            usable_w = max(0.5, width - 2.0 * inset_x)
            usable_d = max(0.5, depth - 2.0 * inset_y)
            cell_w = usable_w / cols
            cell_d = usable_d / rows
            layer_base = max(0.015, layer_idx * layer_step)
            for ix, iy in cells:
                if object_index >= count:
                    break
                shape_roll = float(rng.random())
                shape = "box" if shape_roll < 0.70 else ("cylinder" if shape_roll < 0.88 else "sphere")
                sx = float(rng.uniform(cell_w * 0.68, cell_w * 1.08))
                sy = float(rng.uniform(cell_d * 0.70, cell_d * 1.08))
                sz = float(rng.uniform(0.30, 0.68))
                if shape == "sphere":
                    diameter = float(rng.uniform(0.27, min(0.44, cell_w * 0.88, cell_d * 0.88)))
                    sx = sy = sz = diameter
                elif shape == "cylinder":
                    diameter = float(rng.uniform(0.25, min(0.40, cell_w * 0.86, cell_d * 0.86)))
                    sx = sy = diameter
                    sz = float(rng.uniform(0.40, 0.78))
                x = cx - usable_w * 0.5 + (ix + 0.5) * cell_w + float(rng.uniform(-0.08, 0.08)) * cell_w
                y = cy - usable_d * 0.5 + (iy + 0.5) * cell_d + float(rng.uniform(-0.08, 0.08)) * cell_d
                z = layer_base + sz * 0.5
                if layer_idx == 0:
                    # A tight front row gives the mound a clear silhouette.
                    z = sz * 0.5
                color = palette[int(rng.integers(0, len(palette)))]
                if shape == "sphere":
                    roll = pitch = 0.0
                else:
                    roll = float(rng.uniform(-0.24, 0.24))
                    pitch = float(rng.uniform(-0.24, 0.24))
                    if rng.random() < 0.23:
                        roll = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.85))
                yaw = float(rng.uniform(-math.pi, math.pi))
                parts.append(_part(
                    f"{name}_{object_index:03d}", (x, y, z), (sx, sy, sz),
                    color, float(rng.uniform(0.42, 0.78)), 0.0,
                    shape=shape, rotation_rad=[roll, pitch, yaw],
                ))
                object_index += 1
        return parts

    if kind == "dining_table":
        top_t = max(0.035, min(0.07, height * 0.075))
        leg_w = max(0.055, min(0.09, min(width, depth) * 0.06))
        top_z = cz + height * 0.5 - top_t * 0.5
        parts.append(_part(f"{name}_tabletop", (cx, cy, top_z),
                           (width, depth, top_t), color, rough, metal))
        leg_h = max(0.25, height - top_t)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                parts.append(_part(f"{name}_leg",
                    (cx + sx * (width * 0.5 - leg_w), cy + sy * (depth * 0.5 - leg_w),
                     cz - height * 0.5 + leg_h * 0.5),
                    (leg_w, leg_w, leg_h), fixture.get("leg_color_rgb") or color, rough, metal))
        apron_h = min(0.11, height * 0.16)
        apron_z = top_z - top_t * 0.5 - apron_h * 0.5
        for sy in (-1.0, 1.0):
            parts.append(_part(f"{name}_apron_long",
                (cx, cy + sy * (depth * 0.5 - leg_w * 0.5), apron_z),
                (width - 2 * leg_w, leg_w * 0.65, apron_h),
                fixture.get("leg_color_rgb") or color, rough, metal))
        for sx in (-1.0, 1.0):
            parts.append(_part(f"{name}_apron_short",
                (cx + sx * (width * 0.5 - leg_w * 0.5), cy, apron_z),
                (leg_w * 0.65, depth - 2 * leg_w, apron_h),
                fixture.get("leg_color_rgb") or color, rough, metal))
        return parts

    if kind == "chair":
        seat_h = height * 0.45
        seat_t = max(0.035, height * 0.055)
        seat_z = cz - height * 0.5 + seat_h
        leg_w = max(0.035, min(0.055, min(width, depth) * 0.12))
        parts.append(_part(f"{name}_seat", (cx, cy, seat_z),
                           (width, depth, seat_t), color, rough, metal))
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                parts.append(_part(f"{name}_leg",
                    (cx + sx * (width * 0.5 - leg_w * 0.5),
                     cy + sy * (depth * 0.5 - leg_w * 0.5),
                     cz - height * 0.5 + seat_h * 0.5),
                    (leg_w, leg_w, seat_h), fixture.get("leg_color_rgb") or color, rough, metal))
        back_h = height * 0.48
        back_t = max(0.035, leg_w)
        parts.append(_part(f"{name}_back",
            (cx, cy - depth * 0.5 + back_t * 0.5,
             cz + height * 0.5 - back_h * 0.5),
            (width, back_t, back_h), fixture.get("back_color_rgb") or color, rough, metal))
        return parts

    if kind == "street_light":
        pole_w = max(0.08, min(0.13, width * 0.12))
        parts.append(_part(f"{name}_pole", (cx, cy, cz),
                           (pole_w, pole_w, height), color, rough, max(metal, 0.55)))
        arm_len = max(0.45, width * 0.7)
        arm_z = cz + height * 0.5 - 0.18
        parts.append(_part(f"{name}_arm", (cx + arm_len * 0.45, cy, arm_z),
                           (arm_len, pole_w * 0.7, pole_w * 0.7), color, rough, max(metal, 0.55)))
        parts.append(_part(f"{name}_lamp", (cx + arm_len * 0.9, cy, arm_z - 0.06),
                           (0.42, 0.22, 0.10), fixture.get("lamp_color_rgb") or [0.96, 0.88, 0.68], 0.22, 0.05))
        return parts

    if kind == "vehicle":
        wheel_r = min(height * 0.16, 0.28)
        wheel_w = max(0.12, depth * 0.12)
        body_h = height * 0.40
        body_z = cz - height * 0.5 + wheel_r + body_h * 0.5
        parts.append(_part(f"{name}_body", (cx, cy, body_z),
                           (width, depth, body_h), color, rough, metal))
        cabin_h = height * 0.42
        parts.append(_part(f"{name}_cabin",
            (cx - width * 0.12, cy, body_z + body_h * 0.5 + cabin_h * 0.5),
            (width * 0.47, depth * 0.88, cabin_h),
            fixture.get("glass_color_rgb") or [0.20, 0.32, 0.38], 0.18, 0.18))
        wheel_color = fixture.get("wheel_color_rgb") or [0.055, 0.06, 0.065]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                parts.append(_part(f"{name}_wheel",
                    (cx + sx * (width * 0.30), cy + sy * (depth * 0.5 - wheel_w * 0.5),
                     cz - height * 0.5 + wheel_r),
                    (wheel_r * 2, wheel_w, wheel_r * 2), wheel_color, 0.88, 0.0))
        return parts

    if kind == "display_case":
        base_h = height * 0.48
        glass_h = height * 0.48
        parts.append(_part(f"{name}_cabinet", (cx, cy, cz - height * 0.25),
                           (width, depth, base_h), color, rough, metal))
        glass_color = fixture.get("glass_color_rgb") or [0.45, 0.65, 0.72]
        glass_t = max(0.018, min(0.045, depth * 0.06))
        for sx in (-1.0, 1.0):
            parts.append(_part(f"{name}_glass_side",
                               (cx + sx * (width * 0.5 - glass_t * 0.5), cy,
                                cz + height * 0.24),
                               (glass_t, depth, glass_h), glass_color, 0.12, 0.12))
        parts.append(_part(f"{name}_glass_top", (cx, cy, cz + height * 0.48),
                           (width, depth, glass_t), glass_color, 0.10, 0.12))
        return parts

    raise ValueError(f"Unsupported environment fixture kind: {kind}")


def build_environment_geometry(room: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build room shell, floor markings and architectural/operational fixtures."""
    width = float(room.get("width_m", 8.0))
    depth = float(room.get("depth_m", 8.0))
    height = float(room.get("height_m", 3.0))
    floor_width = float(room.get("floor_width_m") or width)
    floor_depth = float(room.get("floor_depth_m") or depth)
    floor_color = room.get("floor_color_rgb", (0.76, 0.77, 0.79))
    wall_color = room.get("wall_color_rgb", (0.88, 0.89, 0.90))
    back_color = room.get("back_wall_color_rgb", wall_color)
    ceiling_color = room.get("ceiling_color_rgb", (0.95, 0.95, 0.95))
    parts = [
        _part("environment_floor", (0, 0, -0.025), (floor_width, floor_depth, 0.05),
              floor_color, room.get("floor_roughness", 0.72), room.get("floor_metallic", 0.0)),
    ]
    if room.get("walls_enabled", True):
        parts.extend([
            _part("environment_wall_left", (-width * 0.5, 0, height * 0.5),
                  (0.05, depth, height), wall_color, room.get("wall_roughness", 0.82)),
            _part("environment_wall_right", (width * 0.5, 0, height * 0.5),
                  (0.05, depth, height), wall_color, room.get("wall_roughness", 0.82)),
            _part("environment_wall_back", (0, -depth * 0.5, height * 0.5),
                  (width, 0.05, height), back_color, room.get("wall_roughness", 0.82)),
        ])
    if room.get("ceiling_enabled", True):
        parts.append(_part("environment_ceiling", (0, 0, height),
                           (width, depth, 0.05), ceiling_color,
                           room.get("ceiling_roughness", 0.88)))

    pattern = room.get("floor_pattern", "solid")
    if pattern in {"tile_grid", "safety_grid"}:
        spacing = float(room.get("floor_grid_spacing_m", 0.6))
        step = spacing if pattern == "tile_grid" else max(spacing * 2.0, 1.5)
        line_t = 0.006 if pattern == "tile_grid" else 0.018
        line_color = room.get("floor_grid_color_rgb", (0.62, 0.64, 0.66))
        x = -width * 0.5 + step
        idx = 0
        while x < width * 0.5:
            parts.append(_part(f"floor_joint_x_{idx}", (x, 0, 0.002),
                               (line_t, depth, 0.004), line_color, 0.85))
            x += step
            idx += 1
        y = -depth * 0.5 + step
        idx = 0
        while y < depth * 0.5:
            parts.append(_part(f"floor_joint_y_{idx}", (0, y, 0.002),
                               (width, line_t, 0.004), line_color, 0.85))
            y += step
            idx += 1

    for fixture in room.get("props", []):
        parts.extend(_expand_fixture(fixture))
    return parts
