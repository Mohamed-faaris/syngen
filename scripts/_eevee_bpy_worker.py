"""Blender 3.x-compatible Cycles worker for the full-scene renderer benchmark.

This intentionally uses bpy directly so it can run with the native ARM64 Blender
package on Jetson, where BlenderProc's automatic Linux download is x86-64 only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np


def patch_arm_cuda_kernel_source() -> str | None:
    # Blender 3.x on ARM64 checks __aarch64__ before __KERNEL_CUDA__.
    # NVCC then sees ARM's %w inline-assembly operand while compiling CUDA.
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        return None

    for addon_root in map(Path, bpy.utils.script_paths(subdir="addons")):
        source = addon_root / "cycles" / "source" / "util" / "math.h"
        if not source.is_file():
            continue
        text = source.read_text(encoding="utf-8")
        cuda_guard = text.find("#if defined(__KERNEL_CUDA__)")
        arm_guard = text.find("#elif defined(__aarch64__) || defined(_M_ARM64)")
        if cuda_guard >= 0 and arm_guard >= 0 and cuda_guard < arm_guard:
            return str(source)

        old = "\n".join([
            "#if defined(__aarch64__) || defined(_M_ARM64)",
            "  /* Assume the rbit is always available on 64bit ARM architecture. */",
            '  __asm__("rbit %w0, %w1" : "=r"(x) : "r"(x));',
            "  return x;",
            "#elif defined(__arm__) && ((__ARM_ARCH > 7) || __ARM_ARCH == 6 && __ARM_ARCH_ISA_THUMB >= 2)",
            "  /* This ARM instruction is available in ARMv6T2 and above.",
            "   * This 32-bit Thumb instruction is available in ARMv6T2 and above. */",
            '  __asm__("rbit %0, %1" : "=r"(x) : "r"(x));',
            "  return x;",
            "#elif defined(__KERNEL_CUDA__)",
            "  return __brev(x);",
        ])
        new = "\n".join([
            "#if defined(__KERNEL_CUDA__)",
            "  /* CUDA device compilation on ARM64 must use the CUDA intrinsic, not host ARM asm. */",
            "  return __brev(x);",
            "#elif defined(__aarch64__) || defined(_M_ARM64)",
            "  /* Assume the rbit is always available on 64bit ARM architecture. */",
            '  __asm__("rbit %w0, %w1" : "=r"(x) : "r"(x));',
            "  return x;",
            "#elif defined(__arm__) && ((__ARM_ARCH > 7) || __ARM_ARCH == 6 && __ARM_ARCH_ISA_THUMB >= 2)",
            "  /* This ARM instruction is available in ARMv6T2 and above.",
            "   * This 32-bit Thumb instruction is available in ARMv6T2 and above. */",
            '  __asm__("rbit %0, %1" : "=r"(x) : "r"(x));',
            "  return x;",
        ])
        if old not in text:
            continue
        backup = source.with_suffix(source.suffix + ".pre-syngen-cuda-arm-fix")
        if not backup.exists():
            shutil.copy2(source, backup)
        source.write_text(text.replace(old, new, 1), encoding="utf-8")
        print(f"ARM_CUDA_SOURCE_PATCH {source}", flush=True)
        return str(source)

    raise RuntimeError(
        "CUDA on ARM64 requires a Cycles math.h compatibility patch, but "
        "cycles/source/util/math.h was not found under Blender add-on paths"
    )


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def principled_material(name, color, roughness=0.65, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*[float(v) for v in color], 1.0)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*[float(v) for v in color], 1.0)
        bsdf.inputs["Roughness"].default_value = float(roughness)
        bsdf.inputs["Metallic"].default_value = float(metallic)
    return mat


def create_box(name, center, size, color, roughness=0.65, metallic=0.0, instance_id=0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(center))
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = tuple(float(v) for v in size)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(principled_material(f"mat_{name}", color, roughness, metallic))
    obj.pass_index = int(instance_id)
    return obj


def world_bbox(mesh_objects):
    bpy.context.view_layer.update()
    points = []
    for obj in mesh_objects:
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ mathutils.Vector(corner))
    if not points:
        raise RuntimeError("Imported model contains no mesh bounds")
    return (
        [min(p[i] for p in points) for i in range(3)],
        [max(p[i] for p in points) for i in range(3)],
    )


def import_model_object(spec, instance_cache=None):
    path = str(spec["model_path"])
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    instance_cache = instance_cache if instance_cache is not None else {}
    cached = instance_cache.get(path)
    if cached is None:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=path)
        created = [obj for obj in bpy.data.objects if obj not in before]
        mesh_objects = [obj for obj in created if obj.type == "MESH"]
        if not mesh_objects:
            raise RuntimeError(f"No mesh objects imported: {path}")

        roots = [obj for obj in created if obj.parent is None or obj.parent not in created]
        pivot = bpy.data.objects.new(f"pivot_{spec['name']}_{spec['instance_id']}", None)
        bpy.context.scene.collection.objects.link(pivot)
        for root in roots:
            world_matrix = root.matrix_world.copy()
            root.parent = pivot
            root.matrix_world = world_matrix
        instance_cache[path] = (created, pivot, mesh_objects)
    else:
        # Blender Object.copy() shares the mesh datablock by default, matching
        # Alt+D linked duplicates: transform/object state is unique; geometry,
        # UVs, materials and image textures are shared.
        source_objects, source_pivot, source_mesh_objects = cached
        pivot = bpy.data.objects.new(f"pivot_{spec['name']}_{spec['instance_id']}", None)
        bpy.context.scene.collection.objects.link(pivot)
        clones = {}
        for source in source_objects:
            clone = source.copy()
            bpy.context.scene.collection.objects.link(clone)
            clones[source] = clone
        for source, clone in clones.items():
            if source.parent == source_pivot:
                clone.parent = pivot
            elif source.parent in clones:
                clone.parent = clones[source.parent]
            else:
                clone.parent = None
        mesh_objects = [clones[obj] for obj in source_mesh_objects]

    scale = float(spec.get("scale", 1.0))
    target_height = spec.get("target_height_m")
    if target_height:
        _, vmax = world_bbox(mesh_objects)
        vmin, vmax = world_bbox(mesh_objects)
        current_height = float(vmax[2] - vmin[2])
        if current_height > 1e-8:
            scale = float(target_height) / current_height

    pivot.scale = (scale, scale, scale)
    pivot.rotation_euler = (
        float(spec.get("roll_rad", 0.0)),
        float(spec.get("pitch_rad", 0.0)),
        float(spec.get("yaw_rad", 0.0)),
    )
    bpy.context.view_layer.update()
    vmin, vmax = world_bbox(mesh_objects)
    px, py, pz = [float(v) for v in spec["position"]]
    pivot.location = (
        px - 0.5 * (vmin[0] + vmax[0]),
        py - 0.5 * (vmin[1] + vmax[1]),
        pz - vmin[2],
    )
    bpy.context.view_layer.update()

    for obj in mesh_objects:
        obj.pass_index = int(spec["instance_id"])
    if str(bpy.context.scene.render.engine) == "BLENDER_EEVEE":
        bmin, bmax = world_bbox(mesh_objects)
        print("EEVEE_WORLD_BOUNDS", int(spec["instance_id"]), [round(float(v), 5) for v in bmin], [round(float(v), 5) for v in bmax], flush=True)
    return mesh_objects


def create_environment_part(part):
    shape = part.get("shape", "box")
    center = tuple(part["center"])
    size = tuple(float(v) for v in part["size"])
    if shape == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.5, depth=1.0, location=center)
        obj = bpy.context.object
        obj.dimensions = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.name = part.get("name", "environment_cylinder")
        obj.data.materials.append(principled_material(
            f"mat_{obj.name}", part["color_rgb"],
            float(part.get("roughness", 0.65)), float(part.get("metallic", 0.0))))
    elif shape == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.5, location=center)
        obj = bpy.context.object
        obj.dimensions = size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.name = part.get("name", "environment_sphere")
        obj.data.materials.append(principled_material(
            f"mat_{obj.name}", part["color_rgb"],
            float(part.get("roughness", 0.65)), float(part.get("metallic", 0.0))))
    else:
        obj = create_box(
            part.get("name", "environment_part"), center, size,
            tuple(part["color_rgb"]), float(part.get("roughness", 0.65)),
            float(part.get("metallic", 0.0)))
    rotation = part.get("rotation_rad", (0.0, 0.0, 0.0))
    obj.rotation_euler = tuple(float(v) for v in rotation)
    return obj


def build_room(shelf, environment=None):
    sw = float(shelf["shelf_width"])
    sd = float(shelf["shelf_depth"])
    room = environment or {}
    for part in room.get("geometry_parts", []):
        create_environment_part(part)
    tiers = shelf["tier_top_z"]
    base_z = min(tiers) - 0.04 if tiers else 0
    if (environment or {}).get("surface_type", "shelf") == "shelf" and base_z > 0.02:
        create_box("shelf_plinth", (0, 0, base_z * 0.5),
                   (sw, sd, base_z), (0.84, 0.85, 0.87), 0.50, 0.10)


def setup_world(lighting):
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("SynGenWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    background = nodes.new("ShaderNodeBackground")
    output = nodes.new("ShaderNodeOutputWorld")
    nodes["Background"].inputs["Color"].default_value = (*lighting["ambient_rgb"], 1.0)
    background.inputs["Strength"].default_value = float(min(max(lighting["ambient_strength"], 0.32), 0.48))
    hdri_path = lighting.get("hdri_path")
    if hdri_path and Path(hdri_path).is_file():
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(hdri_path, check_existing=True)
        world.node_tree.links.new(env.outputs["Color"], background.inputs["Color"])
    world.node_tree.links.new(background.outputs["Background"], output.inputs["Surface"])


def aim_light_at(light_obj, target_xyz):
    direction = mathutils.Vector(target_xyz) - light_obj.location
    light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_lighting(plan):
    """Use the same randomized key/fill/under-shelf rig as the production BlenderProc worker."""
    lighting = plan["lighting"]
    shelf = plan["shelf"]
    camera = plan["camera"]
    target = camera["look_at"]
    rng = __import__("numpy").random.default_rng(int(plan.get("seed", 42)) + 313)

    setup_world(lighting)
    if plan.get("environment", {}).get("layout") == "clutter_only":
        world = bpy.context.scene.world
        background = next((node for node in world.node_tree.nodes if node.type == "BACKGROUND"), None)
        if background is not None:
            # Remove the studio HDRI connection for a clean dark cyclorama-style backdrop.
            for link in list(world.node_tree.links):
                if link.to_node == background and link.to_socket == background.inputs["Color"]:
                    world.node_tree.links.remove(link)
            background.inputs["Color"].default_value = (0.022, 0.026, 0.034, 1.0)
            background.inputs["Strength"].default_value = 0.65

    # Environment-scale lighting. The legacy 22–62 W key/fill pair was designed
    # for a 1 m shelf close-up and left room-sized scenes severely under-lit.
    room = plan.get("environment", {})
    layout = room.get("layout", "")
    room_w = float(room.get("width_m", 8.0))
    room_d = float(room.get("depth_m", 8.0))
    room_h = float(room.get("height_m", 3.0))
    base_rgb = lighting["ambient_rgb"]

    if layout == "clutter_only":
        energy = 190.0
    if layout == "road":
        world = bpy.context.scene.world
        nodes = world.node_tree.nodes
        background = next((node for node in nodes if node.type == "BACKGROUND"), None)
        output = next((node for node in nodes if node.type == "OUTPUT_WORLD"), None)
        if background is not None and output is not None:
            try:
                sky = nodes.new("ShaderNodeTexSky")
                sky.sky_type = "NISHITA"
                sky.sun_elevation = math.radians(35.0)
                sky.sun_rotation = math.radians(225.0)
                sky.air_density = 1.0
                sky.dust_density = 0.7
                world.node_tree.links.new(sky.outputs["Color"], background.inputs["Color"])
                background.inputs["Strength"].default_value = 0.75
            except Exception:
                background.inputs["Color"].default_value = (0.42, 0.58, 0.76, 1.0)
                background.inputs["Strength"].default_value = 0.65
        sun_data = bpy.data.lights.new("SynGen_Outdoor_Sun", type="SUN")
        sun_obj = bpy.data.objects.new("SynGen_Outdoor_Sun", sun_data)
        bpy.context.scene.collection.objects.link(sun_obj)
        sun_obj.location = (6.0, -8.0, 14.0)
        sun_data.color = tuple(float(v) for v in base_rgb)
        sun_data.energy = 2.2
        sun_data.angle = math.radians(0.65)
        sun_data.use_shadow = True
        aim_light_at(sun_obj, (0.0, 0.0, 0.0))
        return

    # Two or three rows of broad ceiling panels, sized for the actual room.
    nx = max(2, min(3, int(math.ceil(room_w / 9.0))))
    ny = max(2, min(3, int(math.ceil(room_d / 9.0))))
    xs = [0.0] if nx == 1 else [
        -0.30 * room_w + i * (0.60 * room_w / (nx - 1)) for i in range(nx)
    ]
    ys = [0.0] if ny == 1 else [
        -0.28 * room_d + i * (0.56 * room_d / (ny - 1)) for i in range(ny)
    ]
    room_area = room_w * room_d
    if layout == "clutter_only":
        energy = 155.0
    elif room_h >= 7.0:
        energy = 610.0
    elif room_area < 100.0:
        energy = 115.0
    elif room_area < 500.0:
        energy = 190.0
    else:
        energy = 255.0
    panel_size = max(2.0, min(5.0, min(room_w / nx, room_d / ny) * 0.58))
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            data = bpy.data.lights.new(f"SynGen_Room_Panel_{ix}_{iy}", type="AREA")
            obj = bpy.data.objects.new(data.name, data)
            bpy.context.scene.collection.objects.link(obj)
            obj.location = (x, y, room_h - 0.22)
            data.color = tuple(float(v) for v in base_rgb)
            data.energy = energy
            data.shape = "RECTANGLE"
            data.size = panel_size
            data.size_y = panel_size * 0.55
            data.use_shadow = (ix == 0 and iy == 0)
            aim_light_at(obj, (x * 0.35, y * 0.35, 0.55))
    # A soft frontal fill prevents the near side of deep rooms from falling black.
    fill_data = bpy.data.lights.new("SynGen_Room_Front_Fill", type="AREA")
    fill_obj = bpy.data.objects.new(fill_data.name, fill_data)
    bpy.context.scene.collection.objects.link(fill_obj)
    fill_obj.location = (0.0, room_d * 0.40, min(3.2, room_h * 0.58))
    fill_data.color = tuple(float(v) for v in base_rgb)
    fill_data.energy = energy * (0.34 if layout == "clutter_only" else 0.30)
    fill_data.shape = "RECTANGLE"
    fill_data.size = min(room_w * 0.55, 8.0)
    fill_data.size_y = min(room_h * 0.65, 3.5)
    fill_data.use_shadow = False
    aim_light_at(fill_obj, (0.0, 0.0, 0.9))
    return

    base_rgb = lighting["ambient_rgb"]
    overhead = next(
        (light for light in lighting["lights"] if light["kind"] == "area_overhead"),
        lighting["lights"][0],
    )
    key_x = float(rng.uniform(-1.35, 1.35))
    key_y = float(rng.uniform(0.95, 1.75))
    key_z = float(rng.uniform(1.65, 2.45))
    key_energy = float(rng.uniform(22.0, 62.0)) * float(overhead["intensity"])

    key_data = bpy.data.lights.new("SynGen_Key_Area", type="AREA")
    key_obj = bpy.data.objects.new("SynGen_Key_Area", key_data)
    bpy.context.scene.collection.objects.link(key_obj)
    key_obj.location = (key_x, key_y, key_z)
    key_data.color = tuple(float(v) for v in base_rgb)
    key_data.energy = key_energy
    key_data.shape = "RECTANGLE"
    key_data.size = float(rng.uniform(0.7, 1.4))
    key_data.size_y = float(rng.uniform(0.4, 0.9))
    key_data.use_shadow = True
    aim_light_at(key_obj, target)

    # Keep the same 65% opposite-side fill probability as the production worker.
    if rng.random() < 0.65:
        fill_data = bpy.data.lights.new("SynGen_Fill_Area", type="AREA")
        fill_obj = bpy.data.objects.new("SynGen_Fill_Area", fill_data)
        bpy.context.scene.collection.objects.link(fill_obj)
        fill_obj.location = (
            -__import__("numpy").sign(key_x or 1.0) * float(rng.uniform(0.9, 1.6)),
            1.45,
            float(rng.uniform(1.1, 1.9)),
        )
        fill_data.color = tuple(float(v) for v in base_rgb)
        fill_data.energy = key_energy * float(rng.uniform(0.18, 0.42))
        fill_data.shape = "RECTANGLE"
        fill_data.size = 1.0
        fill_data.size_y = 0.6
        fill_data.use_shadow = True
        aim_light_at(fill_obj, target)

    # Under-shelf lights are deliberately low-power (about 1–4 W), not
    # multiplied by 110 as in the first benchmark worker.
    strip = next(
        (light for light in lighting["lights"] if light["kind"] == "strip_undershelf"),
        None,
    )
    if strip is not None:
        for index, tier_z in enumerate(shelf["tier_top_z"]):
            strip_data = bpy.data.lights.new(f"SynGen_Undershelf_{index}", type="AREA")
            strip_obj = bpy.data.objects.new(strip_data.name, strip_data)
            bpy.context.scene.collection.objects.link(strip_obj)
            strip_obj.location = (
                0.0,
                float(shelf["shelf_depth"]) * 0.24,
                float(tier_z) + float(shelf["tier_spacing"]) - 0.042,
            )
            strip_data.color = tuple(float(v) for v in strip["color_rgb"])
            strip_data.energy = float(rng.uniform(3.0, 7.5)) * float(strip["intensity"])
            strip_data.shape = "RECTANGLE"
            strip_data.size = float(shelf["shelf_width"]) * 0.85
            strip_data.size_y = 0.035
            strip_data.use_shadow = True
            aim_light_at(strip_obj, [0.0, -float(shelf["shelf_depth"]) * 0.12, float(tier_z)])


def setup_camera(camera_spec, width, height):
    data = bpy.data.cameras.new("SynGenCamera")
    obj = bpy.data.objects.new("SynGenCamera", data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = tuple(float(v) for v in camera_spec["position"])
    forward = mathutils.Vector(camera_spec["look_at"]) - mathutils.Vector(camera_spec["position"])
    quat = forward.to_track_quat("-Z", "Y")
    roll = math.radians(float(camera_spec.get("roll_deg", 0.0)))
    quat = quat @ mathutils.Quaternion((0.0, 0.0, 1.0), roll)
    obj.rotation_euler = quat.to_euler()
    data.type = "PERSP"
    calibrated = all(camera_spec.get(key) is not None for key in ("fx", "fy", "cx", "cy"))
    if calibrated:
        sx = float(width) / float(camera_spec["calibration_width"])
        sy = float(height) / float(camera_spec["calibration_height"])
        fx = float(camera_spec["fx"]) * sx
        fy = float(camera_spec["fy"]) * sy
        cx = float(camera_spec["cx"]) * sx
        cy = float(camera_spec["cy"]) * sy
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = 36.0
        data.lens = fx * data.sensor_width / float(width)
        data.shift_x = (cx - width * 0.5) / float(width)
        data.shift_y = (height * 0.5 - cy) / float(height)
        bpy.context.scene.render.pixel_aspect_x = 1.0
        bpy.context.scene.render.pixel_aspect_y = fx / max(fy, 1e-8)
    else:
        data.sensor_fit = "VERTICAL"
        data.sensor_height = 36.0
        data.lens = 18.0 / math.tan(math.radians(float(camera_spec["fov_deg"])) * 0.5)
    data.clip_start = 0.02
    data.clip_end = 100.0
    bpy.context.scene.camera = obj
    return obj


def apply_camera_frustum_culling(camera_obj, mesh_objects):
    """Hide product meshes outside the camera frustum from camera rays only.

    Shadow, diffuse, glossy and transmission visibility stay enabled, so an
    off-camera object can still illuminate or cast a shadow into the image.
    """
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    frame = camera_obj.data.view_frame(scene=scene)
    x_slopes = [float(v.x / -v.z) for v in frame]
    y_slopes = [float(v.y / -v.z) for v in frame]
    left, right = min(x_slopes), max(x_slopes)
    bottom, top = min(y_slopes), max(y_slopes)
    culled = []
    for obj in mesh_objects:
        corners = [
            camera_obj.matrix_world.inverted() @ (obj.matrix_world @ mathutils.Vector(corner))
            for corner in obj.bound_box
        ]
        depths = [-float(v.z) for v in corners]
        if max(depths) <= 0.0:
            outside = True
        elif min(depths) <= 0.0:
            outside = False
        else:
            outside = (
                all(float(v.x) - left * depth < 0.0 for v, depth in zip(corners, depths))
                or all(float(v.x) - right * depth > 0.0 for v, depth in zip(corners, depths))
                or all(float(v.y) - bottom * depth < 0.0 for v, depth in zip(corners, depths))
                or all(float(v.y) - top * depth > 0.0 for v, depth in zip(corners, depths))
            )
        if outside:
            obj.visible_camera = False
            culled.append(obj.name)
    return culled


def render_one(plan, manifest, output_dir):
    clear_scene()
    scene = bpy.context.scene
    engine = str(manifest.get("engine", "BLENDER_EEVEE")).upper()
    cycles_prefs = bpy.context.preferences.addons["cycles"].preferences
    requested_device = "Eevee/OpenGL" if engine in {"BLENDER_EEVEE", "EEVEE"} else str(manifest.get("cycles_device", "CPU")).upper()
    if engine in {"BLENDER_EEVEE", "EEVEE"}:
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = int(manifest.get("eevee_samples", 64))
        scene.eevee.use_gtao = bool(manifest.get("ambient_occlusion", True))
        scene.eevee.gtao_distance = float(manifest.get("ao_distance", 3.0))
        scene.eevee.gtao_factor = float(manifest.get("ao_factor", 1.15))
        scene.eevee.use_soft_shadows = True
        scene.eevee.use_shadow_high_bitdepth = True
        # Eevee 3.x needs screen-space reflections explicitly enabled for
        # metallic shelf finishes; without SSR, high-metallic surfaces render flat.
        if hasattr(scene.eevee, "use_ssr"):
            scene.eevee.use_ssr = True
            scene.eevee.use_ssr_refraction = True
            scene.eevee.ssr_quality = 0.5
            scene.eevee.ssr_max_roughness = 0.8
            scene.eevee.ssr_thickness = 0.2
        scene.view_layers[0].use_pass_object_index = True
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
        render_layers = tree.nodes.new("CompositorNodeRLayers")
        composite = tree.nodes.new("CompositorNodeComposite")
        tree.links.new(render_layers.outputs["Image"], composite.inputs[0])
        if str(manifest.get("mask_backend", "moderngl")) == "eevee_aov":
            aov = next((item for item in scene.view_layers[0].aovs if item.name == "InstanceID"), None)
            if aov is None:
                aov = scene.view_layers[0].aovs.add()
            aov.name = "InstanceID"
            aov.type = "VALUE"
            index_output = tree.nodes.new("CompositorNodeOutputFile")
            index_output.base_path = str(output_dir)
            index_output.format.file_format = "OPEN_EXR"
            index_output.format.color_depth = "32"
            index_output.format.color_mode = "RGB"
            index_output.file_slots[0].path = f"scene_{int(plan['frame_index']) + 1:02d}_aov_"
            tree.links.new(render_layers.outputs["InstanceID"], index_output.inputs[0])
        else:
            index_output = tree.nodes.new("CompositorNodeOutputFile")
            index_output.base_path = str(output_dir)
            index_output.format.file_format = "OPEN_EXR"
            index_output.format.color_depth = "32"
            index_output.file_slots[0].path = "__eevee_index_"
            tree.links.new(render_layers.outputs["IndexOB"], index_output.inputs[0])
            viewer = tree.nodes.new("CompositorNodeViewer")
            tree.links.new(render_layers.outputs["IndexOB"], viewer.inputs[0])
        requested_exposure = float(manifest.get("exposure", -0.65))
        scene.view_settings.exposure = requested_exposure
    else:
        scene.render.engine = "CYCLES"
        requested_device = str(manifest.get("cycles_device", "CPU")).upper()
        if requested_device == "CUDA":
            cycles_prefs.compute_device_type = "CUDA"
            cycles_prefs.get_devices()
            cuda_devices = [device for device in cycles_prefs.devices if device.type == "CUDA"]
            if not cuda_devices:
                raise RuntimeError("Cycles CUDA was requested, but no CUDA device was exposed")
            include_cpu = bool(manifest.get("include_cpu", False))
            for device in cycles_prefs.devices:
                device.use = (
                    device.type == "CUDA"
                    or (include_cpu and device.type == "CPU")
                )
            scene.cycles.device = "GPU"
        elif requested_device == "CPU":
            cycles_prefs.get_devices()
            cpu_devices = [device for device in cycles_prefs.devices if device.type == "CPU"]
            if not cpu_devices:
                raise RuntimeError("Cycles did not expose a CPU render device")
            for device in cycles_prefs.devices:
                device.use = device.type == "CPU"
            scene.cycles.device = "CPU"
        else:
            raise ValueError(f"Unsupported Cycles device: {requested_device}")
        scene.cycles.samples = int(manifest["cycles_samples"])
        scene.cycles.use_adaptive_sampling = bool(manifest.get("adaptive_sampling", True))
        scene.cycles.adaptive_threshold = float(manifest.get("adaptive_threshold", 0.01))
        scene.cycles.adaptive_min_samples = int(manifest.get("adaptive_min_samples", 0))
        scene.cycles.max_bounces = int(manifest.get("max_bounces", 6))
        scene.cycles.diffuse_bounces = int(manifest.get("diffuse_bounces", 4))
        scene.cycles.glossy_bounces = int(manifest.get("glossy_bounces", 4))
        scene.cycles.transmission_bounces = int(manifest.get("transmission_bounces", 4))
        scene.cycles.sample_clamp_indirect = float(manifest.get("sample_clamp_indirect", 10.0))
        scene.cycles.filter_width = float(manifest.get("filter_width", 1.5))
        scene.cycles.use_auto_tile = bool(manifest.get("use_auto_tile", False))
        scene.cycles.tile_size = int(manifest.get("tile_size", 512))
        scene.cycles.volume_bounces = int(manifest.get("volume_bounces", 0))
        scene.cycles.transparent_max_bounces = int(manifest.get("transparent_bounces", 8))
        caustics_enabled = bool(manifest.get("caustics", True))
        scene.cycles.caustics_reflective = caustics_enabled
        scene.cycles.caustics_refractive = caustics_enabled
        scene.cycles.use_fast_gi = bool(manifest.get("fast_gi", False))
        scene.cycles.fast_gi_method = str(manifest.get("fast_gi_method", "REPLACE"))
        scene.cycles.ao_bounces = int(manifest.get("fast_gi_bounces", 1))
        scene.cycles.ao_bounces_render = int(manifest.get("fast_gi_bounces", 1))
        scene.render.use_persistent_data = bool(manifest.get("persistent_data", False))
        requested_denoise = bool(manifest.get("denoise", False))
        denoiser_options = scene.cycles.bl_rna.properties["denoiser"].enum_items
        if requested_denoise and not denoiser_options:
            raise RuntimeError(
                "Denoising was requested, but this Blender build has no compiled Cycles denoiser. "
                "Use more samples or a Blender build with OpenImageDenoise/OptiX."
            )
        scene.cycles.use_denoising = requested_denoise
    # Shared output settings for both Eevee and Cycles.
    scene.render.resolution_x = int(manifest["resolution"]["width"])
    scene.render.resolution_y = int(manifest["resolution"]["height"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_compositing = engine in {"BLENDER_EEVEE", "EEVEE"}
    scene.render.use_sequencer = False
    default_exposure = -0.65
    try:
        scene.view_settings.view_transform = "Filmic"
    except Exception:
        # The native ARM64 Blender 3.0.1 package was built without OpenColorIO.
        # Standard is the only available transform, so compensate for its
        # missing highlight roll-off with lower exposure.
        scene.view_settings.view_transform = "Standard"
        default_exposure = -2.0
    configured_exposure = manifest.get("exposure")
    scene.view_settings.exposure = float(
        default_exposure if configured_exposure is None else configured_exposure
    )

    build_started = time.perf_counter()
    model_cache = {}
    imported_meshes = []
    model_instance_hits = 0
    model_import_count = 0
    use_instancing = bool(manifest.get("use_instancing", True))
    build_room(plan["shelf"], plan.get("environment"))
    for part in plan["shelf"]["parts"]:
        create_box(
            part["name"],
            part["center"],
            part["size"],
            part["color_rgb"],
            part["roughness"],
            part["metallic"],
            0,
        )

    target_meshes = 0
    for spec in plan["objects"]:
        if spec.get("model_path"):
            model_path = str(spec["model_path"])
            cache_hit = use_instancing and model_path in model_cache
            if not use_instancing:
                model_cache = {}
            mesh_objects = import_model_object(spec, model_cache)
            if cache_hit:
                model_instance_hits += 1
            else:
                model_import_count += 1
            target_meshes += len(mesh_objects)
            imported_meshes.extend(mesh_objects)
        elif spec.get("procedural_size"):
            sx, sy, sz = spec["procedural_size"]
            px, py, pz = spec["position"]
            obj = create_box(
                spec["name"],
                (px, py, pz + 0.5 * sz),
                (sx, sy, sz),
                spec.get("procedural_color_rgb") or (0.9, 0.9, 0.9),
                0.55,
                0.0,
                spec["instance_id"],
            )
            obj.rotation_euler = (
                float(spec.get("roll_rad", 0.0)),
                float(spec.get("pitch_rad", 0.0)),
                float(spec.get("yaw_rad", 0.0)),
            )

    if engine in {"BLENDER_EEVEE", "EEVEE"} and str(manifest.get("mask_backend", "moderngl")) == "eevee_aov":
        target_materials = {}
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH" or int(obj.pass_index) <= 0:
                continue
            for material in obj.data.materials:
                if material is not None:
                    target_materials[material.name] = material
        for material in target_materials.values():
            if not material.use_nodes:
                material.use_nodes = True
            nodes = material.node_tree.nodes
            if any(node.bl_idname == "ShaderNodeOutputAOV" and node.name == "InstanceID" for node in nodes):
                continue
            object_info = nodes.new("ShaderNodeObjectInfo")
            object_info.label = "SynGen Instance ID"
            object_info.location = (-500, -400)
            aov_output = nodes.new("ShaderNodeOutputAOV")
            aov_output.name = "InstanceID"
            aov_output.label = "InstanceID VALUE"
            aov_output.location = (-250, -400)
            material.node_tree.links.new(object_info.outputs["Object Index"], aov_output.inputs["Value"])

    setup_world(plan["lighting"])
    setup_lighting(plan)
    camera_obj = setup_camera(
        plan["camera"],
        manifest["resolution"]["width"],
        manifest["resolution"]["height"],
    )
    if engine in {"BLENDER_EEVEE", "EEVEE"} and imported_meshes:
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Vector
        bpy.context.view_layer.update()
        bmin, bmax = world_bbox(imported_meshes[:6])
        center = [(bmin[i] + bmax[i]) * 0.5 for i in range(3)]
        ndc = world_to_camera_view(scene, camera_obj, Vector(center))
        print("EEVEE_CAMERA_MATRIX", [list(row) for row in camera_obj.matrix_world], flush=True)
        print("EEVEE_TARGET1_CENTER", center, [float(ndc.x), float(ndc.y), float(ndc.z)], flush=True)
    culled_objects = (
        apply_camera_frustum_culling(camera_obj, imported_meshes)
        if bool(manifest.get("camera_culling", False))
        else []
    )
    scene_build_ms = (time.perf_counter() - build_started) * 1000.0

    engine_tag = "eevee" if engine in {"BLENDER_EEVEE", "EEVEE"} else "cycles"
    output_path = output_dir / f"scene_{int(plan['frame_index']) + 1:02d}_{engine_tag}.png"
    scene.render.filepath = str(output_path)
    started = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if engine in {"BLENDER_EEVEE", "EEVEE"} and str(manifest.get("mask_backend", "moderngl")) == "eevee_aov":
        aov_path = output_dir / f"scene_{int(plan['frame_index']) + 1:02d}_aov_0001.exr"
        if not aov_path.is_file():
            raise FileNotFoundError(f"Eevee AOV output missing: {aov_path}")
        aov_image = bpy.data.images.load(str(aov_path), check_existing=False)
        try:
            pixels = np.asarray(aov_image.pixels[:], dtype=np.float32).reshape(
                (scene.render.resolution_y, scene.render.resolution_x, 4)
            )
            # EXR AOV is float; Object Index can be fractional at antialiased edges.
            # Round to uint16 to match the RenderFrame mask contract.
            aov_mask = np.rint(pixels[::-1, :, 0]).clip(0, 65535).astype(np.uint16)
            np.save(output_dir / f"scene_{int(plan['frame_index']) + 1:02d}_eevee_aov_mask.npy", aov_mask)
        finally:
            bpy.data.images.remove(aov_image)
    if engine in {"BLENDER_EEVEE", "EEVEE"} and bool(manifest.get("qa_reference_masks", False)):
        # QA-only binary ID references. Render one visible instance ID at a time
        # with unlit white/black materials. This avoids 8-bit grayscale quantizing
        # tiny encoded IDs and correctly isolates linked duplicate instances.
        mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
        for obj in mesh_objects:
            obj.data = obj.data.copy()
        scene.use_nodes = False
        scene.render.use_compositing = False
        scene.eevee.taa_render_samples = 1
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "BW"
        scene.render.image_settings.color_depth = "8"
        visible_ids = sorted({int(obj.pass_index) for obj in mesh_objects if int(obj.pass_index) > 0})
        reference_map = np.zeros((scene.render.resolution_y, scene.render.resolution_x), dtype=np.uint16)
        for focus_id in visible_ids:
            for obj in mesh_objects:
                instance_id = int(obj.pass_index)
                key = (focus_id, instance_id == focus_id)
                material = bpy.data.materials.get(f"QA_ID_{focus_id}_{'white' if key[1] else 'black'}")
                if material is None:
                    material = bpy.data.materials.new(f"QA_ID_{focus_id}_{'white' if key[1] else 'black'}")
                    material.use_nodes = True
                    nodes = material.node_tree.nodes
                    nodes.clear()
                    emission = nodes.new("ShaderNodeEmission")
                    output = nodes.new("ShaderNodeOutputMaterial")
                    value = 1.0 if key[1] else 0.0
                    emission.inputs["Color"].default_value = (value, value, value, 1.0)
                    material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
                obj.data.materials.clear()
                obj.data.materials.append(material)
            reference_path = output_dir / f"scene_{int(plan['frame_index']) + 1:02d}_eevee_reference_id_{focus_id:03d}.png"
            scene.render.filepath = str(reference_path)
            bpy.ops.render.render(write_still=True)
            reference = bpy.data.images.load(str(reference_path), check_existing=False)
            pixels = np.asarray(reference.pixels[:], dtype=np.float32).reshape(
                (scene.render.resolution_y, scene.render.resolution_x, 4)
            )
            # Blender image pixel arrays are bottom-left origin; raster masks are top-left.
            visible = pixels[::-1, :, 0] > 0.5
            reference_map[visible] = focus_id
        np.save(output_dir / f"scene_{int(plan['frame_index']) + 1:02d}_eevee_reference_ids.npy", reference_map)
        # Colourized diagnostic ID image; production uses the uint16 NPY.
        colour_map = np.zeros((scene.render.resolution_y, scene.render.resolution_x, 3), dtype=np.uint8)
        for iid in visible_ids:
            colour = ((iid * 67) % 255, (iid * 131) % 255, (iid * 197) % 255)
            colour_map[reference_map == iid] = colour
        from PIL import Image
        Image.fromarray(colour_map, mode="RGB").save(
            output_dir / f"scene_{int(plan['frame_index']) + 1:02d}_eevee_reference_ids.png"
        )
    print(
        "RENDER_RESULT "
        + json.dumps(
            {
                "scene": int(plan["frame_index"]) + 1,
                "render_ms": elapsed_ms,
                "scene_build_ms": scene_build_ms,
                "objects": len(plan["objects"]),
                "mesh_components": target_meshes,
                "resolution": [scene.render.resolution_x, scene.render.resolution_y],
                "engine": engine,
                "samples": int(manifest.get("eevee_samples", 64)) if engine in {"BLENDER_EEVEE", "EEVEE"} else scene.cycles.samples,
                "denoising": scene.cycles.use_denoising,
                "adaptive_sampling": scene.cycles.use_adaptive_sampling,
                "adaptive_threshold": scene.cycles.adaptive_threshold,
                "adaptive_min_samples": scene.cycles.adaptive_min_samples,
                "sample_clamp_indirect": scene.cycles.sample_clamp_indirect,
                "filter_width": scene.cycles.filter_width,
                "tile_size": scene.cycles.tile_size,
                "use_auto_tile": scene.cycles.use_auto_tile,
                "max_bounces": scene.cycles.max_bounces,
                "diffuse_bounces": scene.cycles.diffuse_bounces,
                "glossy_bounces": scene.cycles.glossy_bounces,
                "transmission_bounces": scene.cycles.transmission_bounces,
                "transparent_bounces": scene.cycles.transparent_max_bounces,
                "volume_bounces": scene.cycles.volume_bounces,
                "caustics": scene.cycles.caustics_reflective and scene.cycles.caustics_refractive,
                "fast_gi": scene.cycles.use_fast_gi,
                "fast_gi_bounces": scene.cycles.ao_bounces_render,
                "persistent_data": scene.render.use_persistent_data,
                "camera_culled_meshes": len(culled_objects),
                "use_instancing": bool(manifest.get("use_instancing", True)),
                "instance_cache_hits": model_instance_hits,
                "unique_model_imports": model_import_count,
                "device": requested_device,
                "exposure": float(scene.view_settings.exposure),
                "view_transform": scene.view_settings.view_transform,
                "cuda_devices": [device.name for device in cycles_prefs.devices if device.type == "CUDA" and device.use],
                "cpu_devices": [device.name for device in cycles_prefs.devices if device.type == "CPU" and device.use],
                "image": str(output_path),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    output_dir = Path(manifest["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    import addon_utils
    addon_utils.enable("io_scene_gltf2")
    addon_utils.enable("cycles")
    if str(manifest.get("engine", "BLENDER_EEVEE")).upper() not in {"BLENDER_EEVEE", "EEVEE"}:
        if str(manifest.get("cycles_device", "CPU")).upper() == "CUDA":
            patch_arm_cuda_kernel_source()

    for plan in manifest["scenes"]:
        render_one(plan, manifest, output_dir)


if __name__ == "__main__":
    main()
