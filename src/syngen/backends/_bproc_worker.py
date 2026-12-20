import blenderproc as bproc

# Headless BlenderProc2 + Cycles worker executed via `blenderproc run`.
# Builds realistic robot-cell white shelf environments with full room enclosure,
# properly aimed overhead/in-bay LED lighting, intact multi-material .glb/.gltf
# texture preservation, and exact instance segmentation masks.

import argparse
import json
import math
from pathlib import Path

import bpy
import mathutils
import numpy as np
# Blender 3.0.1's bundled glTF importer still references the removed np.bool alias.
np.__dict__.setdefault("bool", np.bool_)
from PIL import Image


def _configure_cycles(manifest: dict) -> None:
    res = manifest["resolution"]
    bproc.camera.set_resolution(res["width"], res["height"])
    bproc.renderer.set_max_amount_of_samples(int(manifest["cycles_samples"]))
    bproc.renderer.set_light_bounces(
        diffuse_bounces=int(manifest["max_bounces"]),
        glossy_bounces=int(manifest["max_bounces"]),
        max_bounces=int(manifest["max_bounces"]),
    )
    if manifest.get("use_denoiser", True):
        raw_denoiser = str(manifest.get("denoiser_type", "INTEL")).upper()
        denoiser_map = {"OPENIMAGEDENOISE": "INTEL", "OIDN": "INTEL", "INTEL": "INTEL", "OPTIX": "OPTIX"}
        bproc.renderer.set_denoiser(denoiser_map.get(raw_denoiser, "INTEL"))

    # Natural AgX color management calibrated so white shelves never clip or wash out
    scene = bpy.context.scene
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        try:
            scene.view_settings.view_transform = "Filmic"
        except Exception:
            # Minimal distro builds may ship only the Standard transform.
            scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = -0.65

    device = manifest.get("device", "auto").lower()
    if device == "cpu":
        bproc.renderer.set_cpu_threads(0)
        scene.cycles.device = "CPU"
    else:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            backend_type = "OPTIX" if device == "optix" else "CUDA"
            prefs.compute_device_type = backend_type
            prefs.get_devices()
            has_gpu = False
            for d in prefs.devices:
                if d.type in ("CUDA", "OPTIX"):
                    d.use = True
                    has_gpu = True
            scene.cycles.device = "GPU" if has_gpu else "CPU"
        except Exception:
            scene.cycles.device = "CPU"


def _set_principled_material(
    obj: bproc.types.MeshObject,
    name: str,
    color_rgb: list,
    roughness: float,
    metallic: float,
) -> None:
    mat = bproc.material.create(name)
    mat.set_principled_shader_value("Base Color", [color_rgb[0], color_rgb[1], color_rgb[2], 1.0])
    mat.set_principled_shader_value("Roughness", float(roughness))
    mat.set_principled_shader_value("Metallic", float(metallic))
    obj.clear_materials()
    obj.add_material(mat)


def _create_box(
    name: str,
    center: list,
    size: list,
    color_rgb: list,
    roughness: float,
    metallic: float,
    category_id: int = 0,
    instance_id: int = 0,
) -> bproc.types.MeshObject:
    obj = bproc.object.create_primitive("CUBE", scale=[size[0] * 0.5, size[1] * 0.5, size[2] * 0.5])
    obj.set_name(name)
    obj.set_location(center)
    obj.set_cp("category_id", int(category_id))
    obj.set_cp("instance_id", int(instance_id))
    obj.blender_obj.pass_index = int(instance_id)
    _set_principled_material(obj, f"mat_{name}", color_rgb, roughness, metallic)
    return obj


def _build_robot_cell_enclosure(shelf_spec: dict) -> None:
    """Create a bright lab/warehouse floor, ceiling, and side walls so no black void appears."""
    sw = float(shelf_spec["shelf_width"])
    sd = float(shelf_spec["shelf_depth"])
    # Light-gray epoxy lab floor at Z = 0
    _create_box("room_floor", [0.0, 1.5, -0.025], [8.0, 8.0, 0.05], [0.76, 0.77, 0.79], 0.65, 0.0, 0)
    # Bright white lab ceiling
    _create_box("room_ceiling", [0.0, 1.5, 2.80], [8.0, 8.0, 0.05], [0.95, 0.95, 0.95], 0.85, 0.0, 0)
    # Left & right room walls for natural bounce illumination
    _create_box("room_wall_left", [-2.8, 1.0, 1.4], [0.05, 8.0, 3.0], [0.88, 0.89, 0.90], 0.80, 0.0, 0)
    _create_box("room_wall_right", [2.8, 1.0, 1.4], [0.05, 8.0, 3.0], [0.88, 0.89, 0.90], 0.80, 0.0, 0)
    # Front wall behind camera to bounce light into shelf bays
    _create_box("room_wall_front", [0.0, 3.5, 1.4], [8.0, 0.05, 3.0], [0.90, 0.91, 0.92], 0.80, 0.0, 0)
    # Shelf base plinth so the rack sits solidly on the floor
    tier_top_z = shelf_spec.get("tier_top_z") or [0.5]
    base_z = min(tier_top_z) - 0.04
    if base_z > 0.02:
        _create_box("shelf_plinth", [0.0, 0.0, base_z * 0.5], [sw, sd, base_z], [0.84, 0.85, 0.87], 0.50, 0.1, 0)


def _world_bbox_of_meshes(mesh_objs: list) -> tuple:
    bpy.context.view_layer.update()
    pts = []
    for o in mesh_objs:
        mat = o.matrix_world
        for corner in o.bound_box:
            pts.append(mat @ mathutils.Vector(corner))
    arr = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float64)
    return arr.min(axis=0), arr.max(axis=0)


_IMPORT_COUNTER = 0


def _import_gltf_group(obj_spec: dict) -> list:
    """Import a multi-material .glb/.gltf preserving every face texture & UV intact."""
    global _IMPORT_COUNTER
    _IMPORT_COUNTER += 1
    unique_tag = f"imp{_IMPORT_COUNTER}_{obj_spec['name']}"

    before_objs = set(bpy.data.objects)
    before_mats = set(bpy.data.materials)
    before_imgs = set(bpy.data.images)

    bpy.ops.import_scene.gltf(filepath=obj_spec["model_path"])

    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    # Immediately namespace every newly imported material and image so later .glb imports
    # (e.g., doritos_pack.glb vs iyzubox_model_hd.glb both using "Image_0") never collide!
    for img in list(bpy.data.images):
        if img not in before_imgs:
            img.name = f"{unique_tag}_{img.name}"
    for mat in list(bpy.data.materials):
        if mat not in before_mats:
            mat.name = f"{unique_tag}_{mat.name}"

    mesh_objs = [o for o in new_objs if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh objects imported from {obj_spec['model_path']}")

    # Parent all top-level imported nodes under one control Empty so textures & materials stay untouched
    roots = [o for o in new_objs if o.parent is None or o.parent not in new_objs]
    pivot = bpy.data.objects.new(f"pivot_{unique_tag}", None)
    bpy.context.scene.collection.objects.link(pivot)
    for r in roots:
        r.parent = pivot

    vmin, vmax = _world_bbox_of_meshes(mesh_objs)
    cur_h = float(vmax[2] - vmin[2])
    scale = float(obj_spec.get("scale", 1.0))
    if obj_spec.get("target_height_m") and cur_h > 1e-6:
        scale = float(obj_spec["target_height_m"]) / cur_h

    pivot.scale = (scale, scale, scale)
    pivot.rotation_euler = (
        float(obj_spec.get("roll_rad", 0.0)),
        float(obj_spec.get("pitch_rad", 0.0)),
        float(obj_spec.get("yaw_rad", 0.0)),
    )

    vmin, vmax = _world_bbox_of_meshes(mesh_objs)
    cx = 0.5 * (vmin[0] + vmax[0])
    cy = 0.5 * (vmin[1] + vmax[1])
    cz = vmin[2]

    px, py, pz = obj_spec["position"]
    pivot.location = (px - cx, py - cy, pz - cz)
    bpy.context.view_layer.update()

    # Assign exact instance ID and apply subtle PBR roughness/metallic jitter to every child mesh
    r_delta = float(obj_spec.get("pbr_roughness_delta", 0.0))
    m_delta = float(obj_spec.get("pbr_metallic_delta", 0.0))
    bproc_meshes = []
    for mo in mesh_objs:
        bm = bproc.types.MeshObject(mo)
        bm.set_cp("category_id", int(obj_spec.get("class_id") or 0))
        bm.set_cp("instance_id", int(obj_spec["instance_id"]))
        mo.pass_index = int(obj_spec["instance_id"])
        for mat in bm.get_materials():
            try:
                cur_r = float(mat.get_principled_shader_value("Roughness"))
                mat.set_principled_shader_value("Roughness", float(np.clip(cur_r + r_delta, 0.08, 0.92)))
                cur_m = float(mat.get_principled_shader_value("Metallic"))
                mat.set_principled_shader_value("Metallic", float(np.clip(cur_m + m_delta, 0.0, 0.5)))
            except Exception:
                pass
        bproc_meshes.append(bm)
    return bproc_meshes


def _aim_light_at(light_obj, target_xyz: list) -> None:
    direction = mathutils.Vector(target_xyz) - light_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    light_obj.rotation_euler = rot_quat.to_euler()


def _setup_lighting(scene_spec: dict) -> None:
    lighting_spec = scene_spec["lighting"]
    shelf_spec = scene_spec["shelf"]
    cam_spec = scene_spec["camera"]
    target_pt = cam_spec["look_at"]
    rng = np.random.default_rng(int(scene_spec.get("seed", 42)) + 313)

    # Calibrated world ambient fill (ensure world node_tree exists after bproc.clean_up)
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True

    hdri = lighting_spec.get("hdri_path")
    if hdri and Path(hdri).exists():
        strength = float(np.clip(lighting_spec["ambient_strength"], 0.08, 0.35))
        try:
            bproc.world.set_world_background_hdr_img(hdri, strength=strength)
        except TypeError:
            # BlenderProc 2.3 has no strength keyword; set the Background node.
            bproc.world.set_world_background_hdr_img(hdri)
            bg = bpy.context.scene.world.node_tree.nodes.get("Background")
            if bg is not None:
                bg.inputs[1].default_value = strength
    else:
        amb = lighting_spec["ambient_rgb"]
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (amb[0], amb[1], amb[2], 1.0)
            bg.inputs[1].default_value = float(np.clip(lighting_spec["ambient_strength"], 0.06, 0.30))

    # Vary lighting rig per frame (overhead, strong left/right directional, dim bay, or warm/cool LED)
    base_rgb = lighting_spec["ambient_rgb"]
    light_specs = lighting_spec.get("lights") or []
    base_int = float(light_specs[0].get("intensity", 1.0)) if light_specs else 1.0
    key_x = float(rng.uniform(-1.35, 1.35))
    key_y = float(rng.uniform(0.95, 1.75))
    key_z = float(rng.uniform(1.65, 2.45))
    key_energy = float(rng.uniform(22.0, 62.0)) * base_int

    key = bproc.types.Light()
    key.set_type("AREA")
    key.set_location([key_x, key_y, key_z])
    key.set_color(base_rgb)
    key.set_energy(key_energy)
    key.blender_obj.data.shape = "RECTANGLE"
    key.blender_obj.data.size = float(rng.uniform(0.7, 1.4))
    key.blender_obj.data.size_y = float(rng.uniform(0.4, 0.9))
    _aim_light_at(key.blender_obj, target_pt)

    # Optional soft opposite-side fill light (omitted on ~35% of frames for dramatic directional shadows)
    if rng.random() < 0.65:
        fill = bproc.types.Light()
        fill.set_type("AREA")
        fill.set_location([-np.sign(key_x or 1.0) * float(rng.uniform(0.9, 1.6)), 1.45, float(rng.uniform(1.1, 1.9))])
        fill.set_color(base_rgb)
        fill.set_energy(key_energy * float(rng.uniform(0.18, 0.42)))
        fill.blender_obj.data.shape = "RECTANGLE"
        fill.blender_obj.data.size = 1.0
        fill.blender_obj.data.size_y = 0.6
        _aim_light_at(fill.blender_obj, target_pt)

    # Optional subtle under-shelf LED strip (only when sampled in lighting_spec)
    strip_lights = [l for l in lighting_spec["lights"] if l["kind"] == "strip_undershelf"]
    if strip_lights:
        tier_spacing = float(shelf_spec["tier_spacing"])
        sw = float(shelf_spec["shelf_width"])
        sd = float(shelf_spec["shelf_depth"])
        strip_int = float(strip_lights[0]["intensity"])
        for tz in shelf_spec["tier_top_z"]:
            strip = bproc.types.Light()
            strip.set_type("AREA")
            strip.set_location([0.0, sd * 0.24, tz + tier_spacing - 0.042])
            strip.set_color(strip_lights[0]["color_rgb"])
            strip.set_energy(float(rng.uniform(3.0, 7.5)) * strip_int)
            strip.blender_obj.data.shape = "RECTANGLE"
            strip.blender_obj.data.size = sw * 0.85
            strip.blender_obj.data.size_y = 0.035
            _aim_light_at(strip.blender_obj, [0.0, -sd * 0.12, tz])


def _clean_up_scene() -> None:
    """Clear per-frame Blender scene state across BlenderProc API generations."""
    cleanup = getattr(bproc, "clean_up", None)
    if callable(cleanup):
        try:
            cleanup(clean_up_camera=False)
        except TypeError:
            cleanup()
        return
    # BlenderProc 2.3 does not export clean_up(); remove linked scene objects
    # directly while retaining the current scene and user preferences.
    for obj in list(bpy.data.objects):
        if obj.type != "CAMERA":
            bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                       bpy.data.lights, bpy.data.images):
        for datablock in list(collection):
            if datablock.users == 0:
                collection.remove(datablock)


def _render_scene(scene_spec: dict, manifest: dict, out_dir: Path) -> None:
    _clean_up_scene()
    # Purge orphan images/materials so generic names like "Image_0" never bleed across frames
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    for mat in list(bpy.data.materials):
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    _configure_cycles(manifest)

    # 1. Build bright robot-cell room enclosure + white shelf geometry
    _build_robot_cell_enclosure(scene_spec["shelf"])
    for part in scene_spec["shelf"]["parts"]:
        box = _create_box(
            name=part["name"],
            center=part["center"],
            size=part["size"],
            color_rgb=part["color_rgb"],
            roughness=part["roughness"],
            metallic=part["metallic"],
            category_id=0,
        )
        if manifest.get("use_physics_drop", False) and part.get("is_collider", True):
            box.enable_rigidbody(active=False, collision_shape="BOX")

    # 2. Import target .glb/.gltf models (preserving all 6 textures) & distractors
    for obj_spec in scene_spec["objects"]:
        if obj_spec["model_path"]:
            _import_gltf_group(obj_spec)
        else:
            sx, sy, sz = obj_spec["procedural_size"]
            px, py, pz = obj_spec["position"]
            obj = _create_box(
                name=obj_spec["name"],
                center=[px, py, pz + 0.5 * sz],
                size=[sx, sy, sz],
                color_rgb=obj_spec["procedural_color_rgb"] or [0.9, 0.9, 0.9],
                roughness=0.55,
                metallic=0.0,
                category_id=int(obj_spec.get("class_id") or 0),
                instance_id=int(obj_spec["instance_id"]),
            )
            obj.set_rotation_euler([0.0, 0.0, float(obj_spec["yaw_rad"])])

    # 3. Setup aimed robot-cell + in-bay white-shelf lighting
    _setup_lighting(scene_spec)

    # 4. Setup robot arm wrist camera
    cam = scene_spec["camera"]
    res = manifest["resolution"]
    calibrated = all(cam.get(key) is not None for key in ("fx", "fy", "cx", "cy"))
    if calibrated:
        sx = float(res["width"]) / float(cam["calibration_width"])
        sy = float(res["height"]) / float(cam["calibration_height"])
        fx, fy = float(cam["fx"]) * sx, float(cam["fy"]) * sy
        cx, cy = float(cam["cx"]) * sx, float(cam["cy"]) * sy
    else:
        fov_rad = math.radians(float(cam["fov_deg"]))
        fy = 0.5 * res["height"] / math.tan(fov_rad * 0.5)
        fx, cx, cy = fy, res["width"] * 0.5, res["height"] * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    bproc.camera.set_intrinsics_from_K_matrix(K, res["width"], res["height"])

    camera_position = mathutils.Vector(tuple(float(v) for v in cam["position"]))
    camera_target = mathutils.Vector(tuple(float(v) for v in cam["look_at"]))
    forward = camera_target - camera_position
    if forward.length < 1e-8:
        raise RuntimeError("Camera position and look_at must be different")
    forward.normalize()
    camera_quaternion = forward.to_track_quat("-Z", "Y")
    camera_quaternion = camera_quaternion @ mathutils.Quaternion(
        (0.0, 0.0, 1.0), math.radians(float(cam["roll_deg"]))
    )
    cam2world = np.eye(4, dtype=np.float64)
    cam2world[:3, :3] = np.asarray(camera_quaternion.to_matrix(), dtype=np.float64)
    cam2world[:3, 3] = np.asarray(camera_position, dtype=np.float64)
    camera_frame = bproc.camera.add_camera_pose(cam2world)
    # add_camera_pose keyframes the transform at frame_end; direct bpy renders
    # must select that frame explicitly (BlenderProc's renderer normally does it).
    bpy.context.scene.frame_set(camera_frame)

    # 5. Render RGB through a compositor output, then render exact per-instance
    # emission masks through the same Cycles camera/geometry. BlenderProc 2.3's
    # output loader assumes every pass is HxWxC, which is false for scalar passes.
    # The cached Blender 3.0.1 ARM64 build also exposes IndexOB as all zeros.
    stem = f"frame_{int(scene_spec['frame_index']):06d}"
    scene = bpy.context.scene
    scene.use_nodes = True
    scene.render.use_compositing = True
    rgb_tree = scene.node_tree
    rgb_tree.nodes.clear()
    rgb_layers = rgb_tree.nodes.new("CompositorNodeRLayers")
    rgb_output = rgb_tree.nodes.new("CompositorNodeOutputFile")
    rgb_output.base_path = str(out_dir)
    rgb_output.format.file_format = "PNG"
    rgb_output.format.color_mode = "RGB"
    rgb_output.format.color_depth = "8"
    rgb_output.file_slots[0].path = stem + "_rgb_"
    rgb_tree.links.new(rgb_layers.outputs["Image"], rgb_output.inputs[0])
    bpy.ops.render.render(write_still=False)
    rgb_candidates = sorted(out_dir.glob(stem + "_rgb_*.png"))
    if not rgb_candidates:
        raise RuntimeError("Cycles RGB compositor output is missing")
    rgb_path = rgb_candidates[-1]
    with Image.open(rgb_path) as rgb_image:
        rgb = np.asarray(rgb_image.convert("RGB"), dtype=np.uint8)
    rgb_path.unlink(missing_ok=True)

    scene.use_nodes = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0
    scene.render.resolution_percentage = 100
    scene.render.use_file_extension = True
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    if scene.world is None:
        scene.world = bpy.data.worlds.new("SynGenMaskWorld")
    # Disable HDRI/world nodes for mask passes; use an explicit black world.
    scene.world.use_nodes = False
    scene.world.color = (0.0, 0.0, 0.0)

    def _emission_material(name: str, value: float):
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        material.node_tree.nodes.clear()
        emission = material.node_tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (value, value, value, 1.0)
        output = material.node_tree.nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
        return material

    mask_black = _emission_material(f"{stem}_mask_black", 0.0)
    mask_white = _emission_material(f"{stem}_mask_white", 1.0)
    mesh_objects = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    visible_ids = sorted({int(obj.pass_index) for obj in mesh_objects if int(obj.pass_index) > 0})
    # Blender's glTF importer can reuse mesh datablocks across repeated imports
    # of the same asset. Material-slot edits are datablock-wide, so isolate each
    # object before assigning per-instance emission materials.
    for obj in mesh_objects:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
    mask = np.zeros((manifest["resolution"]["height"], manifest["resolution"]["width"]),
                    dtype=np.uint16)
    for instance_id in visible_ids:
        for obj in mesh_objects:
            material = mask_white if int(obj.pass_index) == instance_id else mask_black
            obj.data.materials.clear()
            obj.data.materials.append(material)
            # Force every slot to use the data-level mask material. glTF imports
            # can leave object-linked slots that override obj.data.materials.
            for slot in obj.material_slots:
                slot.link = "DATA"
                slot.material = material
            # Existing glTF polygons can retain material indices >0 after the
            # slots are cleared; those faces otherwise fall back to white.
            for polygon in obj.data.polygons:
                polygon.material_index = 0
        mask_path = out_dir / f"{stem}_mask_{instance_id:05d}.png"
        scene.render.filepath = str(mask_path.with_suffix(""))
        bpy.ops.render.render(write_still=True)
        if not mask_path.is_file():
            candidates = sorted(out_dir.glob(mask_path.stem + "*.png"))
            if not candidates:
                raise RuntimeError("Cycles emission mask output is missing for instance {}".format(instance_id))
            mask_path = candidates[-1]
        with Image.open(mask_path) as mask_image:
            rgba_mask = np.asarray(mask_image.convert("RGBA"))
            binary = (rgba_mask[..., 0] > 127) & (rgba_mask[..., 3] > 0)
        if binary.shape != mask.shape:
            raise RuntimeError("Cycles emission mask dimensions do not match the RGB frame")
        mask[binary] = np.uint16(instance_id)
        mask_path.unlink(missing_ok=True)

    Image.fromarray(rgb).save(out_dir / f"{stem}_rgb.png")
    np.save(out_dir / f"{stem}_mask.npy", mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(manifest["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    compute_device = "CPU" if str(manifest.get("device", "auto")).lower() == "cpu" else "GPU"
    bproc.init(compute_device=compute_device)
    for scene_spec in manifest["scenes"]:
        _render_scene(scene_spec, manifest, out_dir)


if __name__ == "__main__":
    main()
