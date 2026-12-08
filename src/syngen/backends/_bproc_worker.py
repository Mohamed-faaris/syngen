import blenderproc as bproc

# Headless BlenderProc2 + Cycles worker executed via `blenderproc run`.
# Builds procedural white shelves, imports .glb/.gltf models with PBR jitter,
# applies overhead/under-shelf Kelvin lighting + optional HDRI, optionally settles
# objects via PyBullet physics, and renders RGB + exact instance segmentation masks.

import argparse
import json
import math
from pathlib import Path

import bpy
import numpy as np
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

    device = manifest.get("device", "auto").lower()
    if device == "cpu":
        bproc.renderer.set_cpu_threads(0)
        bpy.context.scene.cycles.device = "CPU"
    else:
        # Auto-select OPTIX/CUDA on Cloud GPUs (Colab / RunPod / AWS), fallback to CPU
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
            bpy.context.scene.cycles.device = "GPU" if has_gpu else "CPU"
        except Exception:
            bpy.context.scene.cycles.device = "CPU"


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
) -> bproc.types.MeshObject:
    obj = bproc.object.create_primitive("CUBE", scale=[size[0] * 0.5, size[1] * 0.5, size[2] * 0.5])
    obj.set_name(name)
    obj.set_location(center)
    obj.set_cp("category_id", int(category_id))
    _set_principled_material(obj, f"mat_{name}", color_rgb, roughness, metallic)
    return obj


def _import_gltf_object(obj_spec: dict) -> bproc.types.MeshObject:
    bpy.ops.import_scene.gltf(filepath=obj_spec["model_path"])
    imported = [
        bproc.types.MeshObject(o)
        for o in bpy.context.selected_objects
        if o.type == "MESH"
    ]
    if not imported:
        raise RuntimeError(f"No mesh objects imported from {obj_spec['model_path']}")
    root = imported[0]
    if len(imported) > 1:
        root.join_with_other_objects(imported[1:])

    # Normalize scale & place base at Z=0 centered in XY
    bbox = root.get_bound_box()
    vmin = bbox.min(axis=0)
    vmax = bbox.max(axis=0)
    cur_h = float(vmax[2] - vmin[2])
    scale = float(obj_spec.get("scale", 1.0))
    if obj_spec.get("target_height_m") and cur_h > 1e-6:
        scale = float(obj_spec["target_height_m"]) / cur_h
    root.set_scale([scale, scale, scale])
    root.set_rotation_euler([0.0, 0.0, float(obj_spec["yaw_rad"])])
    bpy.context.view_layer.update()

    bbox = root.get_bound_box()
    vmin = bbox.min(axis=0)
    vmax = bbox.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    cy = 0.5 * (vmin[1] + vmax[1])
    cz = vmin[2]

    px, py, pz = obj_spec["position"]
    cur_loc = root.get_location()
    root.set_location([cur_loc[0] + (px - cx), cur_loc[1] + (py - cy), cur_loc[2] + (pz - cz)])
    root.set_cp("category_id", int(obj_spec["instance_id"]))

    # Apply subtle PBR material jitter from config
    r_delta = float(obj_spec.get("pbr_roughness_delta", 0.0))
    m_delta = float(obj_spec.get("pbr_metallic_delta", 0.0))
    for mat in root.get_materials():
        try:
            cur_r = float(mat.get_principled_shader_value("Roughness"))
            mat.set_principled_shader_value("Roughness", float(np.clip(cur_r + r_delta, 0.02, 0.98)))
            cur_m = float(mat.get_principled_shader_value("Metallic"))
            mat.set_principled_shader_value("Metallic", float(np.clip(cur_m + m_delta, 0.0, 1.0)))
        except Exception:
            pass
    return root


def _setup_lighting(lighting_spec: dict) -> None:
    hdri = lighting_spec.get("hdri_path")
    if hdri and Path(hdri).exists():
        bproc.world.set_world_background_hdr_img(hdri, strength=float(lighting_spec["ambient_strength"]))
    else:
        amb = lighting_spec["ambient_rgb"]
        world = bpy.context.scene.world
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (amb[0], amb[1], amb[2], 1.0)
            bg.inputs[1].default_value = float(lighting_spec["ambient_strength"])

    for l_spec in lighting_spec["lights"]:
        light = bproc.types.Light()
        light.set_type("AREA")
        light.set_location(l_spec["position"])
        light.set_color(l_spec["color_rgb"])
        energy = float(l_spec["intensity"]) * (90.0 if l_spec["kind"] == "area_overhead" else 30.0)
        light.set_energy(energy)
        if l_spec["kind"] == "strip_undershelf":
            light.blender_obj.data.shape = "RECTANGLE"
            light.blender_obj.data.size = 1.0
            light.blender_obj.data.size_y = 0.05
        else:
            light.blender_obj.data.size = 0.8


def _render_scene(scene_spec: dict, manifest: dict, out_dir: Path) -> None:
    bproc.clean_up(clean_up_camera=True)
    _configure_cycles(manifest)

    # 1. Build white shelf geometry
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
        if manifest.get("use_physics_drop", True) and part.get("is_collider", True):
            box.enable_rigidbody(active=False, collision_shape="BOX")

    # 2. Import target .glb/.gltf models & distractors
    for obj_spec in scene_spec["objects"]:
        if obj_spec["model_path"]:
            obj = _import_gltf_object(obj_spec)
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
                category_id=0,
            )
            obj.set_rotation_euler([0.0, 0.0, float(obj_spec["yaw_rad"])])

        if manifest.get("use_physics_drop", True):
            obj.enable_rigidbody(active=True, collision_shape="CONVEX_HULL")

    if manifest.get("use_physics_drop", True):
        bproc.object.simulate_physics_and_fix_final_poses(
            min_simulation_time=0.4,
            max_simulation_time=1.5,
            check_object_interval=0.2,
        )

    # 3. Setup lighting
    _setup_lighting(scene_spec["lighting"])

    # 4. Setup camera
    cam = scene_spec["camera"]
    res = manifest["resolution"]
    fov_rad = math.radians(float(cam["fov_deg"]))
    fy = 0.5 * res["height"] / math.tan(fov_rad * 0.5)
    K = np.array([[fy, 0.0, res["width"] * 0.5], [0.0, fy, res["height"] * 0.5], [0.0, 0.0, 1.0]])
    bproc.camera.set_intrinsics_from_K_matrix(K, res["width"], res["height"])

    rot = bproc.camera.rotation_from_forward_vec(
        np.array(cam["look_at"]) - np.array(cam["position"]),
        inplane_rot=math.radians(float(cam["roll_deg"])),
    )
    cam2world = bproc.math.build_transformation_mat(cam["position"], rot)
    bproc.camera.add_camera_pose(cam2world)

    # 5. Render RGB + exact instance ID segmentation
    bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
    data = bproc.renderer.render()

    stem = f"frame_{int(scene_spec['frame_index']):06d}"
    rgb = data["colors"][0]
    mask = data["category_id_segmaps"][0].astype(np.uint16)
    Image.fromarray(rgb).save(out_dir / f"{stem}_rgb.png")
    np.save(out_dir / f"{stem}_mask.npy", mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(manifest["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    bproc.init()
    for scene_spec in manifest["scenes"]:
        _render_scene(scene_spec, manifest, out_dir)


if __name__ == "__main__":
    main()
