#!/usr/bin/env python3
"""Render a curated gallery of all configured SynGen shelf environments."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.registry import build_backend
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import CameraPose, plan_scene

def main():
    parser = argparse.ArgumentParser(description="Render selected environment types, not shelf preset variants.")
    parser.add_argument("--environment", nargs="+", default=[
        "full_supermarket", "ecommerce_fulfillment", "road", "loading_dock", "home_dining_table", "clutter_only"
    ])
    parser.add_argument("--output", default="outputs/environment_types_gallery_selected")
    args = parser.parse_args()
    cfg = load_pipeline_config(str(ROOT / "configs/pipeline.yaml"), overrides=[
        "runtime.backend=eevee", "runtime.seed=20261219", "runtime.num_images=9",
        "runtime.resolution.width=1280", "runtime.resolution.height=720",
        "runtime.eevee.taa_render_samples=32", "runtime.eevee.mask_backend=moderngl",
        "runtime.eevee.mask_require_hardware=true", "runtime.lightweight.supersample_factor=1",
    ])
    for model in cfg.models.target_models:
        model.instances_per_scene.min = 4
        model.instances_per_scene.max = 4
    for model in cfg.models.distractors.custom_models:
        model.instances_per_scene.min = 2
        model.instances_per_scene.max = 2
    targets = {m.name: load_gltf_mesh(m.path,m.name,m.up_axis,m.scale,m.target_height_m) for m in cfg.models.target_models}
    distractors = {m.name: load_gltf_mesh(m.path,m.name,m.up_axis,m.scale,m.target_height_m) for m in cfg.models.distractors.custom_models}
    camera_views = [
        ("wide_front", (-6.0,6.0), (10.0,18.0), (62.0,68.0), (4.2,5.1)),
        ("left_oblique", (-30.0,-22.0), (12.0,22.0), (60.0,67.0), (4.0,5.0)),
        ("right_elevated", (22.0,32.0), (22.0,34.0), (60.0,67.0), (4.0,5.0)),
    ]
    plans, metadata, frame = [], [], 0
    environment_entries = []
    seen_environments = set()
    requested = set(args.environment)
    for weighted in cfg.environments:
        if weighted.environment_name in requested and weighted.environment_name not in seen_environments:
            seen_environments.add(weighted.environment_name)
            environment_entries.append(weighted)
    missing = requested - {entry.environment_name for entry in environment_entries}
    if missing:
        raise ValueError(f"Unknown environment(s): {sorted(missing)}")
    for weighted in environment_entries:
        preset = weighted.preset
        for view_name,azimuth,elevation,fov,distance in camera_views:
            frame += 1
            seed = 20261219 + frame*7919
            cam=cfg.randomization.camera
            cam.azimuth_deg_range=azimuth; cam.elevation_deg_range=elevation
            cam.fov_deg_range=fov; cam.distance_m_range=distance
            cam.roll_deg_range=(-3.0,3.0); cam.look_at_jitter_m=(0.015,0.015,0.01)
            cfg.randomization.placement.min_spacing_m=0.012
            cfg.randomization.placement.edge_margin_m=0.025
            plan=plan_scene(frame_index=frame-1,split="gallery",seed=seed,cfg=cfg,
                env_preset=preset,loaded_targets=targets,loaded_distractors=distractors)
            room = preset.room
            room_scale = max(room.width_m, room.depth_m)
            base_distance = max(5.2, room_scale * (0.58 if room.layout == "road" else 0.56))
            view_angle = {"wide_front": 0.0, "left_oblique": -30.0, "right_elevated": 28.0}[view_name]
            # Keep the camera below the roof line for indoor cutaway views.
            # The previous high camera sat above the ceiling in large stores.
            view_elevation = {"wide_front": 4.0, "left_oblique": 5.0, "right_elevated": 7.0}[view_name]
            distance_scale = {"wide_front": 1.0, "left_oblique": 1.08, "right_elevated": 1.12}[view_name]
            distance = base_distance * distance_scale
            focus = (0.0, -0.15, min(1.65, max(1.15, 0.42 * room.height_m)))
            fov = 68.0 if view_name == "wide_front" else 64.0
            if room.layout == "clutter_only":
                view_elevation = {"wide_front": 22.0, "left_oblique": 29.0, "right_elevated": 36.0}[view_name]
                distance = {"wide_front": 5.05, "left_oblique": 5.2, "right_elevated": 5.35}[view_name]
                view_angle = {"wide_front": 0.0, "left_oblique": -24.0, "right_elevated": 24.0}[view_name]
                focus = (0.0, 0.0, 0.88)
                fov = 60.0
            az = np.deg2rad(view_angle)
            el = np.deg2rad(view_elevation)
            position = (
                focus[0] + distance * np.cos(el) * np.sin(az),
                focus[1] + distance * np.cos(el) * np.cos(az),
                focus[2] + distance * np.sin(el),
            )
            plan.camera = CameraPose(
                position=tuple(float(v) for v in position),
                look_at=focus,
                fov_deg=fov,
                roll_deg=0.0,
            )
            if room.layout == "clutter_only":
                # This is a negative/clutter-only background: no target products or
                # shelf objects are injected from the global product configuration.
                plan.objects.clear()
            plans.append(plan)
            metadata.append({
                "scene":frame,
                "environment":weighted.environment_name,
                "shelf":weighted.shelf_name,
                "preset":weighted.preset_name,
                "environment_description":preset.description,
                "room":{"layout":room.layout,"width_m":room.width_m,"depth_m":room.depth_m,
                    "height_m":room.height_m,"floor_width_m":room.floor_width_m,
                    "floor_depth_m":room.floor_depth_m,"surface_type":room.surface_type,
                    "fixture_count":len(room.props),
                    "geometry_part_count":len(plan.environment.get("geometry_parts", [])),
                    "geometry_shape_counts":{
                        shape:sum(part.get("shape", "box") == shape
                                  for part in plan.environment.get("geometry_parts", []))
                        for shape in ("box", "cylinder", "sphere")},
                    "reference_datasets":room.reference_datasets},
                "view":view_name,"seed":seed,
                "objects":[{"name":o.name,"instance_id":o.instance_id,"is_target":o.is_target,
                    "position":list(o.position)} for o in plan.objects],
                "shelf_tiers":len(plan.shelf.tier_top_z),"shelf_parts":len(plan.shelf.parts),
                "camera":{"position":list(plan.camera.position),"look_at":list(plan.camera.look_at),
                    "fov_deg":plan.camera.fov_deg},
                "lighting":{"kelvin":plan.lighting.kelvin,
                    "ambient_strength":plan.lighting.ambient_strength,
                    "lights":[{"kind":light.kind,"intensity":light.intensity,"position":list(light.position)} for light in plan.lighting.lights],
                    "hdri_path":plan.lighting.hdri_path}})
    out=ROOT/args.output
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True,exist_ok=True)
    backend=build_backend(cfg,targets,distractors)
    records=[]; start=time.perf_counter()
    try:
        for result in backend.render_batch(plans):
            i=int(result.plan.frame_index)+1
            m=metadata[i-1]
            prefix=f"scene_{i:02d}_{m['environment']}_{m['shelf']}_{m['preset']}_{m['view']}"
            rgb_name=prefix+".jpg"; mask_name=prefix+"_instances.png"
            cv2.imwrite(str(out/rgb_name),cv2.cvtColor(result.rgb,cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY,96])
            cv2.imwrite(str(out/mask_name),result.instance_mask.astype(np.uint16))
            m["rgb_file"]=rgb_name; m["mask_file"]=mask_name
            m["rgb_std"]=float(result.rgb.std())
            m["visible_instance_ids"]=[int(x) for x in np.unique(result.instance_mask) if x]
            records.append(m)
            print(f"Rendered {i}/{len(plans)}: {m['environment']} > {m['shelf']} > {m['preset']} / {m['view']} "
                f"({len(m['objects'])} objects, {len(m['visible_instance_ids'])} visible IDs)",flush=True)
    finally:
        close=getattr(backend,"close",None)
        if callable(close): close()
    elapsed=time.perf_counter()-start
    (out/"scene_manifest.json").write_text(json.dumps({
        "renderer":"Blender Eevee RGB + ModernGL integer instance masks",
        "resolution":[1280,720],"scene_count":len(records),"environment_count":len(environment_entries),
        "selected_environment_types":[entry.environment_name for entry in environment_entries],
        "total_render_seconds":elapsed,
        "assets_in_every_scene":["iyzu_box","orange","chips_pack","cheese_chips","doritos_pack"],
        "scenes":records},indent=2))
    tw,th,header=640,360,48
    columns=3
    rows=(len(records)+columns-1)//columns
    sheet=np.full((rows*(th+header),columns*tw,3),246,dtype=np.uint8)
    for i,m in enumerate(records):
        row,col=divmod(i,columns); x,y=col*tw,row*(th+header)
        bgr=cv2.imread(str(out/m["rgb_file"]))
        sheet[y+header:y+header+th,x:x+tw]=cv2.resize(bgr,(tw,th),interpolation=cv2.INTER_AREA)
        label = (f"{m['environment']} | {m['view']}" if m["environment"] == "clutter_only"
                 else f"{m['environment']} > {m['shelf']} > {m['preset']} | {m['view']}")
        cv2.putText(sheet,label,(x+12,y+30),
            cv2.FONT_HERSHEY_SIMPLEX,0.62,(25,25,25),1,cv2.LINE_AA)
    cv2.imwrite(str(out/"environment_contact_sheet.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
    readme=f"""# SynGen environment gallery

{len(records)} full-scene renders across {len(environment_entries)} distinct environment types.
Each selected environment appears once, with three broad camera views.
The gallery focuses on room layout, floor, walls, fixtures, signage and
operational context rather than generating shelf presets.

Renderer: Blender Eevee RGB + ModernGL GPU instance masks.
Resolution: 1280 x 720.
Total batch time including Blender startup: {elapsed:.1f} seconds.

## Configuration hierarchy

Environment > Shelf > Preset.

- Environment YAML: room/background materials, lighting defaults and clutter context.
- Shelf YAML: construction family, dimensions, tier layout, panels, rails and dividers.
- Preset YAML: variant-specific materials, lighting and clutter overrides.
- Room surface: shelf, dining table, or ground-level placement, selected by environment.

Each level is independently editable. The loader deep-merges them in that order,
with the preset taking precedence. See configs/environments/ for the hierarchy.

## Camera views
- wide_front
- left_oblique
- right_elevated

Open environment_contact_sheet.jpg for the overview. Individual full-resolution
renders are JPEG files; corresponding 16-bit instance maps are PNG files.
Only the selected top-level environment types are rendered; shelf configurations
are reused as support surfaces and are not copied into new shelf presets.
scene_manifest.json contains each scene's camera, lighting, object placements,
and file mapping.
"""
    (out/"README.md").write_text(readme)
    print(f"ENVIRONMENTS={','.join(args.environment)}")
    print(f"GALLERY_DIR={out}")
    print(f"CONTACT_SHEET={out/'environment_contact_sheet.jpg'}")
    print(f"TOTAL_SECONDS={elapsed:.2f}")

if __name__=="__main__": main()
