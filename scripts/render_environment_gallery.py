#!/usr/bin/env python3
"""Render a curated gallery of all configured SynGen shelf environments."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.registry import build_backend
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene

def main():
    cfg = load_pipeline_config(str(ROOT / "configs/pipeline.yaml"), overrides=[
        "runtime.backend=eevee", "runtime.seed=20261219", "runtime.num_images=9",
        "runtime.resolution.width=1280", "runtime.resolution.height=720",
        "runtime.eevee.taa_render_samples=64", "runtime.eevee.mask_backend=moderngl",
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
        ("wide_front", (-8.0,8.0), (8.0,18.0), (68.0,74.0), (1.35,1.62)),
        ("left_oblique", (-30.0,-20.0), (12.0,25.0), (66.0,72.0), (1.35,1.62)),
        ("right_elevated", (20.0,30.0), (22.0,34.0), (66.0,72.0), (1.35,1.62)),
    ]
    plans, metadata, frame = [], [], 0
    for weighted in cfg.environments:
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
            plans.append(plan)
            metadata.append({
                "scene":frame,
                "environment":weighted.environment_name,
                "shelf":weighted.shelf_name,
                "preset":weighted.preset_name,
                "environment_description":preset.description,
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
    out=ROOT/"outputs/environment_gallery_full_27"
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
        "resolution":[1280,720],"scene_count":len(records),"total_render_seconds":elapsed,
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
        cv2.putText(sheet,f"{m['environment']} > {m['shelf']} > {m['preset']} | {m['view']}",(x+12,y+30),
            cv2.FONT_HERSHEY_SIMPLEX,0.62,(25,25,25),1,cv2.LINE_AA)
    cv2.imwrite(str(out/"environment_contact_sheet.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
    readme=f"""# SynGen environment gallery

{len(records)} full-scene renders across all {len(cfg.environments)} configured environment presets.
Every scene contains four target boxes and two instances of every configured
distractor asset (orange, chips pack, cheese chips, Doritos pack), plus the
complete shelf geometry (tier count and dimensions vary by preset), rear
structure/uprights/dividers/price rail as configured, and room enclosure.

Renderer: Blender Eevee RGB + ModernGL GPU instance masks.
Resolution: 1280 x 720.
Total batch time including Blender startup: {elapsed:.1f} seconds.

## Configuration hierarchy

Environment > Shelf > Preset.

- Environment YAML: room/background materials, lighting defaults and clutter context.
- Shelf YAML: construction family, dimensions, tier layout, panels, rails and dividers.
- Preset YAML: variant-specific materials, lighting and clutter overrides.

Each level is independently editable. The loader deep-merges them in that order,
with the preset taking precedence. See configs/environments/ for the hierarchy.

## Camera views
- wide_front
- left_oblique
- right_elevated

Open environment_contact_sheet.jpg for the overview. Individual full-resolution
renders are JPEG files; corresponding 16-bit instance maps are PNG files.
The gallery is generated from the nine presets in configs/pipeline.yaml.
scene_manifest.json contains each scene's camera, lighting, object placements,
and file mapping.
"""
    (out/"README.md").write_text(readme)
    print(f"GALLERY_DIR={out}")
    print(f"CONTACT_SHEET={out/'environment_contact_sheet.jpg'}")
    print(f"TOTAL_SECONDS={elapsed:.2f}")

if __name__=="__main__": main()
