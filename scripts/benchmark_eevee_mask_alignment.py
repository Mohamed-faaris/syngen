"""Eevee RGB vs software-rasterizer instance-mask alignment stress benchmark.

The Eevee object-ID references are QA-only binary passes. The masks returned by the
pipeline are produced by the shared software rasterizer, not by Eevee.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.scene import collect_drawables
from syngen.backends.software.rasterizer import _SoftwareRasterizer
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pipeline.yaml")
    p.add_argument("--output", default="outputs/eevee_mask_alignment_stress")
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--eevee-samples", type=int, default=32)
    p.add_argument("--target-min", type=int, default=8)
    p.add_argument("--target-max", type=int, default=10)
    p.add_argument("--distractor-min", type=int, default=2)
    p.add_argument("--distractor-max", type=int, default=4)
    p.add_argument("--supersample", type=int, default=1)
    return p.parse_args()


def build_plans(args, cfg, targets, distractors):
    weights = np.asarray([entry.weight for entry in cfg.environments], dtype=np.float64)
    probs = weights / weights.sum()
    rng = np.random.default_rng(args.seed)
    plans = []
    orientation_cycle = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, math.pi / 2),
        (0.0, 0.0, math.pi),
        (0.0, 0.0, -math.pi / 2),
        (math.pi / 2, 0.0, math.pi / 4),
        (-math.pi / 2, 0.0, -math.pi / 4),
        (0.0, math.pi / 2, math.pi / 3),
        (0.0, -math.pi / 2, -math.pi / 3),
        (math.pi / 4, math.pi / 4, math.pi / 6),
        (-math.pi / 4, -math.pi / 4, -math.pi / 6),
        (math.pi, 0.0, math.pi / 2),
        (0.0, math.pi, -math.pi / 2),
        (math.pi / 3, -math.pi / 4, math.pi),
        (-math.pi / 3, math.pi / 4, -math.pi),
    ]
    for index in range(args.scenes):
        env_index = int(rng.choice(len(cfg.environments), p=probs))
        scene_seed = int(rng.integers(0, 2**31 - 1))
        plan = plan_scene(
            frame_index=index,
            split="test",
            seed=scene_seed,
            cfg=cfg,
            env_preset=cfg.environments[env_index].preset,
            loaded_targets=targets,
            loaded_distractors=distractors,
        )
        target_objects = [obj for obj in plan.objects if obj.is_target]
        # Deliberately force a broad set of rotations, including compound tilt.
        offset = (index * 3) % len(orientation_cycle)
        for obj_index, obj in enumerate(target_objects):
            roll, pitch, yaw = orientation_cycle[(offset + obj_index) % len(orientation_cycle)]
            obj.roll_rad = roll
            obj.pitch_rad = pitch
            obj.yaw_rad = yaw
        # Give distractors varied poses too; they remain class/background ID 0.
        for obj_index, obj in enumerate(o for o in plan.objects if not o.is_target):
            roll, pitch, yaw = orientation_cycle[(offset + obj_index + len(target_objects)) % len(orientation_cycle)]
            obj.roll_rad = roll
            obj.pitch_rad = pitch
            obj.yaw_rad = yaw
        plans.append(plan)
    return plans


def make_overlay(rgb, reference, raster):
    """Blend mask fills over Eevee RGB and outline both boundaries for manual review."""
    base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ref = reference > 0
    ras = raster > 0
    overlay = base.astype(np.float32)
    overlay[ref] = overlay[ref] * 0.72 + np.array([255, 0, 255], np.float32) * 0.28
    overlay[ras] = overlay[ras] * 0.72 + np.array([0, 255, 0], np.float32) * 0.28
    overlap = ref & ras
    overlay[overlap] = base[overlap] * 0.58 + np.array([255, 255, 255], np.float32) * 0.42
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    ref_edges = cv2.Canny(ref.astype(np.uint8) * 255, 50, 150)
    raster_edges = cv2.Canny(ras.astype(np.uint8) * 255, 50, 150)
    common = (ref_edges > 0) & (raster_edges > 0)
    overlay[(ref_edges > 0) & ~common] = (255, 0, 255)
    overlay[(raster_edges > 0) & ~common] = (0, 255, 0)
    overlay[common] = (255, 255, 255)
    return overlay


def colorize_instances(mask):
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for iid in np.unique(mask):
        if iid == 0:
            continue
        color = ((int(iid) * 67) % 255, (int(iid) * 131) % 255, (int(iid) * 197) % 255)
        out[mask == iid] = color
    return out


def main():
    args = parse_args()
    repo = Path.cwd()
    out = (repo / args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    overrides = [
        f"runtime.resolution.width={args.width}",
        f"runtime.resolution.height={args.height}",
        f"runtime.seed={args.seed}",
        f"models.target_models.0.instances_per_scene.min={args.target_min}",
        f"models.target_models.0.instances_per_scene.max={args.target_max}",
    ]
    # Apply the same count range to all custom distractor assets.
    cfg = load_pipeline_config(args.config, overrides=overrides)
    for model in cfg.models.distractors.custom_models:
        model.instances_per_scene.min = args.distractor_min
        model.instances_per_scene.max = args.distractor_max

    targets = {
        model.name: load_gltf_mesh(model.path, model.name, model.up_axis, model.scale, model.target_height_m)
        for model in cfg.models.target_models
    }
    distractors = {
        model.name: load_gltf_mesh(model.path, model.name, model.up_axis, model.scale, model.target_height_m)
        for model in cfg.models.distractors.custom_models
    }
    plans = build_plans(args, cfg, targets, distractors)

    manifest = {
        "engine": "BLENDER_EEVEE",
        "qa_reference_masks": True,
        "output_dir": str(out),
        "resolution": {"width": args.width, "height": args.height},
        "eevee_samples": args.eevee_samples,
        "ambient_occlusion": True,
        "ao_distance": 3.0,
        "ao_factor": 1.15,
        "exposure": -0.65,
        "use_instancing": True,
        "camera_culling": False,
        "scenes": [asdict(plan) for plan in plans],
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    blender = Path.home() / ".cache/syngen-render-benchmark/blender/3.0/usr/bin/blender"
    if not blender.is_file():
        import shutil as _shutil
        found = _shutil.which("blender")
        if not found:
            raise RuntimeError("Blender executable not found")
        blender = Path(found)
    worker = repo / "scripts/_eevee_bpy_worker.py"
    blender_root = blender.resolve().parent.parent
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join([
        str(blender_root / "lib"),
        str(blender_root / "lib/aarch64-linux-gnu"),
        "/usr/local/cuda-12.6/targets/aarch64-linux/lib",
        "/usr/lib/aarch64-linux-gnu/nvidia",
        "/usr/lib/aarch64-linux-gnu",
        env.get("LD_LIBRARY_PATH", ""),
    ])
    env["BLENDER_SYSTEM_SCRIPTS"] = str(blender_root / "share/blender/scripts")
    env["BLENDER_SYSTEM_DATAFILES"] = str(blender_root / "share/blender/datafiles")
    env.setdefault("DISPLAY", ":0")
    env.setdefault("XAUTHORITY", "/run/user/1000/gdm/Xauthority")

    started = time.perf_counter()
    result = subprocess.run(
        [str(blender), "-b", "--factory-startup", "--python-exit-code", "1",
         "--python", str(worker), "--", "--manifest", str(manifest_path)],
        capture_output=True, text=True, timeout=3600, env=env,
    )
    (out / "eevee_worker.log").write_text(result.stdout + "\n--- STDERR ---\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout[-3000:] + "\n" + result.stderr[-3000:])

    rasterizer = _SoftwareRasterizer()
    rows = []
    montage_tiles = []
    for plan in plans:
        frame = int(plan.frame_index) + 1
        rgb_path = out / f"scene_{frame:02d}_eevee.png"
        reference_path = out / f"scene_{frame:02d}_eevee_reference_ids.npy"
        if not rgb_path.is_file() or not reference_path.is_file():
            raise FileNotFoundError(f"Missing Eevee RGB/reference for scene {frame}")
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        reference = np.load(reference_path).astype(np.uint16)
        drawables = collect_drawables(plan, targets, distractors)
        _rgb, raster, _unocc = rasterizer.render(
            drawables, plan,
            args.width * args.supersample, args.height * args.supersample,
            0.0, 0.0, 1,
        )
        if args.supersample > 1:
            raster = cv2.resize(raster, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
        mismatch = reference != raster
        foreground_ref = reference > 0
        foreground_raster = raster > 0
        intersection = int(np.count_nonzero(foreground_ref & foreground_raster))
        union = int(np.count_nonzero(foreground_ref | foreground_raster))
        fg_iou = intersection / max(union, 1)
        per_instance = {}
        for iid in sorted(set(np.unique(reference).tolist()) | set(np.unique(raster).tolist())):
            if iid == 0:
                continue
            a, b = reference == iid, raster == iid
            inter = int(np.count_nonzero(a & b))
            uni = int(np.count_nonzero(a | b))
            per_instance[str(iid)] = {
                "reference_pixels": int(a.sum()),
                "raster_pixels": int(b.sum()),
                "iou": inter / max(uni, 1),
            }
        cv2.imwrite(str(out / f"scene_{frame:02d}_raster_mask.png"), raster)
        cv2.imwrite(str(out / f"scene_{frame:02d}_reference_mask_color.png"), colorize_instances(reference))
        cv2.imwrite(str(out / f"scene_{frame:02d}_raster_mask_color.png"), colorize_instances(raster))
        cv2.imwrite(str(out / f"scene_{frame:02d}_mask_difference.png"), mismatch.astype(np.uint8) * 255)
        cv2.imwrite(str(out / f"scene_{frame:02d}_overlay.png"), make_overlay(rgb, reference, raster))
        rows.append({
            "scene": frame,
            "objects": len(plan.objects),
            "target_instances": sum(obj.is_target for obj in plan.objects),
            "target_roll_pitch_yaw": [
                [round(obj.roll_rad, 4), round(obj.pitch_rad, 4), round(obj.yaw_rad, 4)]
                for obj in plan.objects if obj.is_target
            ],
            "foreground_iou": fg_iou,
            "pixel_disagreement": float(np.mean(mismatch)),
            "reference_foreground_pixels": int(foreground_ref.sum()),
            "raster_foreground_pixels": int(foreground_raster.sum()),
            "per_instance": per_instance,
        })
        # Time-labelled RGB / overlay / difference tri-panel.
        overlay = cv2.imread(str(out / f"scene_{frame:02d}_overlay.png"))
        diff = cv2.imread(str(out / f"scene_{frame:02d}_mask_difference.png"), cv2.IMREAD_GRAYSCALE)
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        overlay = cv2.resize(overlay, (args.width, args.height))
        diff = cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)
        montage_tiles.append(np.concatenate([rgb_bgr, overlay, diff], axis=1))

    # Contact sheet: three panels per scene (Eevee RGB | overlay | exact diff).
    header = 32
    tile_h, tile_w = args.height, args.width * 3
    cols = 2
    row_h = tile_h + header
    rows_count = (len(montage_tiles) + cols - 1) // cols
    sheet = np.full((rows_count * row_h, cols * tile_w, 3), 248, dtype=np.uint8)
    for index, tile in enumerate(montage_tiles):
        rr, cc = divmod(index, cols)
        x, y = cc * tile_w, rr * row_h
        sheet[y + header:y + header + tile_h, x:x + tile_w] = tile
        row = rows[index]
        cv2.putText(
            sheet,
            f"Scene {row['scene']:02d} | {row['objects']} objects | foreground IoU {row['foreground_iou']:.5f}",
            (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA,
        )
    cv2.imwrite(str(out / "eevee_mask_alignment_montage.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])

    summary = {
        "seed": args.seed,
        "resolution": [args.width, args.height],
        "scenes": len(plans),
        "elapsed_seconds": time.perf_counter() - started,
        "mean_foreground_iou": float(np.mean([row["foreground_iou"] for row in rows])),
        "minimum_foreground_iou": float(min(row["foreground_iou"] for row in rows)),
        "mean_pixel_disagreement": float(np.mean([row["pixel_disagreement"] for row in rows])),
        "scene_metrics": rows,
        "acceptance": {
            "target_foreground_iou": 0.995,
            "target_pixel_disagreement": 0.001,
            "passed": all(row["foreground_iou"] >= 0.995 and row["pixel_disagreement"] <= 0.001 for row in rows),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("scenes", "mean_foreground_iou", "minimum_foreground_iou", "mean_pixel_disagreement", "acceptance")}, indent=2))


if __name__ == "__main__":
    main()
