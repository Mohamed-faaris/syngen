"""Benchmark the dedicated ModernGL uint32 instance-mask pass against Eevee QA IDs."""
from __future__ import annotations

import argparse
import json
import statistics
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from scripts.benchmark_eevee_mask_alignment import build_plans, parse_args
from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.moderngl.mask_renderer import ModernGLMaskRenderer
from syngen.config.loader import load_pipeline_config


def main():
    args = parse_args()
    args.scenes = 8
    args.seed = 20261219
    args.width, args.height = 640, 360
    args.target_min, args.target_max = 8, 10
    args.distractor_min, args.distractor_max = 2, 4
    cfg = load_pipeline_config(args.config, overrides=[
        f"runtime.resolution.width={args.width}",
        f"runtime.resolution.height={args.height}",
        f"runtime.seed={args.seed}",
        f"models.target_models.0.instances_per_scene.min={args.target_min}",
        f"models.target_models.0.instances_per_scene.max={args.target_max}",
    ])
    for model in cfg.models.distractors.custom_models:
        model.instances_per_scene.min = args.distractor_min
        model.instances_per_scene.max = args.distractor_max
    targets = {
        m.name: load_gltf_mesh(m.path, m.name, m.up_axis, m.scale, m.target_height_m)
        for m in cfg.models.target_models
    }
    distractors = {
        m.name: load_gltf_mesh(m.path, m.name, m.up_axis, m.scale, m.target_height_m)
        for m in cfg.models.distractors.custom_models
    }
    plans = build_plans(args, cfg, targets, distractors)
    root = Path("outputs/eevee_mask_alignment_stress")
    renderer = ModernGLMaskRenderer(cfg.runtime.moderngl.backend, require_hardware=True)
    records = []
    try:
        for plan in plans:
            frame = int(plan.frame_index) + 1
            start = time.perf_counter()
            mask = renderer.render(plan, targets, distractors, args.width, args.height)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            reference = np.load(root / f"scene_{frame:02d}_eevee_reference_ids.npy").astype(np.uint16)
            intersection = int(np.count_nonzero((reference > 0) & (mask > 0)))
            union = int(np.count_nonzero((reference > 0) | (mask > 0)))
            fg_iou = intersection / max(union, 1)
            exact = float(np.mean(reference == mask))
            ids = sorted(set(np.unique(reference).tolist()) | set(np.unique(mask).tolist()))
            per_instance = {}
            for iid in ids:
                if iid == 0:
                    continue
                a, b = reference == iid, mask == iid
                inter = int(np.count_nonzero(a & b))
                uni = int(np.count_nonzero(a | b))
                per_instance[str(iid)] = inter / max(uni, 1)
            cv2.imwrite(str(root / f"scene_{frame:02d}_gpu_mask.png"), mask)
            diff = reference != mask
            cv2.imwrite(str(root / f"scene_{frame:02d}_gpu_mask_difference.png"), diff.astype(np.uint8) * 255)
            rgb = cv2.imread(str(root / f"scene_{frame:02d}_eevee.png"))
            overlay = rgb.copy()
            ref_fg, gpu_fg = reference > 0, mask > 0
            overlay[ref_fg] = (overlay[ref_fg] * 0.65 + np.array([255, 0, 255]) * 0.35).astype(np.uint8)
            overlay[gpu_fg] = (overlay[gpu_fg] * 0.65 + np.array([0, 255, 0]) * 0.35).astype(np.uint8)
            overlay[ref_fg & gpu_fg] = (
                overlay[ref_fg & gpu_fg] * 0.5 + np.array([255, 255, 255]) * 0.5
            ).astype(np.uint8)
            cv2.imwrite(str(root / f"scene_{frame:02d}_gpu_overlay.png"), overlay)
            records.append({
                "scene": frame,
                "objects": len(plan.objects),
                "targets": sum(obj.is_target for obj in plan.objects),
                "gpu_mask_ms": elapsed_ms,
                "stage_timings_ms": dict(renderer.last_timings_ms),
                "foreground_iou": fg_iou,
                "exact_pixel_match": exact,
                "minimum_instance_iou": min(per_instance.values(), default=1.0),
                "mean_instance_iou": statistics.mean(per_instance.values()) if per_instance else 1.0,
                "per_instance_iou": per_instance,
            })
            print(
                f"SCENE {frame}: {elapsed_ms:.2f} ms | foreground IoU {fg_iou:.6f} "
                f"| exact pixels {exact:.6%} | min instance IoU "
                f"{records[-1]['minimum_instance_iou']:.6f}",
                flush=True,
            )
    finally:
        renderer.close()

    times = [r["gpu_mask_ms"] for r in records]
    all_iou = [v for r in records for v in r["per_instance_iou"].values()]
    stage_keys = ("collect_drawables_ms", "geometry_prepare_ms", "gpu_upload_ms", "gpu_draw_readback_ms")
    summary = {
        "renderer": renderer.renderer_info,
        "mean_stage_timings_ms": {
            key: statistics.mean(r["stage_timings_ms"][key] for r in records)
            for key in stage_keys
        },
        "resolution": [args.width, args.height],
        "scene_count": len(records),
        "mean_gpu_mask_ms": statistics.mean(times),
        "median_gpu_mask_ms": statistics.median(times),
        "total_gpu_mask_ms": sum(times),
        "mean_foreground_iou": statistics.mean(r["foreground_iou"] for r in records),
        "minimum_foreground_iou": min(r["foreground_iou"] for r in records),
        "mean_exact_pixel_match": statistics.mean(r["exact_pixel_match"] for r in records),
        "mean_instance_iou": statistics.mean(all_iou),
        "minimum_instance_iou": min(all_iou),
        "scenes": records,
    }
    (root / "gpu_mask_benchmark.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k not in ("renderer", "scenes")}, indent=2))


if __name__ == "__main__":
    main()
