#!/usr/bin/env python3
"""Reproducible same-scene renderer benchmark for SynGen backends.

This is a generation-engine benchmark only. It does not train or evaluate a model.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from create_sample_box import create_sample_white_blue_box_glb

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.lightweight import LightweightBackend
from syngen.backends.eevee_backend import EeveeBackend
from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.mitsuba import MitsubaBackend
from syngen.backends.moderngl import ModernGLBackend
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene


def iou(a, b) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def benchmark(name, factory, plans, reference_masks):
    backend = factory()
    effective = name
    renderer_info = {}
    if name == "pyrender_egl":
        effective = getattr(backend, "_active_engine", "unknown")
    if name == "moderngl":
        renderer_info = dict(getattr(backend, "renderer_info", {}) or {})
    timings, overlaps = [], []
    try:
        # Warm-up is excluded from reported throughput.
        warm = list(backend.render_batch(plans[:2]))
        del warm
        for index, plan in enumerate(plans[2:], start=2):
            start = time.perf_counter()
            frame = next(backend.render_batch([plan]))
            timings.append(time.perf_counter() - start)
            overlaps.append(iou(frame.instance_mask, reference_masks[index]))
        total = sum(timings)
        return {
            "backend": name,
            "effective_backend": effective,
            "samples": len(timings),
            "total_seconds": round(total, 4),
            "mean_seconds_per_image": round(float(np.mean(timings)), 4),
            "median_seconds_per_image": round(float(np.median(timings)), 4),
            "p95_seconds_per_image": round(float(np.percentile(timings, 95)), 4),
            "images_per_second": round(len(timings) / total, 3) if total else 0.0,
            "mean_instance_mask_iou_vs_software": round(float(np.mean(overlaps)), 5),
            "min_instance_mask_iou_vs_software": round(float(np.min(overlaps)), 5),
            "renderer_info": renderer_info,
            "per_scene_mask_iou": [round(float(value), 5) for value in overlaps],
        }
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()


def benchmark_full_batch(name, factory, plans, reference_masks):
    """Measure backends that execute the complete batch in one worker process."""
    backend = factory()
    try:
        start = time.perf_counter()
        frames = list(backend.render_batch(plans))
        total = time.perf_counter() - start
        overlaps = [iou(frame.instance_mask, reference_masks[index])
                    for index, frame in enumerate(frames)]
        return {
            "backend": name,
            "effective_backend": name,
            "samples": len(frames),
            "total_seconds": round(total, 4),
            "mean_seconds_per_image": round(total / max(len(frames), 1), 4),
            "median_seconds_per_image": None,
            "p95_seconds_per_image": None,
            "images_per_second": round(len(frames) / total, 3) if total else 0.0,
            "mean_instance_mask_iou_vs_software": round(float(np.mean(overlaps)), 5),
            "min_instance_mask_iou_vs_software": round(float(np.min(overlaps)), 5),
            "timing_scope": "full batch including worker startup",
            "renderer_info": {},
            "per_scene_mask_iou": [round(float(value), 5) for value in overlaps],
        }
    finally:
        close = getattr(backend, "close", None)
        if callable(close): close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=10)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/reports/syngen-readiness-2026-12-20")
    parser.add_argument("--zero-roll", action="store_true", help="Disable camera roll to isolate renderer projection alignment")
    parser.add_argument("--square-intrinsics", action="store_true", help="Use fx=fy and centered principal point to isolate sensor projection")
    parser.add_argument("--blender-executable", type=Path,
                        default=Path.home() / ".cache/syngen-render-benchmark/blender/3.0/usr/bin/blender")
    parser.add_argument("--skip-mitsuba", action="store_true",
                        help="Skip Mitsuba when its native Dr.Jit thread pool is unstable on the host")
    parser.add_argument("--blenderproc-executable", type=Path,
                        default=Path(os.environ.get("SYNGEN_BLENDERPROC_EXECUTABLE", "")))
    args = parser.parse_args()
    if args.scenes < 4:
        raise SystemExit("Use at least 4 scenes so warm-up and measured samples are both meaningful")
    args.output.mkdir(parents=True, exist_ok=True)
    asset = create_sample_white_blue_box_glb(args.output / "benchmark_textured_box.glb")
    cfg = load_pipeline_config(ROOT / "configs/pipeline.yaml", overrides=[
        "runtime.num_images={}".format(args.scenes),
        "runtime.resolution.width={}".format(args.width),
        "runtime.resolution.height={}".format(args.height),
        "runtime.seed=1337",
        "camera_calibration={fx: 410.0, fy: 410.0, cx: 240.0, cy: 160.0, width: 480, height: 320}",
        "runtime.lightweight.supersample_factor=1",
        "runtime.mitsuba.sample_count=2",
        "runtime.mitsuba.max_depth=4",
    ])
    model = cfg.models.target_models[0]
    model.path = str(asset)
    model.target_height_m = 0.12
    loaded = load_gltf_mesh(asset, model.name, model.up_axis, model.scale, model.target_height_m)
    targets = {model.name: loaded}
    plans = [
        plan_scene(i, "benchmark", 1337 + i, cfg, cfg.environments[i % len(cfg.environments)].preset,
                   targets, {})
        for i in range(args.scenes)
    ]
    if args.zero_roll or args.square_intrinsics:
        for plan in plans:
            if args.zero_roll:
                plan.camera.roll_deg = 0.0
            if args.square_intrinsics:
                plan.camera.fx = plan.camera.fy = 410.0
                plan.camera.cx, plan.camera.cy = args.width * 0.5, args.height * 0.5
                plan.camera.calibration_width, plan.camera.calibration_height = args.width, args.height

    software_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
    software_cfg.runtime.backend = "lightweight"
    software_cfg.runtime.lightweight.engine = "software"
    software = LightweightBackend(software_cfg, targets, {})
    reference_masks = []
    try:
        reference_masks = [frame.instance_mask.copy() for frame in software.render_batch(plans)]
    finally:
        close = getattr(software, "close", None)
        if callable(close): close()

    results = []
    results.append(benchmark("software", lambda: LightweightBackend(software_cfg, targets, {}), plans, reference_masks))
    pyrender_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
    pyrender_cfg.runtime.backend = "lightweight"
    pyrender_cfg.runtime.lightweight.engine = "pyrender_egl"
    results.append(benchmark("pyrender_egl", lambda: LightweightBackend(pyrender_cfg, targets, {}), plans, reference_masks))

    gl_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
    gl_cfg.runtime.backend = "moderngl"
    results.append(benchmark("moderngl", lambda: ModernGLBackend(gl_cfg, targets, {}), plans, reference_masks))

    mi_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
    mi_cfg.runtime.backend = "mitsuba"
    mi_cfg.runtime.mitsuba.variant = "llvm_ad_rgb"
    if not args.skip_mitsuba:
        results.append(benchmark("mitsuba_llvm", lambda: MitsubaBackend(mi_cfg, targets, {}), plans, reference_masks))

    if args.blender_executable.is_file():
        eevee_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
        eevee_cfg.runtime.backend = "eevee"
        eevee_cfg.runtime.eevee.blender_executable = str(args.blender_executable.resolve())
        eevee_cfg.runtime.eevee.mask_backend = "moderngl"
        eevee_cfg.runtime.eevee.mask_require_hardware = True
        results.append(benchmark_full_batch(
            "eevee_blender3", lambda: EeveeBackend(eevee_cfg, targets, {}), plans, reference_masks
        ))

    if args.blenderproc_executable.is_file():
        bproc_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
        bproc_cfg.runtime.backend = "blenderproc"
        bproc_cfg.runtime.blenderproc.blender_executable = str(args.blenderproc_executable.resolve())
        bproc_cfg.runtime.blenderproc.cycles_samples = 2
        bproc_cfg.runtime.blenderproc.use_denoiser = False
        results.append(benchmark_full_batch(
            "blenderproc_cycles", lambda: BlenderProcBackend(bproc_cfg, targets, {}),
            plans, reference_masks
        ))

    report = {
        "device": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "resolution": {"width": args.width, "height": args.height},
        "scene_count": args.scenes,
        "warmup_scenes_excluded": 2,
        "seed_start": 1337,
        "zero_roll": bool(args.zero_roll),
        "square_intrinsics": bool(args.square_intrinsics),
        "asset": str(asset),
        "notes": [
            "Same deterministic ScenePlans and textured GLB were used for all backends.",
            "First two scenes per backend were warm-up and excluded from timing.",
            "Instance-mask IoU is measured against the software rasterizer output.",
            ("Mitsuba benchmark uses LLVM CPU variant; CUDA/OptiX availability is tested separately."
             if not args.skip_mitsuba else
             "Mitsuba skipped in this run because Dr.Jit nanothread aborted on this ARM64 host."),
            "Eevee uses the cached Blender executable when available; its timing includes full worker startup.",
            "BlenderProc is included when --blenderproc-executable or SYNGEN_BLENDERPROC_EXECUTABLE is set; its timing includes full worker startup.",
        ],
        "results": results,
    }
    (args.output / "renderer_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "renderer_benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["backend", "effective_backend", "samples", "total_seconds", "mean_seconds_per_image",
                  "median_seconds_per_image", "p95_seconds_per_image", "images_per_second",
                  "mean_instance_mask_iou_vs_software", "min_instance_mask_iou_vs_software"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in fields})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
