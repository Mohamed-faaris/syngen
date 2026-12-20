"""Benchmark identical, asset-backed SynGen shelf scenes with Cycles, PyRender and ModernGL.

Example:
  python scripts/benchmark_full_renderers.py --samples 5 --width 640 --height 360

The output contains each renderer's RGB image, segmentation masks for the
raster backends, exact shared scene manifests, per-renderer timing and a montage.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.lightweight import LightweightBackend
from syngen.backends.moderngl import ModernGLBackend
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene


def load_assets(cfg):
    targets = {}
    for item in cfg.models.target_models:
        targets[item.name] = load_gltf_mesh(
            path=item.path,
            name=item.name,
            up_axis=item.up_axis,
            scale=item.scale,
            target_height_m=item.target_height_m,
        )
    distractors = {}
    for item in cfg.models.distractors.custom_models:
        distractors[item.name] = load_gltf_mesh(
            path=item.path,
            name=item.name,
            up_axis=item.up_axis,
            scale=item.scale,
            target_height_m=item.target_height_m,
        )
    return targets, distractors


def make_plans(cfg, targets, distractors, count, seed):
    plans = []
    # Cycle through all configured environment presets before repeating, so five
    # scenes exercise the white shelf, glossy rack and cluttered aisle layouts.
    for index in range(count):
        entry = cfg.environments[index % len(cfg.environments)]
        plan = plan_scene(
            frame_index=index,
            split="benchmark",
            seed=seed + index,
            cfg=cfg,
            env_preset=entry.preset,
            loaded_targets=targets,
            loaded_distractors=distractors,
        )
        plans.append(plan)
    return plans


def save_frame(frame, output_dir, index, backend, rows):
    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    mask = np.asarray(frame.instance_mask)
    stem = f"scene_{index:02d}_{backend}"
    rgb_path = output_dir / f"{stem}.png"
    mask_path = output_dir / f"{stem}_ids.png"
    Image.fromarray(rgb, mode="RGB").save(rgb_path)
    # Preserve the exact uint16 instance map as a separate lossless NumPy file.
    np.save(output_dir / f"{stem}_ids.npy", mask.astype(np.uint16, copy=False))
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for instance_id in np.unique(mask):
        if int(instance_id) == 0:
            continue
        color = (
            (int(instance_id) * 73 + 45) % 220 + 25,
            (int(instance_id) * 131 + 35) % 220 + 25,
            (int(instance_id) * 197 + 15) % 220 + 25,
        )
        color_mask[mask == instance_id] = color
    Image.fromarray(color_mask, mode="RGB").save(mask_path)
    return rgb_path


def color_stats(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read rendered image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "luma_mean": float(gray.mean()),
        "luma_std": float(gray.std()),
        "non_background_fraction": float(np.mean(np.any(image < 248, axis=2))),
    }


def render_pyrender(config_path, plans, targets, distractors, output_dir, width, height):
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    cfg = load_pipeline_config(
        config_path,
        overrides=[
            "runtime.backend=lightweight",
            "runtime.lightweight.engine=pyrender_egl",
            f"runtime.resolution.width={width}",
            f"runtime.resolution.height={height}",
        ],
    )
    backend = LightweightBackend(cfg, targets, distractors)
    if backend._active_engine != "pyrender":
        raise RuntimeError("PyRender EGL did not initialize; refusing to substitute the software renderer")
    rows = []
    paths = []
    try:
        for index, plan in enumerate(plans, start=1):
            started = time.perf_counter()
            frame = next(backend.render_batch([plan]))
            elapsed = (time.perf_counter() - started) * 1000.0
            path = save_frame(frame, output_dir, index, "pyrender", rows)
            rows.append({
                "scene": index,
                "backend": "PyRender",
                "render_ms": elapsed,
                "objects": len(plan.objects),
                "shelf_parts": len(plan.shelf.parts),
                **color_stats(path),
            })
            paths.append(path)
            print(f"PYRENDER scene={index} objects={len(plan.objects)} render_ms={elapsed:.1f}", flush=True)
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()
    return rows, paths


def render_moderngl(config_path, plans, targets, distractors, output_dir, width, height):
    cfg = load_pipeline_config(
        config_path,
        overrides=[
            "runtime.backend=moderngl",
            "runtime.moderngl.backend=egl",
            "runtime.moderngl.require_hardware=true",
            f"runtime.resolution.width={width}",
            f"runtime.resolution.height={height}",
        ],
    )
    backend = ModernGLBackend(cfg, targets, distractors)
    rows = []
    paths = []
    try:
        for index, plan in enumerate(plans, start=1):
            started = time.perf_counter()
            frame = next(backend.render_batch([plan]))
            elapsed = (time.perf_counter() - started) * 1000.0
            path = save_frame(frame, output_dir, index, "moderngl", rows)
            rows.append({
                "scene": index,
                "backend": "ModernGL",
                "render_ms": elapsed,
                "objects": len(plan.objects),
                "shelf_parts": len(plan.shelf.parts),
                **color_stats(path),
            })
            paths.append(path)
            print(f"MODERNGL scene={index} objects={len(plan.objects)} render_ms={elapsed:.1f}", flush=True)
    finally:
        backend.close()
    return rows, paths, backend.renderer_info


def render_cycles(manifest_path, output_dir):
    blender = Path(os.environ.get(
        "SYNGEN_CYCLES_BLENDER",
        "/home/darsipro/.cache/syngen-render-benchmark/blender/3.0/usr/bin/blender",
    ))
    if not blender.is_file():
        raise FileNotFoundError(f"Blender binary not found: {blender}")
    blender_root = blender.parent.parent
    env = os.environ.copy()
    lib_dirs = [
        blender_root / "lib",
        blender_root / "lib" / "aarch64-linux-gnu",
        blender_root / "lib" / "arm-linux-gnueabihf",
        blender_root / "lib" / "x86_64-linux-gnu",
        blender_root / "lib" / "aarch64-linux-gnu",
    ]
    # Debian's Blender runtime libraries are in the extracted usr/lib tree.
    extracted_root = blender_root
    cuda_root = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    cuda_lib = cuda_root / "targets" / "aarch64-linux" / "lib"
    cuda_bin = cuda_root / "bin"
    env["LD_LIBRARY_PATH"] = ":".join(
        [str(p) for p in lib_dirs] + [str(cuda_lib), "/usr/lib/aarch64-linux-gnu/nvidia"]
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = str(cuda_bin) + ":" + env.get("PATH", "")
    env["CUDA_HOME"] = str(cuda_root)
    env["CUDA_PATH"] = str(cuda_root)
    env["BLENDER_SYSTEM_SCRIPTS"] = str(extracted_root / "share" / "blender" / "scripts")
    env["BLENDER_SYSTEM_DATAFILES"] = str(extracted_root / "share" / "blender" / "datafiles")

    worker = ROOT / "scripts" / "_cycles_bpy_worker.py"
    log_path = output_dir / "cycles.log"
    command = [
        str(blender),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(worker),
        "--",
        "--manifest",
        str(manifest_path),
    ]
    started = time.perf_counter()
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    elapsed_total = (time.perf_counter() - started) * 1000.0
    log_path.write_text(result.stdout + "\n--- STDERR ---\n" + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"Cycles worker failed with exit {result.returncode}. "
            f"See {log_path}.\n{(result.stdout + result.stderr)[-6000:]}"
        )
    rows = []
    for line in result.stdout.splitlines():
        if line.startswith("CYCLES_RESULT "):
            record = json.loads(line.split(" ", 1)[1])
            path = Path(record["image"])
            rows.append({
                "scene": record["scene"],
                "backend": f"Cycles ({record.get('device', 'CPU')})",
                "render_ms": record["render_ms"],
                "scene_build_ms": record.get("scene_build_ms"),
                "objects": record["objects"],
                "shelf_parts": None,
                "cycles_samples": record.get("samples"),
                "camera_culled_meshes": record.get("camera_culled_meshes", 0),
                "instance_cache_hits": record.get("instance_cache_hits", 0),
                "unique_model_imports": record.get("unique_model_imports"),
                **color_stats(path),
            })
            print(
                f"CYCLES scene={record['scene']} objects={record['objects']} "
                f"samples={record['samples']} render_ms={record['render_ms']:.1f}",
                flush=True,
            )
    if len(rows) != len(json.loads(manifest_path.read_text())["scenes"]):
        raise RuntimeError(f"Cycles rendered {len(rows)} scenes; expected all manifest scenes. See {log_path}")
    return rows, elapsed_total


def write_montage(output_dir, count, width, height):
    # Every panel includes the measured render time from metrics.csv.
    panel_w = 640
    panel_h = int(round(panel_w * height / width))
    header = 38
    row_h = panel_h + header
    canvas = np.full((count * row_h, panel_w * 3, 3), 245, dtype=np.uint8)
    metrics_path = output_dir / "metrics.csv"
    time_map = {}
    if metrics_path.is_file():
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            for item in csv.DictReader(handle):
                backend_name = item["backend"].lower()
                if backend_name.startswith("cycles"):
                    backend_name = "cycles"
                key = (int(item["scene"]), backend_name)
                time_map[key] = float(item["render_ms"])
    renderers = ("cycles", "pyrender", "moderngl")
    for scene in range(1, count + 1):
        for col, backend in enumerate(renderers):
            path = output_dir / f"scene_{scene:02d}_{backend}.png"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Missing benchmark image: {path}")
            image = cv2.resize(image, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            top = (scene - 1) * row_h
            left = col * panel_w
            canvas[top + header:top + header + panel_h, left:left + panel_w] = image
            elapsed = time_map.get((scene, backend))
            timing = "time n/a" if elapsed is None else f"{elapsed / 1000.0:.2f} s"
            label = f"Scene {scene:02d} | {backend.upper()} | {timing}"
            cv2.putText(canvas, label, (left + 10, top + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 1, cv2.LINE_AA)
    path = output_dir / "three_renderer_comparison.png"
    cv2.imwrite(str(path), canvas)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--cycles-samples", type=int, default=16)
    parser.add_argument("--cycles-device", choices=("CPU", "CUDA"), default="CPU")
    parser.add_argument("--cycles-include-cpu", action="store_true")
    parser.add_argument("--cycles-exposure", type=float, default=None)
    parser.add_argument("--cycles-adaptive-threshold", type=float, default=0.01)
    parser.add_argument("--cycles-min-samples", type=int, default=0)
    parser.add_argument("--cycles-no-adaptive", action="store_true")
    parser.add_argument("--cycles-max-bounces", type=int, default=6)
    parser.add_argument("--cycles-diffuse-bounces", type=int, default=4)
    parser.add_argument("--cycles-glossy-bounces", type=int, default=4)
    parser.add_argument("--cycles-transmission-bounces", type=int, default=4)
    parser.add_argument("--cycles-sample-clamp-indirect", type=float, default=10.0)
    parser.add_argument("--cycles-filter-width", "--cycles-pixel-filter-width", dest="cycles_filter_width", type=float, default=1.5)
    parser.add_argument("--cycles-tile-size", type=int, default=512)
    parser.add_argument("--cycles-auto-tile", action="store_true")
    parser.add_argument("--cycles-transparent-bounces", type=int, default=8)
    parser.add_argument("--cycles-volume-bounces", type=int, default=0)
    parser.add_argument("--cycles-no-caustics", action="store_true")
    parser.add_argument("--cycles-fast-gi", action="store_true")
    parser.add_argument("--cycles-fast-gi-method", choices=("REPLACE", "ADD"), default="REPLACE")
    parser.add_argument("--cycles-fast-gi-bounces", type=int, default=1)
    parser.add_argument("--cycles-persistent-data", action="store_true")
    parser.add_argument("--cycles-camera-culling", action="store_true")
    parser.add_argument("--cycles-no-instancing", action="store_true")
    parser.add_argument("--denoise", dest="denoise", action="store_true")
    parser.add_argument("--no-denoise", dest="denoise", action="store_false")
    parser.set_defaults(denoise=False)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "full_scene_benchmark_5")
    args = parser.parse_args()
    if args.samples != 5:
        print(f"Requested samples: {args.samples}", flush=True)
    if args.samples < 1:
        parser.error("--samples must be >= 1")

    args.output.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "configs" / "pipeline.yaml"
    cfg = load_pipeline_config(
        config_path,
        overrides=[
            f"runtime.resolution.width={args.width}",
            f"runtime.resolution.height={args.height}",
            f"runtime.seed={args.seed}",
        ],
    )
    targets, distractors = load_assets(cfg)
    plans = make_plans(cfg, targets, distractors, args.samples, args.seed)

    manifest = {
        "output_dir": str(args.output.resolve()),
        "resolution": {"width": args.width, "height": args.height},
        "cycles_samples": args.cycles_samples,
        "cycles_device": args.cycles_device,
        "include_cpu": args.cycles_include_cpu,
        "exposure": args.cycles_exposure,
        "adaptive_sampling": not args.cycles_no_adaptive,
        "adaptive_threshold": args.cycles_adaptive_threshold,
        "adaptive_min_samples": args.cycles_min_samples,
        "max_bounces": args.cycles_max_bounces,
        "diffuse_bounces": args.cycles_diffuse_bounces,
        "glossy_bounces": args.cycles_glossy_bounces,
        "transmission_bounces": args.cycles_transmission_bounces,
        "sample_clamp_indirect": args.cycles_sample_clamp_indirect,
        "filter_width": args.cycles_filter_width,
        "tile_size": args.cycles_tile_size,
        "use_auto_tile": args.cycles_auto_tile,
        "transparent_bounces": args.cycles_transparent_bounces,
        "volume_bounces": args.cycles_volume_bounces,
        "caustics": not args.cycles_no_caustics,
        "fast_gi": args.cycles_fast_gi,
        "fast_gi_method": args.cycles_fast_gi_method,
        "fast_gi_bounces": args.cycles_fast_gi_bounces,
        "persistent_data": args.cycles_persistent_data,
        "camera_culling": args.cycles_camera_culling,
        "use_instancing": not args.cycles_no_instancing,
        "denoise": args.denoise,
        "scenes": [asdict(plan) for plan in plans],
    }
    manifest_path = args.output / "scene_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    scene_index = []
    for plan in plans:
        scene_index.append({
            "scene": plan.frame_index + 1,
            "seed": plan.seed,
            "environment": plan.shelf.preset_name,
            "objects": len(plan.objects),
            "targets": sum(1 for obj in plan.objects if obj.is_target),
            "distractors": sum(1 for obj in plan.objects if not obj.is_target),
            "shelf_parts": len(plan.shelf.parts),
            "lights": len(plan.lighting.lights),
            "hdr_environment": bool(plan.lighting.hdri_path),
        })
    (args.output / "scene_index.json").write_text(json.dumps(scene_index, indent=2) + "\n")

    all_rows = []
    cycles_rows, cycles_elapsed = render_cycles(manifest_path, args.output)
    all_rows.extend(cycles_rows)

    py_rows, _ = render_pyrender(
        config_path, plans, targets, distractors, args.output, args.width, args.height
    )
    all_rows.extend(py_rows)

    gl_rows, _, renderer_info = render_moderngl(
        config_path, plans, targets, distractors, args.output, args.width, args.height
    )
    all_rows.extend(gl_rows)

    fields = sorted({key for row in all_rows for key in row})
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "samples": args.samples,
        "seed": args.seed,
        "resolution": [args.width, args.height],
        "cycles": {
            "engine": "Blender Cycles",
            "blender_version": "3.0.1 (native ARM64 Ubuntu package)",
            "device": args.cycles_device,
            "include_cpu": args.cycles_include_cpu,
            "samples_per_pixel": args.cycles_samples,
            "denoising": args.denoise,
            "exposure": args.cycles_exposure,
            "adaptive_sampling": not args.cycles_no_adaptive,
            "adaptive_threshold": args.cycles_adaptive_threshold,
            "adaptive_min_samples": args.cycles_min_samples,
            "max_bounces": args.cycles_max_bounces,
            "sample_clamp_indirect": args.cycles_sample_clamp_indirect,
            "filter_width": args.cycles_filter_width,
            "tile_size": args.cycles_tile_size,
            "use_auto_tile": args.cycles_auto_tile,
            "transparent_bounces": args.cycles_transparent_bounces,
            "volume_bounces": args.cycles_volume_bounces,
            "caustics": not args.cycles_no_caustics,
            "fast_gi": args.cycles_fast_gi,
            "fast_gi_method": args.cycles_fast_gi_method,
            "fast_gi_bounces": args.cycles_fast_gi_bounces,
            "persistent_data": args.cycles_persistent_data,
            "camera_culling": args.cycles_camera_culling,
            "use_instancing": not args.cycles_no_instancing,
            "total_process_ms": cycles_elapsed,
            "mean_render_ms": mean(r["render_ms"] for r in cycles_rows),
            "median_render_ms": median(r["render_ms"] for r in cycles_rows),
        },
        "pyrender": {
            "engine": "PyRender/EGL",
            "mean_render_ms": mean(r["render_ms"] for r in py_rows),
            "median_render_ms": median(r["render_ms"] for r in py_rows),
        },
        "moderngl": {
            "engine": "ModernGL/EGL",
            "renderer": renderer_info,
            "mean_render_ms": mean(r["render_ms"] for r in gl_rows),
            "median_render_ms": median(r["render_ms"] for r in gl_rows),
        },
        "scene_description": "Same five SynGen ScenePlans, actual configured GLB products and distractors, generated shelf geometry, room enclosure, sampled lighting and camera poses. Backend shading and shadow implementations differ.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    montage = write_montage(args.output, args.samples, args.width, args.height)

    print("\n--- SCENES ---")
    print(json.dumps(scene_index, indent=2))
    print("\n--- SUMMARY ---")
    print(json.dumps(summary, indent=2))
    print(f"\nMontage: {montage}")
    print(f"Metrics: {args.output / 'metrics.csv'}")
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
