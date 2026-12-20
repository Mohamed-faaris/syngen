"""Same-scene timing and contact-sheet comparison on Jetson Orin.

Renders scene 1 at 320x240 using Cycles, PyRender, ModernGL, and Mitsuba
(8/32/128/512 SPP). Scene generation, camera, assets, and lighting are shared.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from benchmark_full_renderers import load_assets, make_plans
from syngen.backends.lightweight import LightweightBackend
from syngen.backends.mitsuba import MitsubaBackend
from syngen.backends.moderngl import ModernGLBackend
from syngen.config.loader import load_pipeline_config

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = Path("/home/darsipro/local-code-twin/testing/moderngl/.venv/bin/python")
BLENDER_ROOT = Path("/home/darsipro/.cache/syngen-render-benchmark/blender/3.0")


def save_frame(frame, output: Path, name: str) -> Path:
    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(output / f"{name}.png")
    mask = np.asarray(frame.instance_mask, dtype=np.uint16)
    np.save(output / f"{name}_ids.npy", mask)
    color = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for iid in np.unique(mask):
        if int(iid) <= 0:
            continue
        color[mask == iid] = (
            (int(iid) * 73 + 45) % 220 + 25,
            (int(iid) * 131 + 35) % 220 + 25,
            (int(iid) * 197 + 15) % 220 + 25,
        )
    Image.fromarray(color).save(output / f"{name}_ids_color.png")
    return output / f"{name}.png"


def render_cycles(plan, output: Path, width: int, height: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "output_dir": str(output.resolve()),
        "resolution": {"width": width, "height": height},
        "cycles_samples": 16,
        "denoise": False,
        "scenes": [asdict(plan)],
    }
    manifest_path = output / "cycles_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        str(BLENDER_ROOT / part)
        for part in (
            "usr/lib",
            "usr/lib/aarch64-linux-gnu",
            "lib/aarch64-linux-gnu",
        )
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["BLENDER_SYSTEM_SCRIPTS"] = str(BLENDER_ROOT / "usr/share/blender/scripts")
    env["BLENDER_SYSTEM_DATAFILES"] = str(BLENDER_ROOT / "usr/share/blender/datafiles")
    started = time.perf_counter()
    result = subprocess.run(
        [
            str(BLENDER_ROOT / "usr/bin/blender"),
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(ROOT / "scripts/_cycles_bpy_worker.py"),
            "--",
            "--manifest",
            str(manifest_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    process_ms = (time.perf_counter() - started) * 1000.0
    (output / "cycles.log").write_text(
        result.stdout + "\n--- STDERR ---\n" + result.stderr,
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(
            f"Cycles failed with exit={result.returncode}: "
            f"{(result.stdout + result.stderr)[-5000:]}"
        )
    records = [
        json.loads(line.split(" ", 1)[1])
        for line in result.stdout.splitlines()
        if line.startswith("CYCLES_RESULT ")
    ]
    if len(records) != 1:
        raise RuntimeError(f"Expected one Cycles result, received {len(records)}")
    return {
        "backend": "Cycles",
        "variant": "Blender 3.0.1 ARM64 / CPU / 16 spp / denoising off",
        "spp": 16,
        "render_ms": float(records[0]["render_ms"]),
        "process_ms": process_ms,
        "image": str(output / "scene_01_cycles.png"),
    }


def render_raster_backends(cfg_path, plan, targets, distractors, output, width, height):
    rows = []

    os.environ["PYOPENGL_PLATFORM"] = "egl"
    cfg = load_pipeline_config(
        cfg_path,
        overrides=[
            "runtime.backend=lightweight",
            "runtime.lightweight.engine=pyrender_egl",
            f"runtime.resolution.width={width}",
            f"runtime.resolution.height={height}",
        ],
    )
    backend = LightweightBackend(cfg, targets, distractors)
    if backend._active_engine != "pyrender":
        raise RuntimeError("PyRender EGL unavailable; refusing a silent software fallback")
    try:
        started = time.perf_counter()
        frame = next(backend.render_batch([plan]))
        elapsed = (time.perf_counter() - started) * 1000.0
        path = save_frame(frame, output, "scene_01_pyrender")
        rows.append({
            "backend": "PyRender",
            "variant": "EGL rasterizer",
            "spp": 1,
            "render_ms": elapsed,
            "process_ms": elapsed,
            "image": str(path),
        })
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    cfg = load_pipeline_config(
        cfg_path,
        overrides=[
            "runtime.backend=moderngl",
            "runtime.moderngl.backend=egl",
            "runtime.moderngl.require_hardware=true",
            f"runtime.resolution.width={width}",
            f"runtime.resolution.height={height}",
        ],
    )
    backend = ModernGLBackend(cfg, targets, distractors)
    try:
        started = time.perf_counter()
        frame = next(backend.render_batch([plan]))
        elapsed = (time.perf_counter() - started) * 1000.0
        path = save_frame(frame, output, "scene_01_moderngl")
        rows.append({
            "backend": "ModernGL",
            "variant": str(backend.renderer_info.get("renderer", "EGL")),
            "spp": 1,
            "render_ms": elapsed,
            "process_ms": elapsed,
            "image": str(path),
        })
    finally:
        backend.close()
    return rows


def render_mitsuba(cfg_path, plan, targets, distractors, output, width, height):
    rows = []
    for spp in (8, 32, 128, 512):
        cfg = load_pipeline_config(
            cfg_path,
            overrides=[
                "runtime.backend=mitsuba",
                "runtime.mitsuba.variant=llvm_ad_rgb",
                f"runtime.mitsuba.sample_count={spp}",
                "runtime.mitsuba.max_depth=8",
                f"runtime.resolution.width={width}",
                f"runtime.resolution.height={height}",
            ],
        )
        backend = MitsubaBackend(cfg, targets, distractors)
        try:
            started = time.perf_counter()
            frame = next(backend.render_batch([plan]))
            elapsed = (time.perf_counter() - started) * 1000.0
            path = save_frame(frame, output, f"scene_01_mitsuba_{spp}spp")
            rows.append({
                "backend": "Mitsuba 3",
                "variant": "llvm_ad_rgb (Orin CPU JIT)",
                "spp": spp,
                "render_ms": elapsed,
                "process_ms": elapsed,
                "image": str(path),
            })
            print(f"MITSUBA spp={spp} render_ms={elapsed:.1f}", flush=True)
        finally:
            backend.close()
    return rows


def labelled_panel(image_path: Path, title: str, ms: float, spp: int, width: int, height: int):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    top = np.full((54, width, 3), 248, dtype=np.uint8)
    cv2.putText(top, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    suffix = f"{ms/1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms"
    cv2.putText(top, f"{spp} spp | {suffix}", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (65, 65, 65), 1, cv2.LINE_AA)
    return np.vstack((top, image))


def build_contact_sheets(output: Path, rows, width: int, height: int):
    display_w = 560
    display_h = int(round(display_w * height / width))
    major = [
        ("Cycles", next(r for r in rows if r["backend"] == "Cycles")),
        ("PyRender", next(r for r in rows if r["backend"] == "PyRender")),
        ("ModernGL", next(r for r in rows if r["backend"] == "ModernGL")),
        ("Mitsuba 3 · 512 SPP", next(r for r in rows if r["backend"] == "Mitsuba 3" and r["spp"] == 512)),
    ]
    panels = [
        labelled_panel(Path(r["image"]), title, r["render_ms"], r["spp"], display_w, display_h)
        for title, r in major
    ]
    contact = cv2.hconcat(panels)
    cv2.imwrite(str(output / "renderer_contact_sheet.png"), contact)

    spp_rows = [r for r in rows if r["backend"] == "Mitsuba 3"]
    spp_panels = [
        labelled_panel(Path(r["image"]), f"Mitsuba · {r['spp']} SPP", r["render_ms"], r["spp"], display_w, display_h)
        for r in spp_rows
    ]
    cv2.imwrite(str(output / "mitsuba_spp_contact_sheet.png"), cv2.hconcat(spp_panels))


def main():
    output = ROOT / "outputs" / "mitsuba_experiment" / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    width, height, seed = 320, 240, 20261218
    cfg_path = ROOT / "configs/pipeline.yaml"
    cfg = load_pipeline_config(
        cfg_path,
        overrides=[
            f"runtime.resolution.width={width}",
            f"runtime.resolution.height={height}",
        ],
    )
    targets, distractors = load_assets(cfg)
    plan = make_plans(cfg, targets, distractors, 1, seed)[0]
    (output / "scene_manifest.json").write_text(
        json.dumps(asdict(plan), indent=2),
        encoding="utf-8",
    )

    rows = []
    rows.append(render_cycles(plan, output, width, height))
    rows.extend(render_raster_backends(cfg_path, plan, targets, distractors, output, width, height))
    rows.extend(render_mitsuba(cfg_path, plan, targets, distractors, output, width, height))

    with (output / "timings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["backend", "variant", "spp", "render_ms", "process_ms", "image"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "scene": "SynGen scene 1 / white retail shelf",
        "seed": seed,
        "resolution": [width, height],
        "assets": [x.name for x in plan.objects],
        "objects": len(plan.objects),
        "shelf_parts": len(plan.shelf.parts),
        "lights": len(plan.lighting.lights),
        "hdri": plan.lighting.hdri_path,
        "settings": {
            "Cycles": "16 spp, CPU, denoising off",
            "PyRender": "EGL rasterization",
            "ModernGL": "EGL/OpenGL on NVIDIA Tegra Orin",
            "Mitsuba": "LLVM CPU JIT, max depth 8, 8/32/128/512 spp",
        },
        "results": rows,
        "note": (
            "Same geometry, assets, camera, and sampled light plan. Renderer "
            "shading and integrator costs differ; SPP is not directly equivalent "
            "between path tracing and rasterization. Cycles and Mitsuba timings "
            "measure render work; raster timings include backend render/readback."
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_contact_sheets(output, rows, width, height)
    print(json.dumps(summary, indent=2))
    print("OUTPUT", output)


if __name__ == "__main__":
    main()
