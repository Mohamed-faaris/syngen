# SynGen

Config-driven 3D-to-2D synthetic data generation pipeline built for detecting **white-and-blue boxes on mostly white shelves**.

## Key Features

- **Zero Hardcoding**: Every input model, shelf preset, lighting range, camera pose, distractor rule, and annotation export option is driven by YAML files in `configs/` (validated by Pydantic) with optional `--set` CLI overrides.
- **Rendering Backends**:
  - lightweight: Fast rasterizer (PyRender EGL/OSMesa or NumPy/OpenCV fallback) for rapid iteration and high-volume prototyping.
  - blenderproc: Photorealistic BlenderProc2 + Cycles with CUDA/OptiX/CPU rendering.
  - eevee: Blender Eevee for fast rasterized RGB; the shared software triangle rasterizer generates uint16 instance masks from the same ScenePlan and camera.
  - moderngl and mitsuba: optional hardware-raster and path-tracing backends.
- **White-Shelf Domain Presets**:
  - `white_retail_shelf.yaml`: Matte white laminate gondola with solid back panel and price rails.
  - `glossy_metal_rack.yaml`: Semi-gloss powder-coated white metal rack with cool LEDs and specular highlights.
  - `cluttered_aisle.yaml`: Warm-lit off-white/cream shelves with denser white/blue hard-negative distractors and blue price rails.
- **Unified Annotations**: Exports **YOLO** (`labels/<split>/*.txt` + `data.yaml`), **COCO JSON** (`annotations/instances_<split>.json` with simplified polygons), **16-bit Instance Segmentation PNGs** (`masks/<split>/*.png`), and visual **QC Overlays** (`qc/<split>/*_qc.jpg`).

## Quickstart (Cloud GPU: Colab / RunPod / AWS)

### 1. Install Dependencies

For **Lightweight mode**:
```bash
pip install -r requirements.txt
pip install -e .
```

For **BlenderProc2 + Cycles mode** (recommended for final photorealistic training data on NVIDIA GPU):
```bash
pip install -r requirements-blenderproc.txt
pip install -e .
```

### 2. Add Your `.glb` / `.gltf` 3D Models

Place your 3D models inside `assets/models/` and list them in `configs/models.yaml`. To test immediately without your own asset, generate a sample white-and-blue `.glb` box:

```bash
python3 scripts/create_sample_box.py
```

### 3. Run the Pipeline

Run with the default lightweight rasterizer:
```bash
python3 scripts/generate.py --config configs/pipeline.yaml
```

Switch to **BlenderProc2 + Cycles** on Cloud GPU without editing any files:
```bash
python3 scripts/generate.py --config configs/pipeline.yaml \
  --set runtime.backend=blenderproc \
  --set runtime.device=cuda \
  --set runtime.num_images=500
```

### 4. Validate the Generated Dataset

```bash
python3 scripts/validate_dataset.py --dataset-dir outputs/white_blue_box_shelf_v1
```

## Docker (RunPod / AWS / GCP)

```bash
docker build -t syngen:latest .
docker run --gpus all -v $(pwd)/assets:/workspace/syngen/assets -v $(pwd)/outputs:/workspace/syngen/outputs \
  syngen:latest --config configs/pipeline.yaml --set runtime.backend=blenderproc
```

## Pushing to GitHub

This repository is pre-configured with `origin` pointing to `https://github.com/Mohamed-faaris/syngen.git`:

```bash
git status
git push -u origin main
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```


## ModernGL EGL Backend

ModernGL provides a headless OpenGL 3.3 renderer for supported EGL devices, including the tested Jetson Orin NX configuration. It renders RGB and exact integer instance IDs in separate framebuffer attachments and uses the depth buffer for contact-shadow/AO post-processing.

Install the optional renderer dependencies in the environment used to run SynGen:

```bash
pip install -e '.[moderngl]'
```

Select it in `configs/runtime.yaml`:

```yaml
backend: "moderngl"
moderngl:
  backend: "egl"
  require_hardware: true
```

Or override the backend for one run:

```bash
python3 scripts/generate.py --config configs/pipeline.yaml \
  --set runtime.backend=moderngl \
  --set runtime.moderngl.require_hardware=true
```

Set `require_hardware: true` to reject software OpenGL renderers such as llvmpipe. The backend requires EGL and OpenGL 3.3; it does not install or configure system graphics drivers. No root privileges are required if ModernGL and glcontext are installed in the active Python environment.

The ModernGL test uses a deterministic synthetic box to verify RGB output and the integer instance-ID attachment:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_moderngl_backend.py' -v
```

Current limitations: the first implementation uses the existing centered-FOV camera model, does not yet consume calibrated camera intrinsics/distortion, and returns no per-instance unoccluded-area estimate. It supports the current uint16 annotation export range (instance IDs 1–65535).


## Eevee RGB + Shared Rasterizer Masks

The eevee backend renders RGB with Blender Eevee and generates instance masks with a dedicated ModernGL integer-ID pass on the Orin GPU. Both consume the same ScenePlan, imported model geometry, object transforms, and camera pose/intrinsics. The mask pass uses an R32UI framebuffer, GPU depth testing, and one indexed draw call per scene; it does not run lighting, texture sampling, RGB shading, or CPU pixel loops. Eevee is not used to create production masks. The previous CPU rasterizer remains available as an explicit fallback with runtime.eevee.mask_backend=software.

Select it with:

    python3 scripts/generate.py --config configs/pipeline.yaml \
      --set runtime.backend=eevee \
      --set runtime.eevee.taa_render_samples=64

runtime.eevee.blender_executable can point to a Blender binary. On the tested Jetson Orin setup, Eevee 3.0.1 requires the active Xorg display (DISPLAY=:0); the backend sets the display environment for its background worker. The worker renders RGB only in production. Extra per-instance binary Eevee reference passes are enabled only by the mask-alignment validation script.

### Mask alignment stress test

The stress benchmark generates dense shelf scenes with 8–10 target boxes, additional distractors, and upright, side-lying, face-lying, compound roll/pitch, and full-yaw orientations:

    python scripts/benchmark_eevee_mask_alignment.py \
      --scenes 8 --target-min 8 --target-max 10 \
      --distractor-min 2 --distractor-max 4 \
      --width 640 --height 360 --seed 20261219

The benchmark saves Eevee RGB, per-instance reference masks, rasterizer masks, RGB overlays, colorized masks, and difference maps under outputs/eevee_mask_alignment_stress/.

On the Jetson Orin validation run (8 scenes, 14–23 placed objects per scene), GPU masks achieved **0.999997 mean foreground IoU**, **0.999977 minimum foreground IoU**, and **99.99989% mean exact-pixel agreement** against Eevee reference IDs. The mean GPU mask pass took **86.0 ms** (median 80.2 ms), compared with **4,059.7 ms** for the previous CPU software path: approximately **47× faster**. All eight scenes passed the IoU ≥ 0.995 and pixel disagreement ≤ 0.1% criteria. One scene had only a tiny edge-coverage discrepancy; all other scenes matched every pixel. The test also caught and fixed a rasterizer bug where multi-primitive GLB objects were rotated around each primitive's own centre instead of one shared object pivot.

The test uses binary Eevee ID references for validation only. Production masks are generated by ModernGL on the Orin GPU. A full eight-scene Eevee+GPU-mask batch completed in 7.71 seconds including Blender process startup (0.96 s/frame amortized).

## Mitsuba 3 Path Tracing Backend

Mitsuba 3 is available as an optional path-tracing backend. On Jetson Orin,
use the LLVM CPU JIT variant; the tested Orin image does not include
libnvoptix.so.1, so the CUDA/OptiX variant cannot initialize.

Install in the active project environment:

    pip install -e '.[mitsuba]'

Select it with:

    runtime:
      backend: "mitsuba"
      mitsuba:
        variant: "llvm_ad_rgb"
        sample_count: 16
        max_depth: 8

Or override for a one-off run:

    python scripts/generate.py --config configs/pipeline.yaml \
      --set runtime.backend=mitsuba \
      --set runtime.mitsuba.variant=llvm_ad_rgb

The backend converts shared scene primitives into UV/normal-preserving OBJ
meshes, uses Mitsuba's principled BSDF and bitmap textures, adds the scene's
HDR environment and area lights, and exports the common RGB/instance-mask
RenderFrame contract. RGB is path traced; the instance mask uses a dedicated
one-sample albedo AOV pass.

### LuxCoreRender on Jetson Orin

LuxCoreRender is not registered as a runnable backend on this ARM64 target.
The current pyluxcore release has no Linux ARM64 wheel, the official Linux
build guide requires GCC 14, and NVIDIA does not provide an official OpenCL
runtime for Jetson. A source build and CUDA-specific validation are required
before this engine can be safely enabled here. The x86-64 Linux wheel is not
compatible with Orin.
