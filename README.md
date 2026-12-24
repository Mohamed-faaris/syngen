# SynGen

Modular, config-driven synthetic data generation SDK for **computer vision and robotics** across general environments. SynGen generates RGB images, exact instance-ID masks, annotations, quality reports, and training-ready dataset exports. Model training and evaluation are external responsibilities.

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
- **Instance Ground Truth**: Exact integer instance IDs, per-instance class registry, visible masks, boxes, areas, visibility ratios, and annotation validation.
- **Instance Segmentation Exports**: YOLO polygon labels (largest visible external contour per instance), COCO instance segmentation JSON, lossless instance masks (16-bit PNG or uint32 NPY when required), and visual QC overlays.
- **Programmatic API**: `SynGenClient` exposes generation to external Python programs without coupling them to internal pipeline modules.
- **Strict Responsibility Boundary**: SynGen generates and validates datasets. Model training, evaluation, failure analysis, and deciding what to generate are owned by the external ecosystem.

## Modular Python SDK

SynGen exposes independently usable Scene, Rendering, Ground Truth, and Export
APIs, plus an optional manager for configuration, dependency injection,
component registration, and lifecycle management.

    from syngen import SynGen
    sdk = SynGen()  # built-in defaults are loaded automatically
    print(sdk.exporters.names())

The default exporter registry includes COCO, YOLO, the custom robotics 6D
format, and BOP. Exporters can also be imported and called directly. See
the SDK architecture guide (docs/architecture/sdk.md) for configuration,
dependency injection, dataset contracts, coordinate conventions, and BOP
requirements.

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

## Clutter-Only Environment

The clutter_only environment creates a dense isolated pile of 88 mixed primitives
on an extended dark neutral floor: cuboids, cylinders and spheres in varied scales and rotations.
It deliberately has no shelf, room walls, ceiling, or configured product targets.
The pile is background clutter (instance ID 0), useful for occlusion and negative-scene tests.

Render three views with:

    python scripts/render_environment_gallery.py --environment clutter_only \
      --output outputs/clutter_only_gallery

The result is saved as three individual RGB renders, matching all-zero 16-bit masks,
a contact sheet and a scene manifest. The clutter geometry is deterministic per fixture.

## Environment Types and Placement Surfaces

SynGen now separates the scene environment from its reusable shelf library.
Room context is configured at configs/environments/<environment>/environment.yaml,
while shelf geometry and shelf presets remain shared under environment/shelves/.

Five environment-level scenes have been added:

- full_supermarket: parallel stocked aisles, chilled display wall, produce islands,
  bakery/deli cases, checkout lanes, store columns and tiled circulation floor.
- ecommerce_fulfillment: dense multi-tier pick racks, stocked bays, conveyor lines,
  scanner arch, packing benches and inbound/outbound pallet staging.
- road: open two-lane outdoor road with asphalt, lane markings, crosswalk, sidewalks,
  curbs, streetlights, signs, parked vehicles and simple urban building massing.
- loading_dock: dock doors and shelters, levelers, bumpers, staging lanes, pallets,
  forklift and pallet-handling equipment.
- home_dining_table: domestic dining/kitchen room with a wooden table, four chairs,
  kitchen counter/cabinets, refrigerator, window, pendant lamp and living-room context.

Environment rooms select a placement surface independently:
- shelf: normal SynGen shelf placement.
- ground: floor-level placement for road and dock scenes.
- table: tabletop placement for the home dining scene.

Render the five selected environment types (three camera views per type) with:

    python scripts/render_environment_gallery.py \
      --environment full_supermarket ecommerce_fulfillment road loading_dock home_dining_table \
      --output outputs/selected_environment_gallery

The gallery is stored as individual RGB JPEGs, uint16 instance-mask PNGs,
environment_contact_sheet.jpg, and scene_manifest.json. No ZIP archive is
created by this workflow.

### External scene references

The procedural layouts were informed by public scene/dataset references:
Supermarket Operations (CC0): https://3dassets.dev/packs/supermarket-operations
Staer Warehouses: https://www.staer.ai/news/an-open-warehouse-dataset-for-physical-ai-research/
Cityscapes: https://www.cityscapes-dataset.com/
ProcTHOR: https://procthor.allenai.org/
3D-FRONT: https://arxiv.org/abs/2011.09127

These references inform scene composition only; this change does not bundle their
datasets or third-party models. Review each source's licence before importing any
external assets.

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

## USD scene snapshots (default scene artifact)

OpenUSD is now the default persistent scene representation. Every generated
sample is compiled to a file-backed USD stage, packaged as an immutable
`SceneSnapshot`, and verified before its Render Engine job starts. Snapshot
manifests pin the root layer and all resolved geometry/texture dependencies by
SHA-256. Shared content-addressed material textures live under
`scenes/_textures/` rather than being duplicated for each frame.

OpenUSD is a core dependency (`usd-core>=24.3`):

```bash
pip install -e .
```

Example:

```python
from pathlib import Path
from syngen.scene_snapshot import SnapshotManager

manager = SnapshotManager(Path('runs/snapshots'))
snapshot = manager.create(
    Path('scene.usda'),
    random_seed=42,
    metadata={'generator': 'syngen'},
)
manager.verify(snapshot)
```

The `RenderJob` carries the verified snapshot. Third-party native renderer
plugins can consume `job.scene.snapshot` directly. The built-in renderers still
use an explicit ScenePlan compatibility bridge while their engine-native USD
readers are migrated; set `runtime.scene_artifact_format: scene_plan_compat`
only on systems where OpenUSD is intentionally unavailable. On ARM64, use a
platform-compatible OpenUSD build if the PyPI wheel is unavailable.


## Architecture boundaries

SynGen is organized around two logical subsystems:

- **Scene Generator** (`src/syngen/scene_generator/`) owns deterministic scene
  planning and the USD scene compiler. It returns renderer-neutral scene artifacts.
- **Render Engine** (`src/syngen/render_engine/`) owns render jobs, engine
  capabilities, adapters, plugin registries and composable pass validation.

The main pipeline creates a verified USD snapshot for each sample and passes
it through the Render Engine job/pass contract. Third-party renderers can be
installed as Python entry points in the `syngen.renderers` group. Built-in
renderers still use an explicit ScenePlan compatibility adapter until their
native USD readers are completed; see
`docs/architecture/rendering-backend-design.md` for the exact migration boundary.

### USD material profile

The GLTF loader and USD compiler support base-colour, normal,
metallic-roughness, occlusion and emissive maps, plus OPAQUE/MASK/BLEND alpha
modes and per-material factors. Texture dependencies are content-addressed.
The current profile uses `TEXCOORD_0`; KHR texture transforms, non-zero UV sets,
per-texture sampler filtering parity and lens distortion are not yet supported.
Occlusion is retained as a custom `UsdPreviewSurface` shader input so capable
renderers can consume it; not every renderer evaluates that custom input yet.


## Programmatic Generation API

Other programs can request datasets through the public Python client. The caller owns model evaluation and decides which configuration/distributions to request; SynGen only generates and validates the requested data.

```python
from syngen import SynGenClient

client = SynGenClient()
result = client.generate(
    config_path="configs/pipeline.yaml",
    overrides=[
        "runtime.num_images=500",
        "runtime.backend=moderngl",
        "runtime.seed=42",
    ],
)

print(result.output_dir)
print(result.summary)
```

The first public transport is in-process Python. A network service can be added behind the same request/result contract when a real deployment requirement exists; SynGen does not require a server to be used programmatically.

## Architecture Boundary

- **External ecosystem:** training, model evaluation, failure analysis, and deciding which data to request.
- **SynGen:** dataset specification, scenario/scene generation, asset handling, rendering, ground-truth creation, sample quality control, export, and artifact provenance.

Quality control verifies generated images and annotations only. It does not evaluate a trained model.


### Extending environment fixtures

Environment layout identifiers and fixture `kind` values are open strings rather than closed enums. A Python integration can register a custom fixture builder with `syngen.environments.room_builder.register_environment_fixture(kind, builder)`. The builder receives the fixture dictionary and returns the environment geometry parts. Built-in fixture kinds remain available.


### Camera calibration and extension plugins

Optional camera calibration can be supplied in the pipeline YAML using
`camera_calibration: {fx, fy, cx, cy, width, height}`. Intrinsics are scaled
to the output resolution and exported with each scene's metadata. FOV-based
randomized cameras remain the default when calibration is omitted.

Renderer plugins can be installed as Python entry points in the
`syngen.renderers` group and discovered through `RenderPluginRegistry.discover()`.
Environment fixture builders use the `syngen.environment_fixtures` entry-point
group and `discover_environment_fixtures()`. Scene-generation strategies use
`syngen.scene_generators` and `SceneGeneratorRegistry.discover()`. See
`docs/architecture/rendering-backend-design.md` for the plugin contract.


## Validation and benchmarking

Validate the exported annotation files and masks, then load the YOLO-seg split
through Ultralytics' actual dataset parser (the latter does not train a model):

```bash
python scripts/validate_dataset.py --dataset-dir /path/to/dataset
python scripts/validate_ultralytics_dataset.py --dataset /path/to/dataset --imgsz 640
# Rebuild YOLO-seg labels losslessly from COCO RLE if labels need repair.
python scripts/rebuild_yolo_seg_labels_from_coco.py --dataset /path/to/dataset
```

Reproduce renderer throughput and target-device resource measurements:

```bash
python scripts/benchmark_renderers.py --scenes 10 --width 480 --height 320 --skip-mitsuba
SYNGEN_BLENDERPROC_EXECUTABLE="$HOME/.local/bin/syngen-blenderproc" \
  python scripts/benchmark_renderers.py --scenes 10 --width 480 --height 320 --skip-mitsuba
python scripts/benchmark_renderer_resources.py \
  --backends lightweight,moderngl,eevee,blenderproc \
  --scenes 12 --width 640 --height 480
```

The resource benchmark samples the process tree and Jetson `tegrastats` (system
RAM, GR3D and EMC). Jetson unified-memory deltas are system-level measurements,
not per-process GPU-memory accounting.

### BlenderProc on Jetson Orin

See [`docs/architecture/blenderproc-orin.md`](docs/architecture/blenderproc-orin.md)
for the tested ARM64 Blender 3.0.1 / BlenderProc 2.3 compatibility setup.

For the tested runtime:

```bash
bash scripts/setup_blenderproc_orin.sh
export SYNGEN_BLENDERPROC_EXECUTABLE="$HOME/.local/bin/syngen-blenderproc"
```

The worker renders RGB through Blender's compositor and generates per-instance
Cycles emission masks. It deliberately avoids the all-zero `IndexOB` pass in
the cached Blender build. Mask renders are slower than a working single-pass
index buffer, but keep the same camera, geometry and occlusion as RGB.

### Latest Orin validation

The 2026-12-21 Orin run generated a 300-image segmentation dataset and validated
COCO RLE, YOLO segmentation loading, USD snapshots, BlenderProc and Eevee mask
paths, renderer throughput and resource usage. See
[`artifacts/reports/syngen-completion-2026-12-21/report.md`](artifacts/reports/syngen-completion-2026-12-21/report.md)
for the full results. Generated dataset files remain local and are not tracked
in Git.
