# SynGen completion and validation report

**Date:** 2026-12-21  
**Target:** NVIDIA Jetson Orin, aarch64, Linux 5.15.148-tegra  
**Repository:** `main`  
**Dataset:** `artifacts/datasets/segmentation-300-2026-12-21/`

## Executive summary

SynGen generated and validated a 300-image instance-segmentation dataset. The dataset contains RGB images, instance-ID masks, COCO RLE annotations, YOLO segmentation labels and immutable USD scene snapshots. BlenderProc and Eevee reference-mask paths were repaired and exercised on the Orin. USD PBR texture authoring, calibrated camera handling, plugin discovery, dataset validation and renderer benchmarks were extended.

The built-in renderers are not yet fully migrated to snapshot-native rendering: the USD snapshot is generated and verified as a standard scene artifact, while existing built-in backends still use the `ScenePlan` compatibility adapter. The external native renderer plugin contract and entry-point discovery are available.

## 1. Generated dataset

| Metric | Result |
|---|---:|
| RGB images | 300 |
| Resolution | 640 × 480 |
| Train / validation / test | 240 / 45 / 15 |
| COCO instance annotations | 1,059 |
| YOLO segmentation polygons | 1,059 |
| USD scene snapshots | 300 |
| Background-only images | 9 |
| Quality accepted / rejected | 300 / 0 |
| Dataset size | 1.5 GB |

Validation performed:

- `scripts/validate_dataset.py`: zero errors, including per-image YOLO/COCO instance-count agreement.
- `pycocotools`: all 1,059 uncompressed COCO RLE masks decoded with exact agreement to the exported annotation areas.
- Ultralytics 8.4.250 / PyTorch 2.6.0: all 300 images and 1,059 segmentation polygons loaded without errors. The loader produced 640×640 image tensors and 160×160 instance-mask tensors. The environment is CPU-only; model training was not run.
- One missing YOLO polygon was repaired by rebuilding YOLO labels from the lossless COCO RLE masks. Thin and single-pixel contours now have a valid polygon fallback.

Visual preview: [16-image contact sheet](../segmentation-300-2026-12-21/contact-sheet.png).

## 2. USD scene and material pipeline

- USD snapshots are generated for each scene and their root layer and external dependencies are verified.
- `SnapshotManager.verify_many` hashes shared dependencies once per batch.
- USD mesh authoring includes UV primvars and base-colour texture dependencies.
- glTF PBR channels supported in the USD material network: base colour, normal, metallic-roughness, occlusion, emissive, alpha and double-sided state.
- Alpha-texture loading and material-network compilation are covered by integration tests.
- Texture dependencies are content-addressed and pinned by snapshot manifests.

The standard generation pipeline still constructs `ScenePlan` as its primary in-memory plan. The USD snapshot is now a standard, verified artifact, but built-in backends continue to render through the legacy compatibility adapter. A complete snapshot-native built-in renderer migration remains outstanding.

## 3. Camera calibration

- Added and validated pinhole intrinsics (`fx`, `fy`, `cx`, `cy`) with reference image dimensions and render-resolution scaling.
- Invalid partial calibration and principal points outside the reference image are rejected.
- Independent Orin GPU projection regression test passed.
- Eevee calibrated RGB and reference-mask integration test passed.
- BlenderProc camera pose updates now explicitly select the keyframed frame before direct Blender renders, preventing later scenes in a batch from reusing an earlier camera pose.

Lens distortion is not modeled; the current camera contract is a calibrated pinhole model.

## 4. BlenderProc and Eevee mask integration

### BlenderProc

Installed a persistent ARM64-compatible BlenderProc 2.3.0 / Blender 3.0.1 runtime. The wrapper is:

`~/.local/bin/syngen-blenderproc`

The worker renders RGB through Blender's compositor and creates per-instance Cycles emission masks. This avoids the all-zero `IndexOB` pass observed on the cached Blender build. Mesh datablocks and material slots are isolated per object, polygon material indices are reset, and transparent mask backgrounds are handled explicitly.

A repeated-instance, multi-scene regression test passed. In the renderer benchmark, BlenderProc achieved mean instance-mask IoU **0.97783** and minimum **0.96536** against the software reference across 10 scenes.

A complete one-image SynGen pipeline run using BlenderProc and USD snapshots also passed dataset validation and produced three visible instances.

### Eevee

The `eevee_aov` compatibility option uses the reliable per-instance emission-reference path (`eevee_reference`) rather than the unreliable native AOV/index output. Per-object material slots and polygon material indices are normalized before each mask pass. Eevee reference-mask alignment against ModernGL passed the calibrated integration test.

## 5. Renderer throughput benchmark

**Orin · 480 × 320 · 10 deterministic scenes · first two scenes excluded from steady-state timing.** Eevee and BlenderProc timings include full worker startup and are not directly comparable to steady-state backend timings.

| Backend | Images/s | Mean mask IoU | Minimum mask IoU |
|---|---:|---:|---:|
| Software rasterizer | 7.220 | 1.00000 | 1.00000 |
| PyRender EGL | 7.253 | 1.00000 | 1.00000 |
| ModernGL GPU | **26.511** | 0.99992 | 0.99986 |
| Eevee + ModernGL masks | 1.314 | 0.99993 | 0.99986 |
| BlenderProc + Cycles emission masks | 0.755 | 0.97783 | 0.96536 |

ModernGL delivered approximately **3.67×** the software rasterizer throughput in this run, with mask IoU above 0.9999. It remains the recommended high-throughput backend for this workload.

Mitsuba's LLVM backend passed its isolated rendering test. It was skipped in the combined benchmark because Dr.Jit aborted with a native nanothread assertion on this ARM64 host. The CUDA/OptiX variant is not available on this device.

Benchmark artifacts:

- [Renderer benchmark JSON](../renderer-benchmark-2026-12-21-v3/renderer_benchmark.json)
- [Renderer benchmark CSV](../renderer-benchmark-2026-12-21-v3/renderer_benchmark.csv)

## 6. Resource benchmark

**Orin · 480 × 320 · six images per backend.** These figures include generation and worker startup, not just the render call. Process-tree RSS includes detached Blender processes. Jetson uses unified memory, so separate per-process GPU memory is not reported; GR3D utilization is included instead.

| Backend | Peak process-tree RSS | Peak system RAM delta | Max GR3D |
|---|---:|---:|---:|
| Lightweight | 402 MiB | 330 MiB | 0% |
| ModernGL | 307 MiB | 244 MiB | 31% |
| Eevee | 772 MiB | 690 MiB | 12% |
| BlenderProc | 1,242 MiB | 1,154 MiB | 98% |

EMC utilization was not available from the current `tegrastats` parser. The resource benchmark captures the worker process tree and detached Blender processes.

Benchmark artifacts:

- [Resource benchmark JSON](../renderer-resource-benchmark-2026-12-21-v2/resource_benchmark.json)
- [Resource benchmark CSV](../renderer-resource-benchmark-2026-12-21-v2/resource_benchmark.csv)

## 7. Automated validation

Full Python 3.11.18 test suite on the Orin:

- **55 tests passed**
- **1 skipped** (the test explicitly verifies the missing-OpenUSD error path; OpenUSD is installed)
- `compileall` and `git diff --check` passed.

Additional integration checks:

- BlenderProc: procedural emission-mask test and repeated-GLB multi-scene alignment test passed.
- Eevee: RGB/ModernGL mask test and calibrated reference-mask alignment test passed.
- USD: real OpenUSD stage creation, texture dependency snapshotting and PBR material-network tests passed.
- Camera: independent calibrated GPU projection regression passed.
- Dataset: COCO RLE exact round trips and Ultralytics dataset loading passed.

## 8. Remaining engineering work

1. Migrate built-in renderers from the `ScenePlan` compatibility adapter to native `RenderJob` consumption of USD snapshots. External plugin discovery and the native plugin contract are already available.
2. Run an actual Ultralytics training smoke test on a supported CUDA device; current validation covered dataset parsing and mask loading only.
3. Re-run Mitsuba benchmarking in an isolated process or resolve the ARM64 Dr.Jit nanothread assertion.
4. Add lens-distortion calibration/augmentation support if the target camera requires it.
5. Extend resource instrumentation to report EMC utilization and per-engine GPU memory where the platform exposes reliable counters.

## Recommendation

Use ModernGL as the default high-throughput renderer and retain BlenderProc/Eevee as validated alternative render paths. Keep the 300-image dataset as a versioned local artifact; do not commit the 1.5 GB generated dataset into Git. Continue with snapshot-native migration of built-in renderers as the next architectural milestone.
