# SynGen Rendering Architecture Proposal

Status: migration in progress. Each sample is now compiled to a verified USD snapshot and the Render Engine job carries that snapshot. Render plugin entry points are discovered from `syngen.renderers`; native plugins can consume `job.scene.snapshot`. Built-in backends remain behind an explicit ScenePlan compatibility adapter until their engine-native USD readers are complete. This is not yet a complete backend-directory move.

## 1. Current repository structure

```text
syngen/
├── assets/                 # Source GLB/GLTF models and HDRIs
├── configs/                # YAML pipeline, model, environment and randomization settings
├── notebooks/              # Colab quickstart
├── scripts/                # Generation, asset conversion/download and validation entry points
├── src/syngen/
│   ├── annotations/         # YOLO, COCO, instance-mask and QC export
│   ├── assets/              # GLTF parser and normalized mesh data
│   ├── backends/            # RenderBackend, combined lightweight renderer, BlenderProc worker
│   ├── config/              # YAML loading and Pydantic schemas
│   ├── environments/        # Shelf geometry and lighting sampling
│   ├── placement/           # ScenePlan, object placement and camera pose sampling
│   ├── postprocess/         # Camera/image augmentation
│   ├── cli.py
│   └── pipeline.py          # Orchestrates loading -> planning -> rendering -> export
├── tests/
├── Dockerfile
├── pyproject.toml
└── requirements*.txt
```

## 2. Existing render flow

```mermaid
flowchart TD
    A[CLI + YAML config] --> B[Pipeline]
    B --> C[GLTF loader]
    B --> D[Scene planner]
    C --> E[LoadedMesh assets]
    D --> F[ScenePlan]
    E --> G[Backend factory in pipeline.py]
    F --> G
    G --> H[LightweightBackend]
    G --> I[BlenderProcBackend]
    H --> J[PyRender EGL / OSMesa]
    H --> K[NumPy software rasterizer]
    I --> L[BlenderProc worker + Cycles]
    J --> M[RenderFrame]
    K --> M
    L --> M
    M --> N[Postprocess]
    N --> O[DatasetExporter]
```

The current abstraction is a migration boundary: the Render Engine contract owns `RenderJob`, `PassResult`, capability negotiation and plugin discovery. The built-in ScenePlan backends are still adapted for compatibility; external plugins can bypass that bridge and read the immutable USD snapshot.

### Current responsibilities and coupling

| Current file | What it owns today | Concern |
|---|---|---|
| `backends/base.py` | Abstract backend and `RenderFrame` | Depth and metadata are optional; capabilities are declared separately in Render Engine |
| `backends/lightweight.py` | Software rasterizer, PyRender setup, engine auto-selection, ScenePlan-to-drawable conversion, shading/AO | Several independent engines and responsibilities are coupled in one large file |
| `backends/blenderproc_backend.py` | Subprocess lifecycle, manifest serialization, result loading | Also owns orchestration details that could be shared |
| `backends/_bproc_worker.py` | Blender scene construction, import, camera, lighting, Cycles and segmentation | Blender-specific implementation; this should remain isolated |
| `pipeline.py` | Hard-coded backend selection and full pipeline orchestration | Adding a backend requires editing the pipeline |
| `assets/gltf_loader.py` | GLTF parsing, transforms, material/texture extraction and normalization | Produces a useful renderer-neutral mesh representation, but not all GLTF features are represented |
| `placement/layout.py` | ScenePlan, camera pose and object placement | Good domain boundary; camera currently describes FOV rather than a full calibrated camera model |
| `annotations/exporters.py` | YOLO/COCO/mask export | Depends on the current mask representation and should not know which renderer produced it |

Specific observations:
- `LightweightBackend._select_engine()` silently falls back to software when PyRender/EGL initialization fails. That makes an unexpected CPU fallback easy to miss.
- `LightweightBackend` contains both `_SoftwareRasterizer` and `_render_pyrender()`, as well as drawable construction.
- `pipeline._build_backend()` uses a conditional chain, so every new backend requires another pipeline edit.
- The software rasterizer and PyRender path derive camera intrinsics from a single FOV and centered principal point. A calibrated camera matrix is not currently a first-class scene input.
- `RenderFrame` now supports optional metric depth. ModernGL returns metric depth; the PyRender path still computes depth internally without exposing it in `RenderFrame`.
- PyRender encodes instance IDs into two 8-bit colour channels; ModernGL can write integer IDs directly to an integer attachment.
- BlenderProc imports original GLB files in its worker to preserve imported materials/textures, while the lightweight route consumes the normalized `LoadedMesh` representation. These are two asset-to-renderer paths that need a documented common contract.

## 3. Proposed target structure

Do not create a separate pipeline for every renderer. Keep scene generation, randomization, annotation and export shared. Make renderers replaceable implementations behind one stable interface.

```text
src/syngen/
├── core/
│   ├── scene.py              # Renderer-neutral SceneIR / RenderScene dataclasses
│   ├── camera.py             # Camera intrinsics, extrinsics, clipping planes
│   ├── geometry.py           # Mesh/material/transform references
│   └── frame.py              # Standard RenderFrame and output validation
│
├── assets/
│   ├── gltf_loader.py        # GLB/GLTF decoding
│   ├── mesh.py               # LoadedMesh, MeshPrimitive, material/texture types
│   └── cache.py              # Optional decoded mesh/GPU upload cache
│
├── scene/
│   ├── compiler.py           # ScenePlan -> renderer-neutral SceneIR
│   ├── shelf.py              # Shelf geometry to scene nodes
│   ├── objects.py            # Placed objects to scene nodes
│   └── lighting.py           # Shared light descriptions
│
├── rendering/
│   ├── base.py               # RenderBackend contract + lifecycle
│   ├── registry.py           # Backend registration and lookup
│   ├── capabilities.py       # Supported outputs/features per backend
│   ├── validation.py         # Validate output dimensions, dtypes, IDs, depth
│   └── backends/
│       ├── software/
│       │   ├── backend.py
│       │   ├── rasterizer.py
│       │   └── shading.py
│       ├── pyrender/
│       │   ├── backend.py
│       │   └── scene_adapter.py
│       ├── moderngl/
│       │   ├── backend.py
│       │   ├── context.py
│       │   ├── scene_adapter.py
│       │   ├── shaders/
│       │   │   ├── mesh.vert
│       │   │   ├── pbr.frag
│       │   │   └── segmentation.frag
│       │   └── resources.py
│       └── blenderproc/
│           ├── backend.py
│           ├── manifest.py
│           └── worker.py
│
├── placement/                # Existing scene randomization and collision-free placement
├── environments/             # Existing shelf presets and lighting sampling
├── annotations/              # Existing YOLO/COCO/mask exporters
├── postprocess/               # Existing image-space camera augmentation
├── config/
├── pipeline.py
└── cli.py
```

This is a target layout, not a request to move everything immediately. The existing `placement/` and `environments/` packages can remain in place during the migration.

## 4. The contracts that make engines interchangeable

### 4.1 Renderer-neutral scene

The planner should not import ModernGL, PyRender, Blender or OpenGL. It should produce a deterministic `ScenePlan`. A scene compiler converts that plan into a renderer-neutral description:

- Mesh asset reference or normalized mesh data
- World transform (one explicit coordinate convention: right-handed, Z-up, metres)
- Material parameters and texture references
- Instance ID and semantic/class ID
- Shelf/environment geometry
- Camera model and pose
- Light descriptions and environment/HDRI reference

Each backend has a small adapter that converts this common description into its own API objects.

### 4.2 Camera contract

Replace FOV-only assumptions with a camera model that can represent:

- Image width and height
- Intrinsic matrix `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`
- Camera-to-world or world-to-camera pose (choose one canonical convention)
- Near and far clipping planes
- Optional distortion coefficients and a clearly defined distortion stage

FOV can remain as a convenience for randomized synthetic cameras. When calibration is supplied, the explicit intrinsics take precedence. Do not let each renderer independently guess the principal point or focal length.

### 4.3 Standard frame contract

Proposed internal output:

| Field | Type / convention |
|---|---|
| `rgb` | H×W×3, uint8, RGB order |
| `depth_m` | H×W, float32, metres; invalid/background pixels are 0 or NaN by one documented rule |
| `instance_ids` | H×W, uint32 internally; 0 is background |
| `semantic_ids` | Optional H×W, uint16/uint32; 0 is background |
| `instance_to_class` | Mapping instance ID -> class ID |
| `unoccluded_areas` | Optional per-instance pixel counts |
| `metadata` | Renderer name/version, camera parameters, timings, seed |

Keep a compatibility property for `instance_mask` during migration so the current exporter and tests do not break. The existing PNG exporter can continue writing 16-bit masks, but it should explicitly reject IDs above 65535 rather than silently truncate them.

All backends must return the same image orientation, RGB channel order, coordinate convention, depth units, invalid-depth rule and instance-ID meaning. Validate this at the backend boundary.

### 4.4 Backend lifecycle and registry

The backend contract should have explicit lifecycle methods:

- `initialize(config, assets)`
- `render(scene) -> RenderFrame` or `render_batch(scenes)`
- `close()`

A registry maps a configuration name to a backend class. The pipeline asks the registry for a backend; it does not import each concrete backend.

Capabilities should be explicit (RGB, depth, integer segmentation, normals, PBR, physics, batching, headless). If a requested output is unsupported, fail clearly or apply a documented fallback. Do not silently switch from GPU to CPU without recording it in frame metadata and logs.

## 5. Configuration proposal

Keep global render settings separate from engine-specific settings:

```yaml
runtime:
  renderer: moderngl
  device: gpu
  num_images: 100
  resolution:
    width: 1280
    height: 720

camera:
  model: calibrated
  intrinsics:
    fx: 1083.69
    fy: 1048.12
    cx: 640.0       # Replace with measured calibration value
    cy: 360.0       # Replace with measured calibration value

renderers:
  software:
    supersample_factor: 1
  pyrender:
    platform: egl
  moderngl:
    context_backend: egl
    require_gl_version: 330
    enable_depth: true
    enable_instance_ids: true
  blenderproc:
    cycles_samples: 64
    use_denoiser: true
```

The `cx` and `cy` values above are illustrative only. Use the actual camera calibration values. Keep existing YAML keys working through a deprecation period; do not force all users to rewrite configs in one change.

Recommended CLI after migration:

```bash
syngen --config configs/pipeline.yaml --set runtime.renderer=moderngl
syngen --config configs/pipeline.yaml --set runtime.renderer=software
syngen --config configs/pipeline.yaml --set runtime.renderer=blenderproc
```

## 6. What adding ModernGL should look like

Adding a new renderer should require only:
1. Implement `rendering/backends/moderngl/backend.py` against the common backend contract.
2. Implement its adapter from SceneIR to GPU buffers, textures, materials and draw calls.
3. Add shaders and GPU resource lifecycle code under `moderngl/`.
4. Register the backend and add a validated `renderers.moderngl` config schema.
5. Add backend contract tests and a small hardware smoke test.

It should not require changes to:
- `placement/layout.py`
- `environments/`
- `annotations/exporters.py`
- `postprocess/`
- The main pipeline's control flow

For ModernGL specifically:
- Use a standalone EGL context on Jetson; verify `GL_VENDOR` and `GL_RENDERER` at startup.
- Use a normal colour attachment for RGB, a depth attachment for metric depth conversion, and an integer attachment (e.g. R32UI) for exact instance IDs.
- Render instance IDs in a dedicated segmentation pass or MRT output; do not encode IDs into display RGB.
- Keep GPU buffers, textures and shader programs cached per mesh/material and release them in `close()`.
- Convert the OpenGL depth buffer to camera-space metres using the configured near/far planes. Do not treat the nonlinear depth-buffer value as metric depth.
- Implement the calibrated projection matrix once and test it against known 3D-to-2D projections.

## 7. Migration plan (small, reversible steps)

| Phase | Change | Acceptance test |
|---|---|---|
| 0 | Keep current code intact; document contracts | Existing behaviour remains unchanged |
| 1 | Extract `RenderFrame`, camera and scene data contracts | Current lightweight and BlenderProc outputs pass contract validation |
| 2 | Extract software rasterizer from `lightweight.py` | Existing software tests and output comparison pass |
| 3 | Extract PyRender backend from `lightweight.py` | EGL/OSMesa selection and segmentation tests pass |
| 4 | Add registry; keep old backend names as aliases | Existing YAML configs still load |
| 5 | Add ModernGL backend independently | EGL hardware test, RGB/depth/ID tests pass |
| 6 | Add renderer parity tests and benchmarks | Same ScenePlan yields aligned masks and comparable camera projection |
| 7 | Remove compatibility wrapper only after a deprecation period | CLI/docs/config migration complete |

Do not rewrite BlenderProc in the first pass. It is a distinct photorealistic worker and can implement the same contract while retaining its subprocess boundary.

## 8. Test strategy

### Backend contract tests (run for every backend where supported)
- Output shape and dtype checks
- RGB channel order and image orientation
- Background and instance ID semantics
- Depth is camera-space metres and invalid pixels follow the documented rule
- Same input seed and ScenePlan produce deterministic geometry/labels
- Correct handling of objects crossing image borders and near plane
- Occlusion: front object wins depth and instance ID
- Multiple mesh primitives and multiple materials
- Empty scenes and missing optional outputs
- Resource cleanup and repeated render batches

### Cross-renderer parity tests
Use one fixed ScenePlan and a simple known scene (plane + box + occluder). Compare projected keypoints, bounding boxes, visible instance IDs and depth tolerances. Do not demand pixel-identical RGB between Cycles and rasterizers; compare geometric outputs separately from photorealistic appearance.

### Jetson benchmark
Record renderer/device/driver, resolution, triangle count, draw calls, warm-up count, median/P95 frame time, FPS, CPU/GPU utilization, memory, and separate timings for RGB, depth and segmentation. Benchmark the actual Syngen shelf scene after the synthetic triangle smoke test.

## 9. Next backend migration steps

The next steps are to add full texture-aware USD material authoring, make calibrated camera intrinsics a first-class scene contract, validate OpenUSD compilation on a supported ARM64 build, and migrate each backend to emit `PassResult` natively. Preserve the current batch interface until benchmarks show a replacement is safe.

## 10. Implemented in this branch

- The original software rasterizer now lives in `backends/software/rasterizer.py`.
- PyRender scene creation and framebuffer work now live in `backends/pyrender/backend.py`.
- `backends/scene.py` compiles the shared `ScenePlan` into drawable primitives for the lightweight and ModernGL implementations.
- `LightweightBackend` remains the compatibility facade for the existing `lightweight` runtime setting.
- `backends/registry.py` centralizes backend construction.
- `backends/moderngl/backend.py` adds an EGL/OpenGL 3.3 renderer with RGB, depth, and RGBA32UI integer instance-ID attachments. It reuses the GL context and framebuffer across frames, performs a separate integer-ID output in the same geometry pass, and converts the depth buffer to metric camera-space depth for AO/contact-shadow post-processing.
- The ModernGL backend currently uses the existing centered-FOV camera contract. Calibrated intrinsics/distortion and GPU mesh/texture caching remain follow-up work. It also cannot yet provide pre-occlusion instance areas, so `unoccluded_areas` remains `None` for this backend.
- The existing annotation writer still exports uint16 instance masks; ModernGL rejects IDs above 65535 instead of silently truncating them.

Select the renderer with `runtime.backend: moderngl` and install the optional dependencies with `pip install -e '.[moderngl]'`. Set `runtime.moderngl.require_hardware: true` to reject software GL implementations.


## 11. Accepted architecture decisions

The following decision is accepted and should guide the subsequent design and implementation work:

- [ADR 0001: Immutable USD snapshots for render jobs](decisions/0001-immutable-usd-snapshots.md) — render jobs consume immutable USD scene revisions; snapshots can be reused across render jobs, and referenced assets are pinned by immutable identity.
- [SynGen USD Scene Profile 1.0](usd-scene-profile.md) — initial stage invariants, supported semantic scope, snapshot manifest, and runtime access rules.

The two-part architecture and core render/pass interfaces are now represented in code. Remaining work is to complete texture-aware USD authoring, calibrated camera support, runtime capability probing, external plugin packaging, and migration of individual backend implementations.

### Snapshot implementation status

`syngen.scene_snapshot.SnapshotManager` now provides the first implementation slice: USD profile checks, dependency enumeration, content hashing, deterministic snapshot IDs, manifest persistence/loading, and dependency verification. The USD compiler and render-job contract now exist, but the standard dataset pipeline still uses the legacy `ScenePlan` path; switching the default pipeline to immutable USD snapshots remains a separate migration. OpenUSD is an optional platform dependency and the real-stage integration test is skipped when `pxr` is unavailable.


## 12. Implemented migration slice (2026-12-20)

The repository now contains two logical application boundaries:

- `scene_generator/`: `SceneGenerator` delegates deterministic planning to the
  existing placement domain and returns a `SceneArtifact`. `usd_compiler.py`
  compiles the current normalized drawable representation into a USD stage.
- `render_engine/`: render-pass and render-job contracts, engine capability
  descriptors, a descriptor registry, a plugin-factory registry, pass assembly
  validation, and a compatibility adapter for existing `RenderBackend` classes.

`pipeline.py` now calls `SceneGenerator`, selects an engine through the capability registry, and routes batched outputs through `RenderJob`, `PassResult` and pass assembly. `RenderFrame` has optional metric-depth and metadata fields so backends can add outputs without breaking existing exporters.

### Deliberate limitations

1. Existing backends remain under `syngen/backends/`; moving them now would
   create broad import churn without changing their renderer behavior.
2. The legacy adapter exposes only passes actually returned by a backend.
   ModernGL provides metric depth; other legacy backends do not currently
   expose depth through `RenderFrame`.
3. USD compilation currently expands normalized meshes and procedural room
   geometry. It rejects texture-bearing primitives rather than silently
   dropping textures. Full texture authoring, complete calibrated camera
   metadata and physics/animation authoring remain outstanding.
4. The USD compiler and dependency resolver require OpenUSD (`pxr`). It was not
   installed on the target `e-con` Python environment during this migration;
   its real-stage integration test remains skipped there.
5. The pass assembler enforces snapshot/scene/camera/dimension identity, but
   existing renderers do not yet produce `PassResult` directly. The compatibility
   adapter derives a deterministic scene fingerprint and marks legacy output as
   non-USD snapshot data.
6. Plugin registration is explicit and in-process. Python entry-point discovery,
   third-party packaging, worker isolation and remote render workers are deferred.
7. ARM64 declarations describe code-level support candidates, not a guarantee
   that every optional native dependency or GPU driver is available on Jetson.
   Runtime capability probing is still required.

### Validation performed

- Render Engine contract tests: 8 passed.
- Scene snapshot tests: 8 passed, 1 skipped because OpenUSD is unavailable.
- Python bytecode compilation and `git diff --check` passed.
- The full pipeline suite was not run in the system Python because Pydantic is
  absent from that interpreter. Use the project environment with the declared
  dependencies before merging.


## Calibrated camera intrinsics and plugin discovery

`CameraPose` accepts optional pinhole intrinsics (`fx`, `fy`, `cx`, `cy`) and
its calibration resolution (`calibration_width`, `calibration_height`). When
provided, these values take precedence over randomized FOV and are scaled
independently in X/Y to the requested render resolution. Partial calibration
is rejected. The software rasterizer, ModernGL, PyRender, Eevee and BlenderProc camera
paths consume the scaled intrinsic matrix and have been exercised on the Orin
target. Eevee and BlenderProc calibrated-camera integration tests pass.
Scene metadata records both the source calibration and effective per-frame
intrinsics. Mitsuba rejects anisotropic intrinsics rather than silently
producing inconsistent masks.

A pipeline may provide calibration at the top level:

```yaml
camera_calibration:
  fx: 1083.69
  fy: 1048.12
  cx: 640.0
  cy: 360.0
  width: 1280
  height: 720
```

Replace these illustrative values with the calibration for the actual camera.
Mitsuba's perspective sensor uses one focal scale and normalized
principal-point offsets; independent `fx` and `fy` cannot both be represented
exactly. The adapter rejects anisotropic calibration (more than 0.1% mismatch)
instead of silently emitting geometrically inconsistent masks. Blender's calibrated path uses sensor/pixel-aspect
settings. Lens distortion is not modeled by the current renderers; the matrix
describes an ideal pinhole camera. If distortion-aware training data is required, apply
an explicitly configured image-space distortion stage and transform masks with
the identical remap.

Third-party renderer distributions can register an entry point in the
`syngen.renderers` group. Its target must be a plugin instance or a zero-arg
factory returning an object with `descriptor` and `create_adapter(config)`.
Call `RenderPluginRegistry.discover()` to load installed plugins. Environment
fixture packages can register callable builders in the
`syngen.environment_fixtures` entry-point group; call
`discover_environment_fixtures()` before generating scenes that use them.
Scene-generator strategies can use the `syngen.scene_generators` entry-point
group and `SceneGeneratorRegistry.discover()`.

USD compilation now writes UV primvars and external PNG base-color textures
for textured primitives. The glTF-to-USD path authors base-colour, normal,
metallic-roughness, occlusion, emissive and alpha texture networks, preserves
alpha mode/cutoff and double-sided state, and authors UV primvars. Texture files
are content-addressed beside the USD layer and are included by OpenUSD
dependency enumeration when snapshots are created. The compiler rejects
missing UVs and invalid texture arrays rather than silently dropping texture
data.


### Eevee instance-mask fallback

The default Eevee configuration uses the ModernGL integer-mask renderer. The
Blender 3.0.1 ARM64 build did not produce a usable material AOV/IndexOB output
for the initial implementation. The opt-in `eevee_reference` mode therefore
renders one binary emission reference pass per visible instance using the same
Eevee camera and geometry. With calibrated off-centre intrinsics and camera roll, its per-instance mask
passed the Orin calibrated-camera integration regression against ModernGL.
`eevee_aov` remains a backward-compatible
alias for this reference mode; it is not a single-pass shader AOV. This path is
correct but costs approximately one extra render per instance, so use
`runtime.eevee.mask_backend: moderngl` for bulk generation.


## 8. Current snapshot-first pipeline and plugin contract

1. `SceneGenerator` produces a deterministic `SceneArtifact` and a compatibility `ScenePlan`.
2. `USDSceneCompiler` writes a file-backed USD stage, with content-addressed shared textures.
3. `SnapshotManager` creates and verifies a `SceneSnapshot` manifest before rendering.
4. The pipeline creates a `RenderJob` whose `scene` includes the verified snapshot.
5. `RenderPluginRegistry.discover()` loads third-party plugins from the `syngen.renderers` Python entry-point group. A native adapter receives the full `RenderJob` and can open `job.scene.snapshot.usd_path`.
6. If no native plugin is installed for a built-in renderer, `LegacyBackendPlugin` creates the explicit ScenePlan compatibility adapter.

A native plugin must declare supported passes, platforms, architectures and devices. Its `render(job)` returns one `PassResult` per requested pass, all tagged with the same snapshot, scene and camera fingerprints. Optional `render_batch_jobs(jobs)` can preserve batching. The pipeline closes the adapter after the batch.

### Remaining native-renderer migration

The plugin discovery and snapshot-carrying job contract are implemented and tested. The built-in ModernGL, PyRender, Mitsuba, Eevee and BlenderProc implementations have not all been rewritten to consume USD natively. They still derive renderer-native geometry from `ScenePlan` through the compatibility bridge. This is the remaining portion of the native-renderer migration, not a completed task.
