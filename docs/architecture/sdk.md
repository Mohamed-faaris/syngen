# SynGen SDK architecture

SynGen is a modular synthetic-data generation SDK. Its components can be used
independently or coordinated by the optional SynGen manager.

## Public components

- **Scene API** (syngen.scene.SceneAPI): scene generation and scene-generator plugins.
- **Rendering API** (syngen.rendering.RenderingAPI): Cycles (through BlenderProc),
  Eevee, ModernGL, Mitsuba, and lightweight rendering backends plus renderer plugins.
- **Ground Truth API** (syngen.ground_truth.GroundTruthAPI): instance validation, annotation derivation and conversion of rendered frames into canonical 6D records.
- **Export API** (syngen.exporters.ExportAPI): independent COCO, YOLO, custom 6D and BOP exporters.

Each API is importable without constructing SynGen. The SDK manager adds
configuration, component registration, dependency injection, orchestration and
ownership-aware lifecycle management; it does not contain rendering or
annotation algorithms.

## Manager construction and configuration

    from syngen import SynGen
    sdk = SynGen()

No default YAML file is required. Built-in defaults are loaded automatically.
A custom YAML file or mapping is merged over those defaults, and runtime
overrides are applied last:

    sdk = SynGen(
        config="configs/syngen.yaml",
        overrides={"rendering": {"backend": "moderngl"}},
    )

The expected SDK configuration sections are coordinate_system, rendering,
ground_truth, export, and plugins. Missing optional keys retain their
built-in values. A path explicitly supplied by the caller must exist and
contain a YAML mapping.

## Dependency injection

    sdk = SynGen(
        scene=my_scene_api,
        renderer=my_renderer,
        ground_truth=my_ground_truth_api,
        exporters=[MyExporter()],
    )

Injected instances are caller-owned. The manager closes only components it
created. Components can also be registered after construction:

    sdk.exporters.register(MyExporter())

Exporter entry points can be installed under the syngen.exporters group.
Renderer plugins use syngen.renderers; scene generators use
syngen.scene_generators. Discovery can be disabled with
SynGen(discover_plugins=False).

## Direct component workflow

The same components can be called without the manager. The manager simply
creates their default facades and exposes them together:

    from syngen import SynGen, DatasetBundle
    from syngen.config.loader import load_pipeline_config

    sdk = SynGen()
    pipeline_config = load_pipeline_config("configs/pipeline.yaml")
    # Load target/distractor meshes with syngen.scene.load_gltf_mesh.
    scene_artifact = sdk.scene.generate(
        frame_index=0, split="train", seed=42,
        cfg=pipeline_config, env_preset=pipeline_config.environments[0].preset,
        loaded_targets=loaded_targets, loaded_distractors=loaded_distractors,
    )
    backend = sdk.rendering.create_backend(
        pipeline_config, loaded_targets, loaded_distractors
    )
    rendered = next(backend.render_batch([scene_artifact.plan]))
    frame = sdk.ground_truth.from_render_frame(rendered)
    dataset = DatasetBundle(
        name="my_dataset", frames=[frame],
        models={1: "models/obj_000001.ply"},
    )
    sdk.export(dataset, formats=["benchmark_6d"], output="output")

The four component facades can also be instantiated and used independently.
For BOP, the supplied model meshes must be PLY in millimetres, and the
DatasetFrame must contain metric depth plus both full and visible object masks.
The lightweight software renderer provides unoccluded per-instance masks;
select runtime.lightweight.engine: software when generating BOP-ready masks
through that backend. PyRender, BlenderProc/Cycles, ModernGL, and external
renderers must supply equivalent full masks when available. BOP validation
intentionally rejects visible-only masks.

## Exporters and data contract

Exporters consume DatasetBundle, a renderer-neutral collection of
DatasetFrame and ObjectAnnotation records. They can be called directly:

    from syngen.exporters import BOPExporter
    BOPExporter().export(dataset, "output/bop")

Or selected through the manager:

    sdk.export(
        dataset,
        formats=["coco", "yolo", "benchmark_6d", "bop"],
        output="output",
    )

The built-in registry contains four independent exporters:

| Exporter | Output |
|---|---|
| coco | COCO instance segmentation JSON and RGB images |
| yolo | YOLO instance-segmentation labels and data.yaml |
| benchmark_6d | SynGen robotics-oriented 6D annotations |
| bop | BOP-compatible pose benchmark files |

DatasetFrame stores RGB as uint8 RGB, depth as metres, and all camera and
object poses in the canonical base_link frame. In the current synthetic scene
generator, base_link is the scene root coordinate system (identity with the
generated scene coordinates); no robot joint chain is implied. Quaternions use
xyzw order.
Object object_id identifies an instance in a frame; model_id identifies the
reusable object model/class across frames.

### Custom 6D format

The custom exporter writes per-frame annotations with camera and object poses
in base_link, camera intrinsics/distortion, object dimensions in the
object-local frame, 2D/3D boxes, keypoints in base_link, visibility, symmetry
in the object-local frame, and mask references. Depth is written as uint16
millimetres.

### BOP exporter

The BOP exporter converts canonical poses only during serialization:

    T_camera_object = inverse(T_base_camera) @ T_base_object

BOP cam_R_m2c and cam_t_m2c are object-to-camera transforms; the source
DatasetBundle remains unchanged. Depth is written as uint16 millimetres with
depth_scale = 1.0. Reference model meshes must be PLY files in millimetres,
with the same object-local origin/orientation as the pose annotations. A full
object mask and a visible mask are both required: mask must not be substituted
with a visible-only mask for occluded objects. The exporter rejects incomplete
BOP inputs rather than silently writing incorrect benchmark ground truth.

The BOP diameter value uses ObjectAnnotation.metadata["diameter_m"] when
provided; otherwise it falls back to the object bounding-box diagonal. Supply
the measured mesh diameter for benchmark-grade model metadata. Symmetry axes
are object-local and dimensionless; symmetry offsets in the custom data
contract are metres and are converted to millimetres for BOP.

## Existing generation pipeline

The existing SynGenClient and CLI pipeline remain supported. The manager's
generate(config_path=...) delegates to that legacy generation service; the SDK
manager does not invent a scene-generation request when no pipeline
configuration is supplied. This keeps the reusable SDK components independent
from a particular generation job.
