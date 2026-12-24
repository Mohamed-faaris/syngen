# SynGen generation boundary

## Responsibility

SynGen is a modular synthetic-data generation SDK. Its Scene, Rendering,
Ground Truth, and Export APIs are independently usable; the optional SynGen
manager coordinates them through configuration, dependency injection,
component registration, and lifecycle management. The legacy generation
service continues to accept a generation request and return a generated
dataset with validated annotations and provenance. It does not train models, evaluate model predictions, analyze model failures, or decide what data should be generated next. Those responsibilities belong to the calling ecosystem.

## Public programmatic interface

`syngen.SynGenClient` is the stable in-process Python entry point. It accepts a configuration path and configuration overrides and returns `GenerationResult(output_dir, summary)`. External applications should depend on this interface rather than importing pipeline, renderer, or exporter internals.

The current transport is in-process. `GenerationRequest` and `GenerationResult` are transport-neutral contracts, allowing a future HTTP/RPC transport without changing generation semantics. A network service is not required for current use.

## Internal stages

1. Dataset specification: class IDs, image dimensions, annotation rules, output formats and seed.
2. Scenario generation: environment, object instances, transforms, camera and lighting intent.
3. Scene generation: compile scenario intent to a deterministic ScenePlan compatibility representation and a verified, immutable USD SceneSnapshot (the default persistent scene artifact).
4. Rendering: pass the snapshot through RenderJob and produce RGB, integer instance-ID and optional depth passes. Built-in engines still use a compatibility adapter; external native plugins can consume USD directly.
5. Ground truth: decode exact IDs and derive visible masks, boxes, areas and visibility.
6. Quality: reject malformed passes or inconsistent instance registries; record warnings for unusual but valid samples.
7. Export: write COCO, YOLO instance-segmentation labels, instance masks and previews.

## Instance identity contract

- Instance ID 0 is background.
- Every annotated object instance has a unique positive ID within a scene.
- Multiple instances may share a class ID.
- The instance-ID pass uses an integer dtype; canonical processing uses uint32.
- Visible IDs must exist in the scene's instance-to-class registry.
- Annotation geometry is derived from visible pixels, not the object's unoccluded mesh extent.
- PNG masks are written as uint16 while IDs fit; uint32 NPY masks preserve exact IDs above 65535.

## Export behavior

- COCO defaults to exact uncompressed RLE instance masks, preserving holes, disconnected components and pixel boundaries. Optional polygon mode is available for vector-only consumers.
- YOLO output is instance-segmentation polygon format, not detection bounding-box format. The standard YOLO row is a single polygon ring; SynGen currently uses the largest visible external contour for each instance.
- Internal ground truth remains renderer-independent. Export formats are adapters.

## Migration compatibility

The existing PipelineConfig remains supported. `dataset_spec_from_pipeline_config` provides a normalized DatasetSpec view while legacy environment presets and ScenePlan placement continue to operate. USD snapshots are the default scene artifact; `scene_plan_compat` is an explicit escape hatch for systems without OpenUSD. Built-in renderers still use the Render Engine ScenePlan compatibility adapter. That adapter should be removed only after engine-native USD readers have equivalent coverage and tests.


### COCO segmentation encoding

COCO annotations default to uncompressed column-major RLE. This preserves the
exact generated instance mask, including holes and thin structures, without
requiring pycocotools during generation. Set `annotations.coco.segmentation_mode:
polygon` only when a downstream consumer explicitly requires polygon contours;
polygon simplification can change the reconstructed mask boundary. YOLO
segmentation labels remain polygon-based as required by that format.
