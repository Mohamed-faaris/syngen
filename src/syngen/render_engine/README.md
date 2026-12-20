# Render Engine boundary

Render Engine owns renderer selection, engine configuration, capability checks,
adapter lifecycle and render-pass assembly. Scene Generator does not import
renderer APIs.

## Current migration state

- `contracts.py` defines engine descriptors, capabilities, render jobs and pass outputs.
- `registry.py` provides a small explicit registry; third-party entry-point discovery
  is deferred until external plugins exist.
- `legacy_adapter.py` describes existing renderers without rewriting their implementations.
- `assembly.py` rejects outputs produced from different snapshots, scene/camera
  fingerprints or image dimensions.
- Existing `syngen.backends.*` modules remain compatibility implementations. They
  are not yet all adapted to `RenderJob` and do not yet emit `PassResult`.

## Plugin boundary

A renderer plugin owns packaging, version, optional dependencies, lifecycle and
capability declaration. Its adapter translates a `SceneArtifact` into the engine's
native scene representation and maps output into `PassResult`. Scene Generator
plugins are separate and may provide environment, asset-source, placement,
randomization or camera strategies.

Use one renderer by default. Compose passes only when each pass carries matching
snapshot, scene, camera and dimension fingerprints. Renderer-native caches are
keyed by snapshot and adapter versions.

Capabilities must name supported OS, CPU architecture and device class. An engine
that does not declare `aarch64` is not considered Orin-compatible. OptiX/CUDA
availability must be probed at runtime, not inferred from an NVIDIA GPU.
