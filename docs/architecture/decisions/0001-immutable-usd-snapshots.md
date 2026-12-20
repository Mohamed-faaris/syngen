# ADR 0001: Immutable USD snapshots for render jobs

- Status: Accepted
- Date: 2026-12-20
- Scope: Scene Generator, shared asset system, Render Engine

## Context

SynGen is moving toward a USD-canonical scene contract and composable rendering. Multiple providers may render different passes from the same scene. If the USD stage or referenced assets change while those providers execute, outputs can describe different scene revisions and produce invalid annotations or benchmarks.

A USD file alone is not a complete immutable input when it references mutable external assets.

## Decision

A render job consumes an immutable `SceneSnapshot`, not a mutable working USD stage.

One snapshot may be reused by multiple render jobs, cameras, resolutions, engine selections, and pass graphs, provided the scene content remains unchanged. Render settings are job inputs and do not create a new scene snapshot unless they alter scene content.

The snapshot is a logical immutable revision. It does not require copying every asset into a new directory for every job.

## Snapshot contents

A snapshot identifies:

- A root USD layer or stage entry point.
- The SynGen USD profile/schema version.
- A content hash for the scene revision.
- A manifest of all resolved asset dependencies, each pinned by content hash and version.
- Stable prim paths and object/instance identity mappings.
- Camera identifiers and scene-level camera definitions.
- Generation seed and provenance metadata.
- Snapshot creation metadata.

The manifest must include all external dependencies that can affect rendered output, including geometry, textures, material resources, and referenced USD layers. Unresolved or mutable dependencies must fail snapshot validation.

## Lifecycle

1. Scene Generator authors a mutable working USD stage.
2. Snapshot creation validates the stage against the SynGen USD profile.
3. The asset system resolves dependencies and pins immutable asset versions/content hashes.
4. Snapshot creation computes and records a stable identity and writes the snapshot manifest.
5. Render Engine accepts the snapshot identity and reads the same revision for every requested pass.
6. A scene edit creates a new snapshot revision; it never mutates an existing snapshot.
7. Snapshot retention and garbage collection are handled by the snapshot/asset store, respecting active job references.

## Runtime access

- USD remains the canonical scene representation.
- Adapters may access USD lazily and may create temporary in-memory structures or GPU buffers.
- Runtime caches are derived artifacts, not canonical scene data.
- Cache keys must include the snapshot hash, dependency hash, adapter/plugin version, and relevant conversion settings.
- Adapters must not write to snapshot layers or mutate canonical assets.
- Worker-backed renderers receive the same snapshot identity and manifest as in-process renderers.

## Pass consistency

Every pass result must identify the snapshot hash and include a camera/scene compatibility fingerprint, output dimensions, coordinate conventions, and object-ID mapping version.

The pass assembler rejects outputs whose snapshot identity or required compatibility metadata disagree. It must not silently combine passes from different scene revisions.

## Asset ownership

The shared asset system owns canonical source assets, metadata, versions, and content hashes. Renderer plugins own only disposable derived caches such as converted meshes, shader data, or GPU buffers.

Snapshot manifests pin assets by immutable identity. Physical asset bytes may be shared across many snapshots using content-addressed storage; per-job asset duplication is not required.

## Non-goals

- Requiring every render pass to execute in the same operating-system process.
- Copying all asset bytes for every snapshot.
- Freezing render-job settings into the scene snapshot.
- Introducing a second competing in-memory scene format.
- Requiring all USD features or shader networks to be supported by every renderer.

## Consequences

### Benefits

- Reproducible renders and benchmarks.
- Consistent RGB, depth, and segmentation passes.
- Safe reuse of one scene across many render jobs.
- Explicit asset provenance and cache invalidation.
- Easier diagnosis of dataset inconsistencies.

### Costs

- Snapshot and dependency validation.
- Asset versioning and content-hash management.
- Snapshot retention and garbage collection.
- More metadata in render results and benchmark records.

## Initial implementation boundary

This ADR establishes the contract and lifecycle. It does not prescribe a specific storage backend, USD serialization format, hashing implementation, or distributed snapshot service. Those choices should be made after validating the current asset layout and runtime constraints.
