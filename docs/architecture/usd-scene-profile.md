# SynGen USD Scene Profile 1.0

Status: initial implementation contract. This profile is deliberately narrower than all of OpenUSD; renderer support is negotiated separately.

## Canonical representation

- OpenUSD is the canonical scene representation and interchange contract.
- USD files may be authored as USDA or USDC. The profile does not require a particular encoding.
- A render job consumes a `SceneSnapshot`, never a mutable working stage.
- Lightweight in-memory objects are permitted as temporary derived data, but they are not a competing persistent scene format.

## Stage requirements

- The stage must have a valid `defaultPrim`.
- `upAxis` must be `Z` for the current SynGen profile.
- `metersPerUnit` must be `1.0` (metres).
- All referenced layers, geometry, textures, and other render-affecting assets must resolve.
- Anonymous root layers are not snapshot inputs. Save the stage to a file before snapshot creation.
- Prim paths and object identity assignments must remain stable for the lifetime of a snapshot.

## Renderer-neutral scene content

The shared profile covers stage hierarchy, transforms, mesh geometry, camera definitions, lights, material descriptions, asset references, and SynGen object/instance identity metadata. A renderer may support only a subset. Unsupported required features must be reported during capability negotiation; adapters must not silently discard them.

Renderer-specific controls (for example Cycles sample count, Eevee shadow settings, or ModernGL context options) belong to render-job/plugin configuration, not the canonical scene.

## Snapshot manifest

The initial `SceneSnapshot` implementation records:

- Root USD layer URI and SHA-256.
- USD profile version and snapshot format version.
- Resolved dependency URIs, SHA-256 hashes, sizes, and dependency kind.
- Default prim, up axis, and metres-per-unit.
- Optional generation seed and JSON metadata.
- A deterministic snapshot ID derived from scene identity and pinned dependencies.

The manager stores manifests under `<snapshot-store>/<snapshot-id>/manifest.json`. It does not copy all referenced asset bytes. `verify()` must run before a render job starts and rejects changed or missing files.

## Immutability and storage caveat

The first implementation provides logical immutability through content hashes and verification. It does not provide a security boundary against a process that can modify the underlying files between verification and renderer access. A later content-addressed asset store or read-only snapshot mount can strengthen this guarantee. Renderers should verify immediately before opening the stage and should not write to source layers or assets.

## Runtime access

Adapters may open the USD stage lazily and build temporary engine-native data. Derived caches must be keyed by snapshot hash, asset hash, adapter/plugin version, and conversion settings. All pass providers in one render job must report the same snapshot hash and compatible camera/scene fingerprints.

## Python dependency

OpenUSD bindings are provided by the optional `usd` extra (`pip install -e '.[usd]'`). On platforms without a compatible `usd-core` wheel, install a platform-compatible OpenUSD build. Importing other SynGen functionality does not require importing `pxr`; snapshot operations fail with a clear dependency error when OpenUSD is unavailable.


## Textured materials and camera calibration

Textured mesh primitives author a vertex-interpolated `st` primvar and
`UsdUVTexture` networks for base colour, normal, metallic-roughness, occlusion
and emissive maps. glTF material factors are applied in linear light where
appropriate. Metallic and roughness use the glTF B/G channels; occlusion uses
R. Normal-map scale is applied before authoring. OPAQUE, MASK and BLEND alpha
modes are represented through opacity/threshold inputs and SynGen metadata.

Texture images are stored under the shared `scenes/_textures/` directory with
SHA-256 content-derived filenames. USD layers reference them with relative
paths, and `SnapshotManager` pins each resolved texture dependency. The current
profile supports `TEXCOORD_0` and glTF repeat, clamp and mirror wrap modes. It
does not yet support `KHR_texture_transform`, alternate UV sets, exact sampler
filtering parity, or lens-distortion models. Occlusion is retained as a custom
`UsdPreviewSurface` input because the core Preview Surface schema has no
standard ambient-occlusion input; a renderer must explicitly consume it.

Calibrated pinhole intrinsics are authored as USD camera focal length, aperture
and aperture offsets. Camera calibration is supplied at its native image
resolution and scaled consistently by each render backend. The Orin ModernGL
mask projection has passed an independent pinhole reprojection check with
non-centred principal point, unequal focal lengths and camera roll. Lens
distortion is not represented by USD camera projection in this profile.
