# BlenderProc on Jetson Orin (ARM64)

## Tested runtime

The cached target-device distribution is Blender 3.0.1 (ARM64, bundled Python
3.10). BlenderProc 2.8 expects a newer Blender/Python runtime, while the
BlenderProc 2.3 runtime can be made compatible with the cached Python 3.10
layout. The supported setup is therefore isolated in
`scripts/setup_blenderproc_orin.sh` and `requirements-blenderproc-orin.txt`.

```bash
./scripts/setup_blenderproc_orin.sh
```

The script creates an isolated Python 3.10 environment and a BlenderProc
wrapper under `~/.local/bin/syngen-blenderproc`. Set the renderer executable in
SynGen to that wrapper:

```yaml
runtime:
  backend: blenderproc
  blenderproc:
    blender_executable: /home/<user>/.local/bin/syngen-blenderproc
```

The wrapper is also exposed as `SYNGEN_BLENDERPROC_EXECUTABLE` for the optional
integration test:

```bash
SYNGEN_BLENDERPROC_EXECUTABLE="$HOME/.local/bin/syngen-blenderproc" \
  python -m unittest tests.test_blenderproc_backend_integration -v
```

## Compatibility patches

The setup script applies narrowly scoped patches to the isolated BlenderProc
installation:

- Explicitly selects the BlenderProc Python 3.10 package path. The directory
  is named `3.1` because BlenderProc 2.3's setup code expects that layout; the
  executable remains the cached Blender 3.0.1 binary.
- Disables BlenderProc's old pinned default package set and installs a tested
  ARM64-compatible set in its custom package directory.
- Avoids importing the HDF5 writer dependency because SynGen uses BlenderProc's
  image-return path, not its HDF5 writer. This avoids the Blender distro's
  HDF5 1.10 ABI conflicting with newer pip h5py wheels.
- Handles the missing `np.bool` alias and missing background locale enum in
  the old Blender/glTF importer.
- Falls back to the Standard color transform when the distro build does not
  ship Filmic/AgX view settings.

The SynGen worker also handles BlenderProc API differences for cleanup and HDR
world-strength settings. The cached Blender 3.0.1 build returned an all-zero
`IndexOB` pass even with `pass_index` and `use_pass_object_index` set. SynGen
therefore renders one binary emission mask pass per visible instance through
the same Cycles camera and geometry, then combines those masks into uint16
instance IDs. This is slower than a working single-pass object-index output,
but it preserves the RGB/mask pixel alignment.

## Validation and limits

The stable wrapper was exercised through the full SynGen pipeline with USD
snapshots, RGB output, per-instance masks, annotation export and dataset
validation. A repeated-GLB, multi-scene integration test also compares the
BlenderProc masks with ModernGL masks.

The 10-scene Orin renderer benchmark measured mean per-instance mask IoU
**0.97783** and minimum **0.96536** against the software reference. This is
strong alignment, but small rasterization/importer differences remain. Keep
renderer provenance in dataset manifests and avoid mixing backends without
checking the intended training distribution.

The worker explicitly selects the camera frame returned by
`bproc.camera.add_camera_pose`. BlenderProc stores camera poses as animation
keyframes; direct `bpy.ops.render.render` calls must select the new frame or
later scenes can accidentally reuse the first camera pose.

Per-instance Cycles emission masks require one additional render per visible
instance. This is slower than a functioning single-pass object-index buffer,
but the cached Blender 3.0.1 ARM64 build returned an all-zero `IndexOB` pass.

This compatibility runtime is specific to the cached Blender 3.0.1 ARM64
build. Do not use its fake `3.1` package-layout directory with a different
Blender binary. For newer Blender installations, use the standard BlenderProc
installation flow instead.
