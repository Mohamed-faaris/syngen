# Reproduction and usage procedure

## Use the optional AOV mask backend

The option is available only within the Eevee backend. The default remains ModernGL.

### YAML

```yaml
backend: "eevee"
eevee:
  mask_backend: "eevee_aov"
```

### CLI override

```bash
syngen \
  --config configs/pipeline.yaml \
  --set runtime.backend=eevee \
  --set runtime.eevee.mask_backend=eevee_aov
```

The supported config keys are `runtime.backend` and `runtime.eevee.mask_backend`.

### Return to the recommended default

```yaml
eevee:
  mask_backend: "moderngl"
```

## Reproduce the original 30-scene comparison

1. Use the same 30 ScenePlans and camera/preset definitions from `data/aov_manifest.json` and `data/baseline_manifest.json`.
2. Use Blender 3.0.1 ARM64 on the Jetson Orin test device, 1280×720, and 64 Eevee TAA samples.
3. Render the baseline RGB frames using the baseline manifest and the existing Eevee worker. Measure ModernGL mask rendering separately using the same ScenePlans and output resolution.
4. Render the AOV frames using `data/_eevee_aov_bpy_worker.py` and the AOV manifest. The AOV worker writes RGB PNG and float EXR AOV output.
5. Decode the EXR `R` channel to float32, round to the nearest integer, clamp to uint16, and compare against the ModernGL uint16 mask.
6. Compute all-pixel agreement, foreground IoU, per-instance IoU, visible ID-set equality, fractional raw-pixel ratio, and RGB MAE/max absolute difference.
7. Review both contact sheets and inspect the per-scene rows in `profiles/per_scene.csv`.

The exact manifests, original logs, and comparison scripts are in `data/`. The large raw per-pixel EXR/NPY intermediates are retained in the ignored `runs/eevee_aov_30_presets_20261220/` directory on the test device and are not copied into Git. The JSON and CSV preserve all per-scene metrics.

## Recommended follow-up benchmark discipline

For a stronger performance conclusion, run at least five alternating baseline/AOV rounds after warm-up, using the same ScenePlans and fresh output directories. Record per-round and per-scene medians, monitor Jetson temperature and clocks, and keep output encoding/I/O equivalent. Do not promote AOV to the default unless it improves both performance and mask-quality acceptance criteria.
