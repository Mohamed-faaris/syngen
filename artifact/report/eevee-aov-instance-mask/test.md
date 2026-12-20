# Tests and validation

## Automated checks

| Check | Result | Notes |
|---|---|---|
| Python compile check (`compileall`) | PASS | `src`, worker, and tests compiled without syntax errors. |
| New AOV config option test | PASS | `runtime.eevee.mask_backend=eevee_aov` loads and validates. |
| Eevee mask-alignment tests | PASS | Existing alignment test module passed. |
| Focused pytest command | **5 passed** | `tests/test_config.py` plus `tests/test_eevee_mask_alignment.py`; includes the new AOV option validation. |

## Full test suite

- Result: **14 passed, 1 failed**.
- The unrelated failure is `tests/test_pipeline_e2e.py::TestPipelineEndToEnd::test_lightweight_pipeline_generates_valid_annotations`: the test generated six images but zero annotations. The AOV-specific configuration and Eevee mask-alignment tests passed. This existing lightweight-pipeline failure was not changed as part of the AOV feature.

## Blender integration smoke test

- Ran the production `_eevee_bpy_worker.py` with `mask_backend=eevee_aov` on the first existing benchmark ScenePlan.
- Blender 3.0.1 completed the Eevee render and wrote `scene_01_aov_0001.exr`, RGB PNG, and uint16 AOV mask NPY.
- AOV mask shape: 720 × 1280; dtype: uint16; IDs: 0, 1, 2, 3, 4.
- Compared the generated mask against the stored ModernGL mask for the same scene: pixel agreement 99.99447%, foreground IoU 96.14243%, mean per-instance IoU 76.09027%.
- This confirms the optional code path executes and emits a usable `RenderFrame`-compatible mask. It is a one-scene integration smoke test, not a substitute for the 30-scene comparison.

## Existing benchmark validation

- 30 baseline RGB outputs, 30 AOV RGB outputs, 30 AOV EXRs, 30 AOV uint16 masks, and 30 ModernGL masks were validated in the original benchmark run.
- All 30 RGB outputs were pixel-identical.
- Visible instance-ID sets matched in 27/30 scenes.
- The complete per-scene numerical result set is committed in `data/benchmark_results_optimized.json` and `profiles/per_scene.csv`.
