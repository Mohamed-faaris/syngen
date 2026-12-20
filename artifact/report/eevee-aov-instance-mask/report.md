# Eevee Shader AOV vs ModernGL — 30-scene report

## Objective

Evaluate whether Eevee Shader AOV can replace the existing ModernGL instance-mask pass for the existing SynGen environment/preset/camera combinations, while preserving RGB output and instance-ID quality.

## Test setup

| Item | Value |
|---|---|
| Device | NVIDIA Jetson Orin (integrated Tegra GPU) |
| OpenGL | 3.3.0 NVIDIA 540.4.0 |
| Blender | 3.0.1 (ARM64 bundled build) |
| Scenes | 30 existing ScenePlans; no new environment or shelf presets |
| Resolution | 1280 × 720 |
| Eevee TAA samples | 64 |
| AOV method | `Object Info.Object Index` → `ShaderNodeOutputAOV(Value)` → compositor OpenEXR |
| Existing method | Eevee RGB PNG + separate ModernGL R32UI mask render |
| Mask output | uint16, 0 background, positive integer instance ID |

The original manifests, worker logs, benchmark scripts, and full per-scene result JSON are included under `data/`.

## Performance

| Metric | Existing pipeline | Eevee AOV | Difference |
|---|---:|---:|---:|
| RGB / AOV render mean | 1,274.16 ms RGB | 1,499.15 ms combined | +224.99 ms vs RGB-only |
| Separate ModernGL mask mean | 51.09 ms | 0 ms | -51.09 ms |
| Total mean | **1,325.26 ms** | **1,499.15 ms** | **+173.89 ms (+13.12%)** |
| Total median | 1,327.57 ms | 1,516.78 ms | +189.21 ms |

AOV is slower in this run. AOV render time includes compositor EXR output and its data path; it is not a pure GPU shader cost measurement.

## Mask quality

| Metric | Result |
|---|---:|
| Mean all-pixel agreement | 99.99097% |
| Mean foreground IoU | 90.43466% |
| Mean per-instance IoU | 69.65783% |
| Visible ID-set match | 27 / 30 scenes |
| Mean fractional raw AOV pixels | 0.02626% |
| RGB pixel identity | 30 / 30 scenes; MAE = 0 and max absolute difference = 0 |

All 2,497 recorded mask mismatches were inside a one-pixel-expanded instance boundary band. This boundary localization is useful diagnostically, but does not make the AOV masks equivalent to ModernGL for annotation ground truth.

### Scenes with visible-ID-set differences

| Scene | Environment / preset / view | AOV IDs | ModernGL IDs | Foreground IoU | Mean instance IoU |
|---:|---|---|---|---:|---:|
| 18 | retail / cool_glass / right_elevated | 1, 2, 3, 4 | 1, 3, 4 | 92.44% | 66.40% |
| 24 | warehouse / heavy_duty_grey / right_elevated | 1, 2, 3 | 1, 2, 3, 4 | 95.71% | 50.49% |
| 26 | warehouse / graphite_safety_orange / left_oblique | 1, 2, 3 | 1, 2, 3, 4 | 90.95% | 54.68% |

## Interpretation and limitations

1. ModernGL remains the recommended default because it was faster in the measured configuration and had stronger per-instance mask fidelity.
2. AOV is now an opt-in alternative for experiments, diagnostics, and workflows that value a same-render RGB/AOV capture over exact mask boundaries.
3. The AOV output uses Blender's float EXR channel and rounds values to uint16. Antialiased boundary pixels can contain fractional IDs; rounding can move the edge by a pixel.
4. This benchmark is a single unpaired batch per method. It does not control for GPU clocks, thermal state, or I/O/cache effects. Run repeated alternating trials before making a universal performance claim.
5. Blender 3.0.1 was the tested version. Other Blender versions and GPUs require validation.

## Recommendation

Keep `mask_backend: moderngl` as the default. Select `mask_backend: eevee_aov` only when explicitly requested. Do not change the default based on this benchmark.
