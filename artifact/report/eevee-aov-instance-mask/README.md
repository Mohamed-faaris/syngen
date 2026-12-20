# Eevee AOV instance-mask evaluation

This report records the 30-scene comparison of Eevee Shader AOV instance IDs against the existing Eevee RGB + ModernGL integer-mask pipeline, and documents the optional `runtime.eevee.mask_backend=eevee_aov` implementation.

## Contents

- [Conclusion](conclusion.md)
- [Benchmark report](report.md)
- [Tests and validation](test.md)
- [Reproduction procedure](procedure.md)
- [Per-scene profile](profiles/per_scene.csv)
- `data/`: original per-scene JSON results, exact scene manifests, worker logs, and benchmark scripts.
- `aov_optimized_30_scene_contact_sheet.jpg`: AOV mask overlays for all 30 scenes.
- `aov_moderngl_disagreement_contact_sheet.jpg`: pixel-level disagreement visualization (red = AOV only, blue = ModernGL only, yellow = foreground ID disagreement).

Large raw EXR/NPY render intermediates remain in the ignored `runs/eevee_aov_30_presets_20261220/` directory on the test device. The committed JSON contains all 30 per-scene measurements and comparison metrics; the committed contact sheets preserve visual review evidence without adding hundreds of megabytes of generated frames to Git.
