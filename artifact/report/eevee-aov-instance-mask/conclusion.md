# Conclusion

**Keep ModernGL as the default instance-mask backend. Ship Eevee AOV as an opt-in experimental backend only.**

On the 30 existing preset/camera combinations at 1280×720 and 64 Eevee samples, the existing pipeline averaged **1,325.26 ms** (1,274.16 ms RGB + 51.09 ms ModernGL mask). The Eevee AOV path averaged **1,499.15 ms**, which is **173.89 ms / 13.12% slower**.

AOV preserved the RGB image exactly in all 30 scenes. Its mean all-pixel mask agreement was 99.99097%, but the more relevant foreground IoU was 90.43% and mean per-instance IoU was 69.66%. The visible instance-ID sets differed in 3/30 scenes (scenes 18, 24, and 26). All recorded pixel mismatches were within a one-pixel-expanded instance boundary band in the original comparison.

This is not evidence that AOV is inherently slower on every system: the benchmark used one run per method in separate Blender batches, with no alternating repetitions or thermal/clock normalization. It is sufficient to reject AOV as the default for this tested configuration. AOV remains useful as an optional research/debug path because it produces the RGB and mask in the same Eevee render and avoids the separate ModernGL mask invocation.

The production option is implemented as `runtime.eevee.mask_backend: eevee_aov`; the default remains `moderngl`. Do not use AOV as a ground-truth mask source where exact boundary or per-instance agreement is required until further validation improves its fidelity.
