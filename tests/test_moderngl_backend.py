"""Hardware-backed ModernGL contract tests."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from syngen.backends.moderngl import ModernGLBackend
from syngen.backends.scene import collect_drawables
from syngen.backends.software.rasterizer import _SoftwareRasterizer
from syngen.config.loader import load_pipeline_config
from syngen.environments.lighting import SceneLighting
from syngen.environments.shelf_builder import ShelfSceneGeometry
from syngen.placement.layout import CameraPose, PlacedObject, ScenePlan


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("moderngl"), "ModernGL optional dependency is not installed")
class TestModernGLBackend(unittest.TestCase):
    def test_rgb_and_integer_instance_ids(self) -> None:
        import moderngl

        try:
            context = moderngl.create_standalone_context(require=330, backend="egl")
            context.release()
        except Exception as exc:
            self.skipTest(f"EGL OpenGL 3.3 context unavailable: {exc}")

        cfg = load_pipeline_config(
            ROOT / "configs" / "pipeline.yaml",
            overrides=[
                "runtime.backend=moderngl",
                "runtime.resolution.width=320",
                "runtime.resolution.height=240",
                "runtime.moderngl.require_hardware=true",
            ],
        )
        plan = ScenePlan(
            frame_index=0,
            split="train",
            seed=1,
            environment_name="moderngl_test",
            shelf=ShelfSceneGeometry("empty", [], [], 1.0, 1.0, 0.5),
            lighting=SceneLighting(5000.0, (0.8, 0.8, 0.8), 0.8, []),
            objects=[
                PlacedObject(
                    instance_id=42,
                    class_id=1,
                    name="test_box",
                    is_target=True,
                    model_path=None,
                    procedural_size=(0.4, 0.4, 0.6),
                    procedural_color_rgb=(0.8, 0.2, 0.1),
                    position=(0.0, 0.0, 0.0),
                )
            ],
            camera=CameraPose(
                position=(0.0, 2.0, 0.8),
                look_at=(0.0, 0.0, 0.3),
                fov_deg=60.0,
                roll_deg=0.0,
            ),
        )

        backend = ModernGLBackend(cfg, {}, {})
        try:
            frame = next(backend.render_batch([plan]))
            self.assertEqual(frame.rgb.shape, (240, 320, 3))
            self.assertEqual(frame.rgb.dtype, np.uint8)
            self.assertEqual(frame.instance_mask.shape, (240, 320))
            self.assertEqual(frame.instance_mask.dtype, np.uint16)
            self.assertIn(42, np.unique(frame.instance_mask))
            gpu_mask = frame.instance_mask == 42
            self.assertGreater(np.count_nonzero(gpu_mask), 100)
            items = collect_drawables(plan, {}, {})
            _cpu_rgb, cpu_instance_mask, _areas = _SoftwareRasterizer().render(
                items, plan, 320, 240, 0.0, 0.0, 14
            )
            cpu_mask = cpu_instance_mask == 42
            intersection = np.count_nonzero(cpu_mask & gpu_mask)
            union = np.count_nonzero(cpu_mask | gpu_mask)
            self.assertGreater(intersection / max(union, 1), 0.99)
            self.assertNotIn("llvmpipe", str(backend.renderer_info["renderer"]).lower())
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
