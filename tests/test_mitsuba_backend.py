import importlib.util
import unittest
from pathlib import Path

import numpy as np

from syngen.backends.mitsuba import MitsubaBackend
from syngen.config.loader import load_pipeline_config
from syngen.environments.lighting import SceneLighting
from syngen.environments.shelf_builder import ShelfSceneGeometry
from syngen.placement.layout import CameraPose, PlacedObject, ScenePlan


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("mitsuba"), "Mitsuba optional dependency is not installed")
class TestMitsubaBackend(unittest.TestCase):

    def test_anisotropic_calibration_is_rejected(self):
        cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
            "runtime.backend=mitsuba", "runtime.mitsuba.variant=llvm_ad_rgb",
            "runtime.resolution.width=96", "runtime.resolution.height=72",
        ])
        from syngen.backends.mitsuba.backend import MitsubaBackend
        from syngen.placement.layout import CameraPose
        backend = MitsubaBackend(cfg, {}, {})
        try:
            camera = CameraPose((0, 2, 1), (0, 0, 0), 60, 0,
                                fx=80, fy=75, cx=48, cy=36,
                                calibration_width=96, calibration_height=72)
            plan = ScenePlan(0, "test", 1, "camera", ShelfSceneGeometry("empty", [], [], 1, 1, .5),
                             SceneLighting(5000, (.8, .8, .8), .1, []), camera=camera)
            with self.assertRaisesRegex(ValueError, "requires fx and fy to match"):
                backend._base_scene(plan, [], Path("/tmp"), mask=True)
        finally:
            backend.close()

    def test_llvm_path_render_and_instance_mask(self):
        cfg = load_pipeline_config(
            ROOT / "configs" / "pipeline.yaml",
            overrides=[
                "runtime.backend=mitsuba",
                "runtime.mitsuba.variant=llvm_ad_rgb",
                "runtime.mitsuba.sample_count=2",
                "runtime.mitsuba.max_depth=4",
                "runtime.resolution.width=96",
                "runtime.resolution.height=72",
            ],
        )
        plan = ScenePlan(
            frame_index=0,
            split="test",
            seed=7,
            environment_name="mitsuba_unit",
            shelf=ShelfSceneGeometry("empty", [], [], 1.0, 1.0, 0.5),
            lighting=SceneLighting(5000.0, (0.8, 0.8, 0.8), 0.12, []),
            objects=[
                PlacedObject(
                    instance_id=42,
                    class_id=3,
                    name="test_box",
                    is_target=True,
                    model_path=None,
                    procedural_size=(0.42, 0.32, 0.52),
                    procedural_color_rgb=(0.85, 0.18, 0.08),
                    position=(0.0, 0.0, 0.0),
                )
            ],
            camera=CameraPose(
                position=(0.0, 2.1, 0.85),
                look_at=(0.0, 0.0, 0.27),
                fov_deg=58.0,
                roll_deg=0.0,
                fx=72.0, fy=72.0, cx=49.0, cy=35.0,
                calibration_width=96, calibration_height=72,
            ),
        )
        backend = MitsubaBackend(cfg, {}, {})
        try:
            self.assertEqual(backend.variant, "llvm_ad_rgb")
            frame = next(backend.render_batch([plan]))
            self.assertEqual(frame.rgb.shape, (72, 96, 3))
            self.assertEqual(frame.rgb.dtype, np.uint8)
            self.assertGreater(float(frame.rgb.std()), 2.0)
            self.assertEqual(frame.instance_mask.shape, (72, 96))
            self.assertEqual(frame.instance_mask.dtype, np.uint16)
            self.assertIn(42, np.unique(frame.instance_mask))
            self.assertGreater(int(np.count_nonzero(frame.instance_mask == 42)), 30)
            self.assertEqual(frame.instance_to_class, {42: 3})
        finally:
            backend.close()


if __name__ == "__main__":
    unittest.main()
