"""Optional real Blender/Eevee integration test on the target device."""
import unittest
import importlib.util
from pathlib import Path

import numpy as np

from syngen.backends.eevee_backend import EeveeBackend
from syngen.config.loader import load_pipeline_config
from syngen.environments.lighting import SceneLighting
from syngen.environments.shelf_builder import ShelfSceneGeometry
from syngen.placement.layout import CameraPose, PlacedObject, ScenePlan

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path.home() / ".cache/syngen-render-benchmark/blender/3.0/usr/bin/blender"


@unittest.skipUnless(BLENDER.is_file() and importlib.util.find_spec("moderngl"),
                     "Cached Blender or ModernGL hardware backend is not installed")
class TestEeveeBackendIntegration(unittest.TestCase):
    def test_eevee_rgb_with_moderngl_integer_masks(self):
        cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
            "runtime.backend=eevee", "runtime.resolution.width=320", "runtime.resolution.height=240",
            f"runtime.eevee.blender_executable={BLENDER}",
            "runtime.eevee.mask_backend=moderngl", "runtime.eevee.mask_require_hardware=true",
        ])
        plan = ScenePlan(
            frame_index=0, split="test", seed=42, environment_name="eevee_integration",
            shelf=ShelfSceneGeometry("empty", [], [], 1.0, 1.0, 0.5),
            lighting=SceneLighting(5000.0, (0.8, 0.8, 0.8), 0.2, []),
            objects=[PlacedObject(42, 1, "test_box", True, None,
                                  (0.4, 0.3, 0.5), (0.8, 0.2, 0.1), (0.0, 0.0, 0.0))],
            camera=CameraPose(
                (0.0, 2.0, 1.0), (0.0, 0.0, 0.25), 60.0, 0.0,
                fx=260.0, fy=255.0, cx=159.0, cy=119.0,
                calibration_width=320, calibration_height=240,
            ),
        )
        backend = EeveeBackend(cfg, {}, {})
        try:
            frame = next(backend.render_batch([plan]))
            self.assertEqual(frame.rgb.shape, (240, 320, 3))
            self.assertEqual(frame.instance_mask.shape, (240, 320))
            self.assertEqual(frame.instance_mask.dtype, np.uint16)
            self.assertIn(42, np.unique(frame.instance_mask))
        finally:
            close = getattr(backend, "close", None)
            if callable(close):
                close()


if __name__ == "__main__":
    unittest.main()
