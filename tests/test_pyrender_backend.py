"""Optional PyRender EGL integration test on the target GPU."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from create_sample_box import create_sample_white_blue_box_glb

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.backends.lightweight import LightweightBackend
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene


@unittest.skipUnless(importlib.util.find_spec("pyrender") and importlib.util.find_spec("trimesh"),
                     "PyRender optional dependencies are not installed")
class TestPyRenderBackend(unittest.TestCase):
    def test_textured_scene_and_calibrated_camera_render_on_egl(self):
        with tempfile.TemporaryDirectory(prefix="syngen_pyrender_") as tmpdir:
            tmp = Path(tmpdir)
            asset = create_sample_white_blue_box_glb(tmp / "textured_box.glb")
            cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
                "runtime.backend=lightweight", "runtime.lightweight.engine=pyrender_egl",
                "runtime.resolution.width=320", "runtime.resolution.height=240",
                f"output_dir={tmp / 'dataset'}",
                "camera_calibration={fx: 280.0, fy: 275.0, cx: 159.0, cy: 119.0, width: 320, height: 240}",
            ])
            model = cfg.models.target_models[0]
            model.path = str(asset)
            model.target_height_m = 0.12
            loaded = load_gltf_mesh(asset, model.name, model.up_axis, model.scale, model.target_height_m)
            plan = plan_scene(0, "train", 5, cfg, cfg.environments[0].preset, {model.name: loaded}, {})
            backend = LightweightBackend(cfg, {model.name: loaded}, {})
            try:
                if backend._active_engine != "pyrender":
                    self.skipTest("PyRender EGL context could not initialize on this device")
                frame = next(backend.render_batch([plan]))
                self.assertEqual(frame.rgb.shape, (240, 320, 3))
                self.assertEqual(frame.instance_mask.shape, (240, 320))
                self.assertGreater(np.count_nonzero(frame.instance_mask), 0)
            finally:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()


if __name__ == "__main__":
    unittest.main()
