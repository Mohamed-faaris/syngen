"""Independent pinhole reprojection check against a real Orin GPU mask render."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

from syngen.backends.moderngl import ModernGLBackend
from syngen.config.loader import load_pipeline_config
from syngen.environments.lighting import SceneLighting
from syngen.environments.shelf_builder import ShelfSceneGeometry
from syngen.placement.layout import CameraPose, PlacedObject, ScenePlan

ROOT = Path(__file__).resolve().parents[1]


def project_pinhole(points, camera, width, height):
    """Independent world-to-pixel pinhole projection (not SynGen's camera code)."""
    origin = np.asarray(camera.position, dtype=np.float64)
    forward = np.asarray(camera.look_at, dtype=np.float64) - origin
    forward /= np.linalg.norm(forward)
    world_up = np.asarray([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-8:
        right = np.asarray([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    roll = np.deg2rad(camera.roll_deg)
    right, up = right * np.cos(roll) + up * np.sin(roll), -right * np.sin(roll) + up * np.cos(roll)
    rel = np.asarray(points, dtype=np.float64) - origin[None, :]
    z = rel @ forward
    x = rel @ right
    y = rel @ up
    sx, sy = width / camera.calibration_width, height / camera.calibration_height
    fx, fy = camera.fx * sx, camera.fy * sy
    cx, cy = camera.cx * sx, camera.cy * sy
    uv = np.column_stack((fx * x / z + cx, cy - fy * y / z))
    return uv, z


@unittest.skipUnless(importlib.util.find_spec("moderngl"), "ModernGL is not installed")
class TestCameraProjectionIntegration(unittest.TestCase):
    def test_orin_gpu_mask_matches_independent_calibrated_pinhole_projection(self):
        width, height = 640, 480
        camera = CameraPose(
            position=(0.0, 2.0, 1.0), look_at=(0.0, 0.0, 0.25),
            fov_deg=60.0, roll_deg=3.5,
            fx=542.0, fy=526.0, cx=317.0, cy=237.0,
            calibration_width=640, calibration_height=480,
        )
        size = (0.20, 0.12, 0.28)
        base = np.asarray([0.12, 0.0, 0.0], dtype=np.float64)
        corners = np.asarray([
            base + [sx * size[0] / 2, sy * size[1] / 2, sz * size[2]]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)
        ])
        expected_uv, depth = project_pinhole(corners, camera, width, height)
        self.assertTrue(np.all(depth > 0))
        expected = np.array([
            expected_uv[:, 0].min(), expected_uv[:, 1].min(),
            expected_uv[:, 0].max(), expected_uv[:, 1].max(),
        ])

        cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
            "runtime.backend=moderngl", f"runtime.resolution.width={width}",
            f"runtime.resolution.height={height}", "runtime.moderngl.require_hardware=true",
            "runtime.lightweight.supersample_factor=1",
        ])
        plan = ScenePlan(
            frame_index=0, split="test", seed=101, environment_name="camera_projection_test",
            shelf=ShelfSceneGeometry("empty", [], [], 1.0, 1.0, 0.5),
            lighting=SceneLighting(5000.0, (0.8, 0.8, 0.8), 0.2, []),
            objects=[PlacedObject(
                instance_id=1, class_id=0, name="calibration_box", is_target=True,
                model_path=None, procedural_size=size, procedural_color_rgb=(0.8, 0.1, 0.1),
                position=tuple(base),
            )],
            camera=camera,
        )
        backend = ModernGLBackend(cfg, {}, {})
        try:
            frame = next(backend.render_batch([plan]))
            ys, xs = np.where(frame.instance_mask == 1)
            self.assertGreater(len(xs), 100)
            actual = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)
            # Pixel-edge rasterization differs by up to a few pixels at the
            # far silhouette edge; centre alignment is the primary calibration check.
            actual_center = (actual[:2] + actual[2:]) * 0.5
            expected_center = (expected[:2] + expected[2:]) * 0.5
            self.assertLessEqual(float(np.abs(actual_center - expected_center).max()), 3.0,
                                 "GPU mask centre {} differs from independent pinhole centre {}".format(
                                     actual_center, expected_center))
            self.assertLessEqual(float(np.abs((actual[2:] - actual[:2]) -
                                              (expected[2:] - expected[:2])).max()), 5.0)
        finally:
            close = getattr(backend, "close", None)
            if callable(close):
                close()


if __name__ == "__main__":
    unittest.main()
