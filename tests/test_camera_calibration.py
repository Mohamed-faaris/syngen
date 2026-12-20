"""Camera calibration contracts are resolution-aware and renderer-neutral."""
import unittest

from syngen.placement.layout import CameraPose
from syngen.config.loader import load_pipeline_config
from pathlib import Path


class TestCameraCalibration(unittest.TestCase):
    def test_fov_camera_keeps_centered_projection(self):
        camera = CameraPose((0, 0, 1), (0, 0, 0), 60.0, 0.0)
        fx, fy, cx, cy = camera.intrinsics(1280, 720)
        self.assertAlmostEqual(fx, fy)
        self.assertEqual((cx, cy), (640.0, 360.0))

    def test_calibrated_intrinsics_scale_to_render_resolution(self):
        camera = CameraPose(
            (0, 0, 1), (0, 0, 0), 60.0, 0.0,
            fx=1083.69, fy=1048.12, cx=638.5, cy=359.5,
            calibration_width=1280, calibration_height=720,
        )
        fx, fy, cx, cy = camera.intrinsics(640, 360)
        self.assertAlmostEqual(fx, 541.845)
        self.assertAlmostEqual(fy, 524.06)
        self.assertAlmostEqual(cx, 319.25)
        self.assertAlmostEqual(cy, 179.75)

    def test_partial_calibration_is_rejected(self):
        camera = CameraPose((0, 0, 1), (0, 0, 0), 60.0, 0.0, fx=800.0)
        with self.assertRaisesRegex(ValueError, "fx, fy, cx and cy"):
            camera.intrinsics(640, 480)


    def test_pipeline_config_accepts_calibration(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_pipeline_config(root / "configs" / "pipeline.yaml", overrides=[
            "camera_calibration={fx: 1083.69, fy: 1048.12, cx: 638.5, cy: 359.5, width: 1280, height: 720}"
        ])
        self.assertIsNotNone(cfg.camera_calibration)
        self.assertAlmostEqual(cfg.camera_calibration.fx, 1083.69)
        self.assertEqual(cfg.camera_calibration.width, 1280)
        from syngen.dataset.adapters import dataset_spec_from_pipeline_config
        spec = dataset_spec_from_pipeline_config(cfg)
        self.assertEqual(spec.camera_calibration["height"], 720)


    def test_pipeline_config_rejects_principal_point_outside_image(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaises(Exception):
            load_pipeline_config(root / "configs" / "pipeline.yaml", overrides=[
                "camera_calibration={fx: 800, fy: 800, cx: 900, cy: 240, width: 640, height: 480}"
            ])

    def test_calibration_requires_reference_resolution(self):
        camera = CameraPose((0, 0, 1), (0, 0, 0), 60.0, 0.0,
                            fx=800, fy=800, cx=320, cy=240)
        with self.assertRaisesRegex(ValueError, "calibration_width"):
            camera.intrinsics(640, 480)


if __name__ == "__main__":
    unittest.main()
