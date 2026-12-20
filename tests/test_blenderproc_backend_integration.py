"""Optional real BlenderProc/Cycles smoke test for the ARM64 compatibility runtime."""
import os
import unittest
import importlib.util
from pathlib import Path

import numpy as np

from syngen.backends.blenderproc_backend import BlenderProcBackend
from syngen.backends.moderngl import ModernGLBackend
from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.config.loader import load_pipeline_config
from syngen.environments.lighting import SceneLighting
from syngen.environments.shelf_builder import ShelfSceneGeometry
from syngen.placement.layout import CameraPose, PlacedObject, ScenePlan, plan_scene

ROOT = Path(__file__).resolve().parents[1]
BLENDERPROC = os.environ.get("SYNGEN_BLENDERPROC_EXECUTABLE")


@unittest.skipUnless(BLENDERPROC and Path(BLENDERPROC).is_file(),
                     "Set SYNGEN_BLENDERPROC_EXECUTABLE to the BlenderProc wrapper")
class TestBlenderProcBackendIntegration(unittest.TestCase):
    def test_cycles_rgb_and_per_instance_emission_mask(self):
        cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
            "runtime.backend=blenderproc", f"runtime.blenderproc.blender_executable={BLENDERPROC}",
            "runtime.blenderproc.cycles_samples=2", "runtime.blenderproc.use_denoiser=false",
            "runtime.device=cpu", "runtime.resolution.width=320", "runtime.resolution.height=240",
        ])
        plan = ScenePlan(
            frame_index=0, split="test", seed=45, environment_name="bproc_integration",
            shelf=ShelfSceneGeometry("empty", [], [], 1.0, 1.0, 0.5),
            lighting=SceneLighting(5000.0, (0.8, 0.8, 0.8), 0.2, []),
            objects=[PlacedObject(
                instance_id=7, class_id=1, name="cycles_test_box", is_target=True,
                model_path=None, procedural_size=(0.2, 0.12, 0.28),
                procedural_color_rgb=(0.8, 0.1, 0.1), position=(0.0, 0.0, 0.6),
            )],
            camera=CameraPose((0.0, 2.0, 1.0), (0.0, 0.0, 0.25), 60.0, 0.0),
        )
        backend = BlenderProcBackend(cfg, {}, {})
        try:
            frame = next(backend.render_batch([plan]))
            self.assertEqual(frame.rgb.shape, (240, 320, 3))
            self.assertEqual(frame.instance_mask.shape, (240, 320))
            self.assertEqual(frame.instance_mask.dtype, np.uint16)
            self.assertIn(7, np.unique(frame.instance_mask))
            self.assertGreater(int(np.count_nonzero(frame.instance_mask == 7)), 100)
        finally:
            close = getattr(backend, "close", None)
            if callable(close):
                close()

    @unittest.skipUnless(importlib.util.find_spec("moderngl"), "ModernGL is not installed")
    def test_repeated_gltf_instances_align_with_moderngl_masks(self):
        cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
            "runtime.backend=blenderproc", f"runtime.blenderproc.blender_executable={BLENDERPROC}",
            "runtime.blenderproc.cycles_samples=2", "runtime.blenderproc.use_denoiser=false",
            "runtime.device=cpu", "runtime.resolution.width=320", "runtime.resolution.height=240",
            "camera_calibration={fx: 260.0, fy: 255.0, cx: 159.0, cy: 119.0, width: 320, height: 240}",
            "runtime.moderngl.require_hardware=true",
        ])
        modern_cfg = cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else cfg.copy(deep=True)
        modern_cfg.runtime.backend = "moderngl"
        targets = {
            model.name: load_gltf_mesh(model.path, model.name, model.up_axis,
                                       model.scale, model.target_height_m)
            for model in cfg.models.target_models
        }
        distractors = {
            model.name: load_gltf_mesh(model.path, model.name, model.up_axis,
                                       model.scale, model.target_height_m)
            for model in cfg.models.distractors.custom_models
        }
        plans = [
            plan_scene(index, "test", 1337 + index, cfg, cfg.environments[0].preset,
                       targets, distractors)
            for index in range(3)
        ]
        bproc = BlenderProcBackend(cfg, targets, distractors)
        try:
            try:
                modern = ModernGLBackend(modern_cfg, targets, distractors)
            except Exception as exc:
                self.skipTest(f"ModernGL hardware context is unavailable: {exc}")
            try:
                bproc_frames = list(bproc.render_batch(plans))
                modern_frames = list(modern.render_batch(plans))
                scene_ious = []
                for plan, bproc_frame, modern_frame in zip(plans, bproc_frames, modern_frames):
                    ious = []
                    for obj in plan.objects:
                        if not obj.is_target:
                            continue
                        left = bproc_frame.instance_mask == obj.instance_id
                        right = modern_frame.instance_mask == obj.instance_id
                        union = int(np.count_nonzero(left | right))
                        iou = float(np.count_nonzero(left & right)) / max(union, 1)
                        ious.append(iou)
                        self.assertGreater(int(left.sum()), 0,
                                           f"BlenderProc missed instance {obj.instance_id}")
                    self.assertTrue(ious)
                    scene_ious.append(float(np.mean(ious)))
                self.assertEqual(len(scene_ious), len(plans))
                self.assertGreaterEqual(float(np.mean(scene_ious)), 0.85)
                self.assertGreaterEqual(float(np.min(scene_ious)), 0.75)
            finally:
                close = getattr(modern, "close", None)
                if callable(close):
                    close()
        finally:
            close = getattr(bproc, "close", None)
            if callable(close):
                close()


if __name__ == "__main__":
    unittest.main()
