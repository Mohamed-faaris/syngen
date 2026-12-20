"""Real OpenUSD compiler integration tests for textured meshes and calibration."""
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from pxr import Sdf, Usd, UsdShade, UsdGeom
except ImportError:
    raise unittest.SkipTest("OpenUSD Python bindings are not installed")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from create_sample_box import create_sample_white_blue_box_glb

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import plan_scene
from syngen.scene_generator.usd_compiler import compile_scene_plan
from syngen.scene_snapshot import SnapshotManager


class TestUSDCompiler(unittest.TestCase):
    def test_textured_scene_compiles_and_snapshot_pins_texture(self):
        with tempfile.TemporaryDirectory(prefix="syngen_usd_") as tmpdir:
            tmp = Path(tmpdir)
            asset = create_sample_white_blue_box_glb(tmp / "textured_box.glb")
            cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
                "runtime.num_images=1", "runtime.resolution.width=640",
                "runtime.resolution.height=480", f"output_dir={tmp / 'dataset'}",
            ])
            model = cfg.models.target_models[0]
            model.path = str(asset)
            model.target_height_m = 0.12
            loaded = load_gltf_mesh(asset, model.name, model.up_axis, model.scale, model.target_height_m)
            self.assertTrue(any(p.texture_rgb is not None and p.uvs is not None for p in loaded.primitives))
            plan = plan_scene(0, "train", 23, cfg, cfg.environments[0].preset,
                              {model.name: loaded}, {})
            plan.camera.fx, plan.camera.fy = 520.0, 515.0
            plan.camera.cx, plan.camera.cy = 318.0, 239.0
            plan.camera.calibration_width, plan.camera.calibration_height = 640, 480

            usd_path = tmp / "scene.usda"
            compile_scene_plan(plan, {model.name: loaded}, {}, usd_path)
            stage = Usd.Stage.Open(str(usd_path))
            self.assertIsNotNone(stage)
            self.assertEqual(str(UsdGeom.GetStageUpAxis(stage)), "Z")
            meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
            self.assertTrue(meshes)
            textured_meshes = [m for m in meshes if m.GetPrim().GetAttribute("primvars:st").IsValid()]
            self.assertTrue(textured_meshes)
            materials = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
            self.assertTrue(materials)
            texture_shaders = [UsdShade.Shader(p) for p in stage.Traverse()
                               if p.IsA(UsdShade.Shader)
                               and str(UsdShade.Shader(p).GetIdAttr().Get()) == "UsdUVTexture"]
            self.assertTrue(texture_shaders)
            self.assertTrue(texture_shaders[0].GetInput("file").Get().path)
            preview_shaders = [UsdShade.Shader(p) for p in stage.Traverse()
                               if p.IsA(UsdShade.Shader)
                               and str(UsdShade.Shader(p).GetIdAttr().Get()) == "UsdPreviewSurface"]
            self.assertTrue(preview_shaders)
            self.assertTrue(any(shader.GetInput("diffuseColor").GetConnectedSource()
                                for shader in preview_shaders))
            texture_files = list((tmp / "scene.textures").glob("*.png"))
            self.assertTrue(texture_files)
            camera = UsdGeom.Camera.Get(stage, "/SynGen/Camera")
            self.assertAlmostEqual(float(camera.GetFocalLengthAttr().Get()), 36.0 * 520.0 / 640.0, places=4)
            self.assertAlmostEqual(float(camera.GetHorizontalApertureOffsetAttr().Get()),
                                   (318.0 - 320.0) * 36.0 / 640.0, places=4)

            manager = SnapshotManager(tmp / "snapshots")
            snapshot = manager.create(usd_path, random_seed=23)
            manager.verify(snapshot)
            self.assertTrue(any(dep.uri.endswith(".png") for dep in snapshot.dependencies))

    def test_textured_primitive_without_uv_is_rejected(self):
        # This condition is enforced by the compiler before it authors a stage.
        from syngen.assets.gltf_loader import MeshPrimitive
        import numpy as np
        from syngen.backends.scene import _DrawableItem
        from syngen.placement.layout import CameraPose
        # Build a valid minimal plan from the project config, then replace the
        # target primitive with a deliberately malformed textured primitive.
        with tempfile.TemporaryDirectory(prefix="syngen_usd_bad_uv_") as tmpdir:
            tmp = Path(tmpdir)
            asset = create_sample_white_blue_box_glb(tmp / "box.glb")
            cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
                "runtime.num_images=1", f"output_dir={tmp / 'dataset'}"])
            model = cfg.models.target_models[0]
            model.path = str(asset)
            loaded = load_gltf_mesh(asset, model.name, model.up_axis, model.scale, 0.12)
            plan = plan_scene(0, "train", 2, cfg, cfg.environments[0].preset, {model.name: loaded}, {})
            primitive = loaded.primitives[0]
            primitive.uvs = None
            with self.assertRaisesRegex(RuntimeError, "must provide per-vertex UV"):
                compile_scene_plan(plan, {model.name: loaded}, {}, tmp / "bad.usda")


if __name__ == "__main__":
    unittest.main()
