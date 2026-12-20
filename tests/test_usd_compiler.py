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

    def test_gltf_loader_reads_standard_pbr_maps_and_alpha_mode(self):
        import json, struct
        from io import BytesIO
        from PIL import Image
        import numpy as np
        with tempfile.TemporaryDirectory(prefix="syngen_gltf_pbr_load_") as tmpdir:
            asset = create_sample_white_blue_box_glb(Path(tmpdir) / "pbr.glb")
            blob = asset.read_bytes()
            json_len = struct.unpack_from("<I", blob, 12)[0]
            gltf = json.loads(blob[20:20 + json_len].decode("utf-8"))
            bin_header = 20 + json_len
            bin_len = struct.unpack_from("<I", blob, bin_header)[0]
            bin_blob = blob[bin_header + 8:bin_header + 8 + bin_len]
            image_view = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
            image_offset = int(image_view.get("byteOffset", 0))
            image_length = int(image_view["byteLength"])
            rgba = Image.open(BytesIO(bin_blob[image_offset:image_offset + image_length])).convert("RGBA")
            rgba.putalpha(Image.new("L", rgba.size, 128))
            rgba_buffer = BytesIO()
            rgba.save(rgba_buffer, format="PNG")
            rgba_bytes = rgba_buffer.getvalue()
            new_image_offset = (len(bin_blob) + 3) & ~3
            bin_blob = (bin_blob + b"\x00" * (new_image_offset - len(bin_blob))
                        + rgba_bytes)
            bin_blob += b"\x00" * ((-len(bin_blob)) % 4)
            image_view["byteOffset"] = new_image_offset
            image_view["byteLength"] = len(rgba_bytes)
            gltf["buffers"][0]["byteLength"] = len(bin_blob)
            pbr = gltf["materials"][0]["pbrMetallicRoughness"]
            pbr["baseColorFactor"] = [0.8, 0.9, 1.0, 0.65]
            pbr["metallicRoughnessTexture"] = {"index": 0}
            gltf["materials"][0].update({
                "normalTexture": {"index": 0, "scale": 0.7},
                "occlusionTexture": {"index": 0, "strength": 0.6},
                "emissiveTexture": {"index": 0},
                "emissiveFactor": [0.1, 0.2, 0.3],
                "alphaMode": "MASK", "alphaCutoff": 0.42, "doubleSided": True,
            })
            json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
            json_bytes += b" " * ((-len(json_bytes)) % 4)
            total = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
            rebuilt = (struct.pack("<4sII", b"glTF", 2, total)
                       + struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
                       + struct.pack("<I4s", len(bin_blob), b"BIN\x00") + bin_blob)
            asset.write_bytes(rebuilt)
            loaded = load_gltf_mesh(asset, "pbr_box", up_axis="Y", scale=1.0)
            textured = next(item for item in loaded.primitives if item.texture_rgb is not None)
            self.assertIsNotNone(textured.texture_alpha)
            self.assertAlmostEqual(float(np.mean(textured.texture_alpha)), 128.0, delta=1.0)
            self.assertIsNotNone(textured.normal_texture_rgb)
            self.assertIsNotNone(textured.metallic_roughness_texture_rgb)
            self.assertIsNotNone(textured.occlusion_texture_rgb)
            self.assertIsNotNone(textured.emissive_texture_rgb)
            self.assertEqual(textured.alpha_mode, "MASK")
            self.assertAlmostEqual(textured.alpha_cutoff, 0.42)
            self.assertAlmostEqual(textured.base_color_alpha, 0.65)
            self.assertAlmostEqual(textured.normal_texture_scale, 0.7)
            self.assertAlmostEqual(textured.occlusion_strength, 0.6)
            self.assertTrue(textured.double_sided)

    def test_usd_authors_complete_gltf_pbr_texture_network(self):
        import numpy as np
        from syngen.assets.gltf_loader import MeshPrimitive, LoadedMesh
        with tempfile.TemporaryDirectory(prefix="syngen_usd_pbr_") as tmpdir:
            tmp = Path(tmpdir)
            asset = create_sample_white_blue_box_glb(tmp / "textured_box.glb")
            cfg = load_pipeline_config(ROOT / "configs" / "pipeline.yaml", overrides=[
                "runtime.num_images=1", f"output_dir={tmp / 'dataset'}"])
            model = cfg.models.target_models[0]
            model.path = str(asset)
            loaded = load_gltf_mesh(asset, model.name, model.up_axis, model.scale, 0.12)
            prim = next(item for item in loaded.primitives
                        if item.texture_rgb is not None and item.uvs is not None)
            h, w = prim.texture_rgb.shape[:2]
            prim.texture_alpha = np.full((h, w), 220, dtype=np.uint8)
            prim.normal_texture_rgb = np.full((h, w, 3), [128, 128, 255], dtype=np.uint8)
            prim.metallic_roughness_texture_rgb = np.full((h, w, 3), [0, 128, 192], dtype=np.uint8)
            prim.occlusion_texture_rgb = np.full((h, w, 3), [180, 180, 180], dtype=np.uint8)
            prim.emissive_texture_rgb = np.full((h, w, 3), [64, 32, 16], dtype=np.uint8)
            prim.emissive_factor = (0.2, 0.4, 0.6)
            prim.alpha_mode = "MASK"
            prim.alpha_cutoff = 0.35
            prim.base_color_alpha = 0.8
            plan = plan_scene(0, "train", 29, cfg, cfg.environments[0].preset,
                              {model.name: loaded}, {})
            usd_path = tmp / "pbr.usda"
            compile_scene_plan(plan, {model.name: loaded}, {}, usd_path)
            stage = Usd.Stage.Open(str(usd_path))
            shaders = [UsdShade.Shader(p) for p in stage.Traverse()
                       if p.IsA(UsdShade.Shader)]
            by_name = {shader.GetPrim().GetName(): shader for shader in shaders}
            preview = next(shader for shader in shaders
                           if str(shader.GetIdAttr().Get()) == "UsdPreviewSurface"
                           and shader.GetInput("diffuseColor").GetConnectedSource())
            self.assertTrue(preview.GetInput("diffuseColor").GetConnectedSource())
            self.assertTrue(preview.GetInput("roughness").GetConnectedSource())
            self.assertTrue(preview.GetInput("metallic").GetConnectedSource())
            self.assertTrue(preview.GetInput("normal").GetConnectedSource())
            self.assertTrue(preview.GetInput("emissiveColor").GetConnectedSource())
            self.assertTrue(preview.GetInput("opacity").GetConnectedSource())
            self.assertEqual(str(preview.GetPrim().GetAttribute("syngen:alphaMode").Get()), "MASK")
            self.assertTrue(preview.GetPrim().GetAttribute("inputs:occlusion").IsValid())
            self.assertTrue((tmp / "pbr.textures").is_dir())
            snapshot = SnapshotManager(tmp / "snapshots").create(usd_path, random_seed=29)
            self.assertGreaterEqual(len([d for d in snapshot.dependencies if d.kind == "asset"]), 5)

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
