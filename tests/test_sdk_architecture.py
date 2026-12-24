from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from syngen import SynGen
from syngen.exporters import (
    BaseExporter, BOPExporter, COCOExporter, Benchmark6DExporter,
    CameraAnnotation, DatasetBundle, DatasetFrame, ObjectAnnotation, YOLOExporter,
)
from syngen.ground_truth.api import quaternion_xyzw_to_matrix, matrix_to_quaternion_xyzw


def sample_bundle(tmp: Path, *, full_mask=True):
    ply = tmp / "obj_000003.ply"
    ply.write_text(
        "ply\\nformat ascii 1.0\\nelement vertex 4\\nproperty float x\\nproperty float y\\nproperty float z\\n"
        "element face 0\\nproperty list uchar int vertex_indices\\nend_header\\n"
        "0 0 0\\n100 0 0\\n0 100 0\\n0 0 100\\n",
        encoding="utf-8",
    )
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    rgb[:, :, 1] = 127
    visible = np.zeros((8, 10), dtype=np.uint8)
    visible[2:6, 3:7] = 1
    mask = np.zeros((8, 10), dtype=np.uint8)
    mask[1:7, 2:8] = 1
    obj = ObjectAnnotation(
        object_id=17, model_id=3, class_id=3, name="test_object",
        position=[1.0, 0.0, 0.5], orientation_xyzw=[0, 0, 0, 1],
        dimensions=[0.1, 0.2, 0.3], bbox_3d_min=[0.95, -0.1, 0.5],
        bbox_3d_max=[1.05, 0.1, 0.8], bbox_2d=[2, 1, 6, 6],
        mask=mask if full_mask else None, visible_mask=visible,
        visibility=visible.sum()/mask.sum(), model_path=str(ply),
        symmetry={"type": "continuous", "axis": [0, 0, 1], "offset": [0.01, 0.0, 0.0]},
    )
    camera = CameraAnnotation(
        frame_id="camera_optical_frame", position=[0, 0, 0],
        orientation_xyzw=[0.0, 0.0, 0.7071067811865476, 0.7071067811865476],
        intrinsics={"fx": 500.0, "fy": 510.0, "cx": 5.0, "cy": 4.0},
    )
    depth = np.full((8, 10), 1.25, dtype=np.float32)
    depth[1, 2] = 0.0  # invalid depth inside the full object mask
    frame = DatasetFrame(
        image_id=5, split="test", rgb=rgb, depth_m=depth,
        camera=camera, objects=[obj],
    )
    return DatasetBundle("test_bundle", [frame], models={3: str(ply)})


class TestSDKManager(unittest.TestCase):
    def test_defaults_custom_merge_and_runtime_precedence(self):
        sdk = SynGen(
            config={"rendering": {"backend": "cycles"}, "custom": {"enabled": True}},
            overrides={"rendering": {"backend": "moderngl"}},
            discover_plugins=False,
        )
        self.assertEqual(sdk.config["rendering"]["backend"], "moderngl")
        self.assertEqual(sdk.config["coordinate_system"]["reference_frame"], "base_link")
        self.assertTrue(sdk.config["custom"]["enabled"])
        self.assertEqual(set(sdk.exporters.names()), {"coco", "yolo", "benchmark_6d", "bop"})
        sdk.close()


    def test_default_constructor_discovers_and_exposes_components(self):
        sdk = SynGen()
        self.assertEqual(sdk.components.names(), ("export", "ground_truth", "rendering", "scene"))
        self.assertIn("bop", sdk.exporters)
        self.assertIn("moderngl", sdk.rendering.available_backends())
        self.assertIn("cycles", sdk.rendering.available_backends())
        sdk.close()

    def test_custom_yaml_merges_with_built_in_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "sdk.yaml"
            config.write_text("rendering:\n  backend: cycles\nexport:\n  formats: [bop]\n", encoding="utf-8")
            sdk = SynGen(config=config, discover_plugins=False)
            self.assertEqual(sdk.config["rendering"]["backend"], "cycles")
            self.assertEqual(sdk.config["export"]["formats"], ["bop"])
            self.assertEqual(sdk.config["coordinate_system"]["reference_frame"], "base_link")
            sdk.close()


    def test_injected_empty_exporter_registry_is_preserved(self):
        from syngen.exporters import ExporterRegistry
        registry = ExporterRegistry()
        sdk = SynGen(exporters=registry, discover_plugins=False)
        self.assertIs(sdk.exporters, registry)
        self.assertIs(sdk.export_api.registry, registry)
        self.assertEqual(sdk.exporters.names(), ())
        sdk.close()

    def test_single_exporter_injection(self):
        class SingleExporter(BaseExporter):
            name = "single"
            def export(self, data, output):
                return {"output": str(output)}
        exporter = SingleExporter()
        sdk = SynGen(exporters=exporter, include_builtin_exporters=False, discover_plugins=False)
        self.assertEqual(sdk.exporters.names(), ("single",))
        self.assertIs(sdk.exporters["single"], exporter)
        sdk.close()


    def test_sdk_rejects_unsupported_coordinate_conventions(self):
        with self.assertRaisesRegex(ValueError, "reference_frame"):
            SynGen(config={"coordinate_system": {"reference_frame": "world"}},
                   discover_plugins=False)

    def test_injected_components_are_not_closed_by_manager(self):
        class Component:
            def __init__(self): self.closed = False
            def close(self): self.closed = True
        scene, renderer, ground_truth = Component(), Component(), Component()
        sdk = SynGen(scene=scene, renderer=renderer, ground_truth=ground_truth,
                     discover_plugins=False)
        self.assertIs(sdk.scene, scene)
        self.assertIs(sdk.ground_truth, ground_truth)
        sdk.close()
        self.assertFalse(scene.closed)
        self.assertFalse(renderer.closed)
        self.assertFalse(ground_truth.closed)

    def test_custom_exporter_can_be_registered_and_used(self):
        class MarkerExporter(BaseExporter):
            name = "marker"
            def export(self, data, output):
                path = Path(output)
                path.mkdir(parents=True, exist_ok=True)
                (path / "ok.txt").write_text("ok")
                return {"output": str(path)}
        with tempfile.TemporaryDirectory() as directory:
            sdk = SynGen(discover_plugins=False)
            sdk.exporters.register(MarkerExporter())
            result = sdk.export(sample_bundle(Path(directory)), formats=["marker"], output=directory)
            self.assertTrue((Path(directory) / "marker" / "ok.txt").is_file())
            self.assertIn("marker", result)
            sdk.close()

    def test_custom_exporters_generate_independent_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            data = sample_bundle(Path(directory))
            for exporter in (COCOExporter(), YOLOExporter(), Benchmark6DExporter()):
                output = Path(directory) / exporter.name
                result = exporter.export(data, output)
                self.assertEqual(result["output"], str(output))
            self.assertTrue((Path(directory) / "coco/annotations/instances_test.json").is_file())
            self.assertTrue((Path(directory) / "yolo/data.yaml").is_file())
            annotation = json.loads((Path(directory) / "benchmark_6d/test/annotations/000005.json").read_text())
            self.assertEqual(annotation["coordinate_system"]["reference_frame"], "base_link")
            self.assertEqual(annotation["objects"][0]["pose"]["position"], [1.0, 0.0, 0.5])

    def test_bop_export_converts_base_pose_to_camera_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            data = sample_bundle(Path(directory))
            output = Path(directory) / "bop"
            BOPExporter().export(data, output)
            scene = output / "test/000000"
            gt = json.loads((scene / "scene_gt.json").read_text())["000005"][0]
            self.assertEqual(gt["obj_id"], 3)
            self.assertAlmostEqual(gt["cam_t_m2c"][0], 0.0, places=5)
            self.assertAlmostEqual(gt["cam_t_m2c"][1], -1000.0, places=5)
            self.assertAlmostEqual(gt["cam_t_m2c"][2], 500.0)
            camera = json.loads((scene / "scene_camera.json").read_text())["000005"]
            self.assertEqual(camera["depth_scale"], 1.0)
            depth = np.asarray(Image.open(scene / "depth/000005.png"))
            self.assertEqual(int(depth[0, 0]), 1250)
            self.assertTrue((scene / "mask/000005_000000.png").is_file())
            self.assertTrue((scene / "mask_visib/000005_000000.png").is_file())
            info = json.loads((scene / "scene_gt_info.json").read_text())["000005"][0]
            self.assertEqual(info["px_count_all"], 36)
            self.assertEqual(info["px_count_valid"], 35)
            self.assertTrue((output / "models/obj_000003.ply").is_file())
            models_info = json.loads((output / "models/models_info.json").read_text())
            self.assertEqual(models_info["3"]["symmetries_continuous"][0]["offset"], [10.0, 0.0, 0.0])


    def test_multi_export_validates_all_formats_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            data = sample_bundle(Path(directory), full_mask=False)
            sdk = SynGen(discover_plugins=False)
            with self.assertRaisesRegex(ValueError, "full mask"):
                sdk.export(data, formats=["coco", "bop"], output=Path(directory) / "out")
            self.assertFalse((Path(directory) / "out" / "coco").exists())
            sdk.close()

    def test_bop_refuses_visible_mask_as_full_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            data = sample_bundle(Path(directory), full_mask=False)
            with self.assertRaisesRegex(ValueError, "full mask"):
                BOPExporter().validate(data)


    def test_scene_api_records_exact_model_origin_in_scene_frame(self):
        from syngen.assets import load_gltf_mesh
        from syngen.config.loader import load_pipeline_config
        from syngen.scene import SceneAPI
        repo = Path(__file__).resolve().parents[1]
        cfg = load_pipeline_config(repo / "configs" / "pipeline.yaml")
        cfg.runtime.resolution.width = 128
        cfg.runtime.resolution.height = 128
        cfg.runtime.lightweight.engine = "software"
        cfg.runtime.lightweight.supersample_factor = 1
        targets = {
            item.name: load_gltf_mesh(item.path, item.name, item.up_axis, item.scale, item.target_height_m)
            for item in cfg.models.target_models
        }
        distractors = {
            item.name: load_gltf_mesh(item.path, item.name, item.up_axis, item.scale, item.target_height_m)
            for item in cfg.models.distractors.custom_models
        }
        artifact = SceneAPI().generate(
            frame_index=0, split="train", seed=123, cfg=cfg,
            env_preset=cfg.environments[0].preset,
            loaded_targets=targets, loaded_distractors=distractors,
        )
        targets_in_scene = [obj for obj in artifact.plan.objects if obj.is_target]
        self.assertTrue(targets_in_scene)
        for obj in targets_in_scene:
            self.assertIsNotNone(obj.pose_position)
            mesh = targets[obj.name]
            vertices = np.concatenate([primitive.vertices for primitive in mesh.primitives], axis=0).astype(float)
            from syngen.ground_truth.api import euler_xyz_matrix
            rotated = vertices @ euler_xyz_matrix(obj.roll_rad, obj.pitch_rad, obj.yaw_rad).T
            low, high = rotated.min(axis=0), rotated.max(axis=0)
            expected = np.asarray(obj.position) - np.array([
                0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]), low[2]
            ])
            np.testing.assert_allclose(obj.pose_position, expected, atol=1e-7)

        from syngen.ground_truth.api import GroundTruthAPI
        from syngen.rendering import RenderingAPI
        backend = RenderingAPI().create_backend(cfg, targets, distractors)
        rendered = next(backend.render_batch([artifact.plan]))
        self.assertIsNotNone(rendered.depth_m)
        self.assertTrue(rendered.unoccluded_masks)
        frame_data = GroundTruthAPI().from_render_frame(rendered)
        self.assertTrue(frame_data.objects)
        self.assertTrue(all(obj.mask is not None for obj in frame_data.objects))
        self.assertTrue(all(len(obj.position) == 3 and len(obj.orientation_xyzw) == 4
                            for obj in frame_data.objects))

    def test_quaternion_matrix_round_trip(self):
        angle = np.pi / 2
        matrix = np.array([[np.cos(angle), -np.sin(angle), 0],
                           [np.sin(angle), np.cos(angle), 0],
                           [0, 0, 1]], dtype=float)
        quaternion = matrix_to_quaternion_xyzw(matrix)
        np.testing.assert_allclose(quaternion_xyzw_to_matrix(quaternion), matrix, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
