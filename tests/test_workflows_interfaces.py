from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from syngen import CameraAnnotation, DatasetBundle, DatasetFrame, GenerationResult
from syngen_workflows import (
    export_dataset,
    generate_dataset,
    list_export_formats,
    validate_dataset,
)


def sample_bundle():
    camera = CameraAnnotation(
        frame_id="camera_optical_frame",
        position=[0.0, 0.0, 0.0],
        orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
        intrinsics={"fx": 500.0, "fy": 500.0, "cx": 4.0, "cy": 3.0},
    )
    frame = DatasetFrame(
        image_id=0,
        split="train",
        rgb=np.zeros((6, 8, 3), dtype=np.uint8),
        camera=camera,
        objects=[],
    )
    return DatasetBundle("workflow-test", [frame])


class FakeSDK:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.generated = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def generate(self, **kwargs):
        self.generated = kwargs
        return GenerationResult(output_dir="/tmp/generated", summary={"images": 3})


class TestWorkflowFunctions(unittest.TestCase):
    def test_generate_workflow_translates_common_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "pipeline.yaml"
            config.write_text("project: test\n", encoding="utf-8")
            created = []

            def make_sdk(**kwargs):
                instance = FakeSDK(**kwargs)
                created.append(instance)
                return instance

            with patch("syngen_workflows.generate.SynGen", side_effect=make_sdk) as sdk_factory:
                result = generate_dataset(
                    str(config), num_images=300, backend="cycles",
                    output_dir=str(Path(directory) / "output"), seed=19,
                    formats=("coco", "yolo"),
                    overrides=("runtime.device=cpu",),
                )
            fake = created[0]
            self.assertEqual(result.output_dir, "/tmp/generated")
            self.assertEqual(sdk_factory.call_args.kwargs, {"discover_plugins": False})
            self.assertEqual(fake.generated["config_path"], str(config.resolve()))
            self.assertEqual(
                fake.generated["overrides"],
                [
                    "runtime.device=cpu",
                    "runtime.num_images=300",
                    "runtime.backend=cycles",
                    'output_dir="{}"'.format(Path(directory) / "output"),
                    "runtime.seed=19",
                    "annotations.formats.coco=true",
                    "annotations.formats.instance_masks=false",
                    "annotations.formats.yolo=true",
                ],
            )

    def test_generate_workflow_rejects_unsupported_export_format(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "pipeline.yaml"
            config.touch()
            with self.assertRaisesRegex(ValueError, "Unsupported generation format"):
                generate_dataset(str(config), formats=("bop",))

    def test_generate_workflow_rejects_invalid_image_count(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "pipeline.yaml"
            config.touch()
            with self.assertRaisesRegex(ValueError, "greater than zero"):
                generate_dataset(str(config), num_images=0)

    def test_validate_dataset_returns_counts(self):
        report = validate_dataset(sample_bundle())
        self.assertTrue(report["valid"])
        self.assertEqual(report["frame_count"], 1)
        self.assertEqual(report["object_count"], 0)
        self.assertEqual(report["split_counts"], {"train": 1, "val": 0, "test": 0})

    def test_export_workflow_uses_sdk_exporters(self):
        with tempfile.TemporaryDirectory() as directory:
            result = export_dataset(sample_bundle(), ["coco"], directory)
            self.assertIn("coco", result)
            self.assertTrue((Path(directory) / "coco" / "annotations" / "instances_train.json").is_file())

    def test_builtin_export_formats_are_available(self):
        self.assertEqual(list_export_formats(), ("benchmark_6d", "bop", "coco", "yolo"))


class TestInterfaceAdapters(unittest.TestCase):
    def test_cli_lists_export_formats(self):
        from syngen_interfaces.cli import main
        self.assertEqual(main(["formats"]), 0)

    def test_mcp_module_import_does_not_require_optional_dependency(self):
        import syngen_interfaces.mcp as mcp_adapter
        self.assertTrue(callable(mcp_adapter.create_server))


if __name__ == "__main__":
    unittest.main()
