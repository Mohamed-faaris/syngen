"""End-to-end test running the lightweight pipeline and validating YOLO/COCO/PNG outputs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from create_sample_box import create_sample_white_blue_box_glb  # noqa: E402
from validate_dataset import validate_dataset  # noqa: E402
from syngen.config.loader import load_pipeline_config  # noqa: E402
from syngen.pipeline import run_pipeline  # noqa: E402


class TestPipelineEndToEnd(unittest.TestCase):
    def test_lightweight_pipeline_generates_valid_annotations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="syngen_e2e_") as tmpdir:
            tmp = Path(tmpdir)
            sample_glb = create_sample_white_blue_box_glb(tmp / "sample_box.glb")
            out_dir = tmp / "dataset"

            cfg = load_pipeline_config(
                REPO_ROOT / "configs" / "pipeline.yaml",
                overrides=[
                    "runtime.backend=lightweight",
                    "runtime.lightweight.engine=software",
                    "runtime.num_images=6",
                    "runtime.resolution.width=480",
                    "runtime.resolution.height=320",
                    f"output_dir={out_dir}",
                ],
            )
            cfg.models.target_models[0].path = str(sample_glb)

            summary = run_pipeline(cfg)
            total_imgs = sum(s["images"] for s in summary["splits"].values())
            total_anns = sum(s["annotations"] for s in summary["splits"].values())
            self.assertEqual(total_imgs, 6)
            self.assertGreater(total_anns, 0)

            # Verify YOLO data.yaml, COCO JSON, Instance PNGs, and validator exit code
            self.assertTrue((out_dir / "data.yaml").exists())
            coco_train = json.loads((out_dir / "annotations" / "instances_train.json").read_text())
            self.assertIn("annotations", coco_train)
            self.assertEqual(validate_dataset(out_dir), 0)


if __name__ == "__main__":
    unittest.main()
