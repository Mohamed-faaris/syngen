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
            # The generated fixture has no reliable physical unit metadata; declare its intended height.
            cfg.models.target_models[0].target_height_m = 0.12

            summary = run_pipeline(cfg)
            total_imgs = sum(s["images"] for s in summary["splits"].values())
            total_anns = sum(s["annotations"] for s in summary["splits"].values())
            self.assertEqual(total_imgs, 6)
            self.assertGreater(total_anns, 0)

            # Verify YOLO data.yaml, COCO JSON, Instance PNGs, and validator exit code
            self.assertTrue((out_dir / "data.yaml").exists())
            self.assertTrue((out_dir / "quality" / "validation.json").exists())
            self.assertTrue((out_dir / "specification.json").exists())
            self.assertTrue((out_dir / "classes.json").exists())
            self.assertTrue((out_dir / "assets.json").exists())
            self.assertTrue((out_dir / "metadata" / "scenarios.jsonl").exists())
            self.assertTrue((out_dir / "metadata" / "render_runs.jsonl").exists())
            coco_train = json.loads((out_dir / "annotations" / "instances_train.json").read_text())
            self.assertIn("annotations", coco_train)
            self.assertGreater(len(coco_train["annotations"]), 0)
            label_files = list((out_dir / "labels").rglob("*.txt"))
            polygon_lines = [line for path in label_files for line in path.read_text().splitlines() if line.strip()]
            self.assertTrue(polygon_lines)
            self.assertTrue(all(len(line.split()) >= 7 for line in polygon_lines))
            self.assertEqual(validate_dataset(out_dir), 0)


if __name__ == "__main__":
    unittest.main()
