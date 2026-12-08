"""Unit tests verifying 3D collision-free shelf placement across all environments."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from syngen.assets.gltf_loader import load_gltf_mesh
from syngen.config.loader import load_pipeline_config
from syngen.placement.layout import _rotated_footprint, plan_scene

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCollisionFreePlacement(unittest.TestCase):
    def test_no_3d_overlaps_across_25_scenes(self) -> None:
        import sys

        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from create_sample_box import create_sample_white_blue_box_glb

        with tempfile.TemporaryDirectory(prefix="syngen_col_") as tmpdir:
            sample_glb = create_sample_white_blue_box_glb(Path(tmpdir) / "box.glb", 0.085, 0.060, 0.043)
            cfg = load_pipeline_config(REPO_ROOT / "configs" / "pipeline.yaml")
            cfg.models.target_models[0].path = str(sample_glb)
            cfg.models.distractors.custom_models = []

            loaded_targets = {
                cfg.models.target_models[0].name: load_gltf_mesh(
                    sample_glb, cfg.models.target_models[0].name, up_axis="Y"
                )
            }

            for i in range(25):
                env = cfg.environments[i % len(cfg.environments)].preset
                plan = plan_scene(
                    frame_index=i,
                    split="train",
                    seed=1000 + i,
                    cfg=cfg,
                    env_preset=env,
                    loaded_targets=loaded_targets,
                    loaded_distractors={},
                )

                boxes = []
                for obj in plan.objects:
                    fw, fd = _rotated_footprint(obj.extents[0], obj.extents[1], obj.yaw_rad)
                    z0 = obj.position[2]
                    z1 = z0 + obj.extents[2]
                    boxes.append((obj.name, obj.position[0], obj.position[1], z0, z1, fw, fd))

                # Pairwise 3D AABB intersection check (allowing tiny 1mm contact tolerance for stacking)
                eps = 1e-3
                for a in range(len(boxes)):
                    na, xa, ya, z0a, z1a, wa, da = boxes[a]
                    for b in range(a + 1, len(boxes)):
                        nb, xb, yb, z0b, z1b, wb, db = boxes[b]
                        ox = abs(xa - xb) < 0.5 * (wa + wb) - eps
                        oy = abs(ya - yb) < 0.5 * (da + db) - eps
                        oz = (z0a < z1b - eps) and (z1a > z0b + eps)
                        self.assertFalse(
                            ox and oy and oz,
                            f"3D overlap in scene {i} between {na} and {nb}",
                        )


if __name__ == "__main__":
    unittest.main()
