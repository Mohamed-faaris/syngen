"""Unit tests for YAML configuration loading and Pydantic validation."""

from __future__ import annotations

import unittest
from pathlib import Path

from syngen.config.loader import load_pipeline_config


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfigLoading(unittest.TestCase):
    def test_load_default_pipeline_config(self) -> None:
        cfg = load_pipeline_config(REPO_ROOT / "configs" / "pipeline.yaml")
        self.assertEqual(cfg.runtime.backend, "lightweight")
        self.assertEqual(len(cfg.environments), 25)
        identities = {(entry.environment_name, entry.shelf_name, entry.preset_name) for entry in cfg.environments}
        self.assertIn(("warehouse", "industrial_pallet_rack", "heavy_duty_grey"), identities)
        self.assertIn(("retail", "wood_cabinet", "warm_oak"), identities)
        environment_names = {entry.environment_name for entry in cfg.environments}
        self.assertTrue({
            "pharmacy", "convenience_store", "grocery_market",
            "electronics_showroom", "cold_storage", "warehouse_distribution_center",
            "hardware_store", "bookstore", "cosmetics_store", "auto_parts_workshop",
            "full_supermarket", "ecommerce_fulfillment", "road", "loading_dock",
            "home_dining_table",
        }.issubset(environment_names))
        room_layouts = {entry.preset.room.layout for entry in cfg.environments}
        self.assertTrue({
            "pharmacy", "convenience_store", "grocery_market",
            "electronics_showroom", "cold_storage", "warehouse_distribution",
            "hardware_store", "bookstore", "cosmetics_store", "auto_parts_workshop",
            "full_supermarket", "ecommerce_fulfillment", "road", "loading_dock",
            "home_dining_table",
        }.issubset(room_layouts))
        self.assertGreater(
            sum(len(entry.preset.room.props) for entry in cfg.environments), 25
        )
        surfaces = {entry.environment_name: entry.preset.room.surface_type for entry in cfg.environments}
        self.assertEqual(surfaces["road"], "ground")
        self.assertEqual(surfaces["loading_dock"], "ground")
        self.assertEqual(surfaces["home_dining_table"], "table")
        styles = {entry.preset.shelf.structure_style for entry in cfg.environments}
        self.assertTrue({"gondola", "wire", "industrial", "wood_cabinet"}.issubset(styles))
        self.assertTrue(cfg.annotations.formats.yolo)
        self.assertTrue(cfg.annotations.formats.coco)
        self.assertTrue(cfg.annotations.formats.instance_masks)

    def test_eevee_aov_mask_backend_is_an_explicit_option(self) -> None:
        cfg = load_pipeline_config(
            REPO_ROOT / "configs" / "pipeline.yaml",
            overrides=["runtime.backend=eevee", "runtime.eevee.mask_backend=eevee_aov"],
        )
        self.assertEqual(cfg.runtime.eevee.mask_backend, "eevee_aov")

    def test_cli_dot_overrides(self) -> None:
        cfg = load_pipeline_config(
            REPO_ROOT / "configs" / "pipeline.yaml",
            overrides=[
                "runtime.backend=blenderproc",
                "runtime.num_images=25",
                "runtime.device=cuda",
            ],
        )
        self.assertEqual(cfg.runtime.backend, "blenderproc")
        self.assertEqual(cfg.runtime.num_images, 25)
        self.assertEqual(cfg.runtime.device, "cuda")


if __name__ == "__main__":
    unittest.main()
