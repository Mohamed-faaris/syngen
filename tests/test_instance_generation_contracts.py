"""Tests for canonical instance ground truth, quality gates and dataset specs."""
from __future__ import annotations

import unittest

import numpy as np

from syngen.dataset import ClassSpec, DatasetSpec, ImageSpec
from syngen.ground_truth import derive_instances, validate_instance_pass
from syngen.quality import validate_render_sample
from syngen import SynGenClient
from syngen.assets.catalog import AssetCatalog
from syngen.assets.metadata import build_asset_metadata


class TestInstanceGenerationContracts(unittest.TestCase):
    def test_same_class_instances_keep_distinct_ids_and_masks(self):
        mask = np.zeros((12, 16), dtype=np.uint32)
        mask[1:5, 2:6] = 1001
        mask[6:11, 9:14] = 1002
        records, clean = derive_instances(mask, {1001: 3, 1002: 3})
        self.assertEqual([r.instance_id for r in records], [1001, 1002])
        self.assertEqual([r.class_id for r in records], [3, 3])
        self.assertEqual(int((clean == 1001).sum()), 16)
        self.assertEqual(int((clean == 1002).sum()), 25)
        self.assertEqual(clean.dtype, np.uint32)

    def test_unregistered_visible_id_is_rejected(self):
        mask = np.zeros((4, 4), dtype=np.uint16)
        mask[1, 1] = 7
        with self.assertRaisesRegex(ValueError, "missing from registry"):
            validate_instance_pass(mask, {})

    def test_quality_checks_rgb_mask_and_depth_dimensions(self):
        rgb = np.zeros((8, 10, 3), dtype=np.uint8)
        mask = np.zeros((8, 10), dtype=np.uint32)
        mask[2:5, 2:5] = 1
        good = validate_render_sample(rgb, mask, {1: 0}, np.ones((8, 10), dtype=np.float32))
        self.assertTrue(good.accepted)
        bad = validate_render_sample(rgb, mask, {1: 0}, np.ones((7, 10), dtype=np.float32))
        self.assertFalse(bad.accepted)
        self.assertIn("Depth dimensions do not match instance pass", bad.errors)

    def test_dataset_spec_rejects_duplicate_class_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            DatasetSpec("test", (ClassSpec(1, "box"), ClassSpec(1, "can")), ImageSpec(640, 480))

    def test_public_client_is_available(self):
        self.assertTrue(callable(SynGenClient().generate))

    def test_asset_catalog_records_content_hash_and_dimensions(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "asset.glb"
            asset.write_bytes(b"fixture")
            record = build_asset_metadata("box", str(asset), (0.1, 0.2, 0.3), 2, "target")
            catalog = AssetCatalog()
            catalog.register(record)
            result = catalog.to_list()[0]
            self.assertEqual(result["asset_id"], "box")
            self.assertEqual(result["dimensions_m"], (0.1, 0.2, 0.3))
            self.assertEqual(len(result["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()


class TestCOCORLE(unittest.TestCase):
    def test_uncompressed_rle_round_trips_exact_mask(self):
        import importlib.util
        import numpy as np
        from syngen.annotations.exporters import _encode_uncompressed_rle
        mask = np.zeros((17, 23), dtype=np.uint8)
        mask[2:9, 3:12] = 1
        mask[5:7, 6:8] = 0
        encoded = _encode_uncompressed_rle(mask)
        self.assertEqual(encoded["size"], [17, 23])
        if importlib.util.find_spec("pycocotools") is not None:
            from pycocotools import mask as mask_utils
            decoded = mask_utils.decode(mask_utils.frPyObjects(encoded, 17, 23))
            self.assertTrue(np.array_equal(decoded, mask))
