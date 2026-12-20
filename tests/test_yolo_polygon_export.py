import unittest
import numpy as np

from syngen.annotations.exporters import _extract_polygons


class TestYoloPolygonExport(unittest.TestCase):
    def test_thin_contour_survives_aggressive_simplification(self):
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[20:22, 5:59] = 1
        polygons = _extract_polygons(mask, epsilon=1000.0)
        self.assertTrue(polygons)
        self.assertGreaterEqual(len(polygons[0]), 6)

    def test_single_pixel_mask_gets_valid_pixel_cell_polygon(self):
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[7, 9] = 1
        polygons = _extract_polygons(mask, epsilon=1.5)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(len(polygons[0]), 8)


if __name__ == "__main__":
    unittest.main()
