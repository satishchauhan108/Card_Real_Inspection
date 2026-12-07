import unittest
import numpy as np

from src.mask_processor import get_label_plane, resize_label_mask
from src.scoring import classify_similarity


class TestBasicFunctions(unittest.TestCase):
    def test_label_plane_uses_nonzero_channel(self):
        mask = np.zeros((4, 4, 3), dtype=np.uint8)
        mask[1:3, 1:3, 0] = 7
        labels = get_label_plane(mask)
        self.assertEqual(int(labels[1, 1]), 7)
        self.assertEqual(int(labels[0, 0]), 0)

    def test_resize_preserves_label_values(self):
        labels = np.array([[0, 4], [8, 32]], dtype=np.uint8)
        resized = resize_label_mask(labels, (4, 4))
        self.assertTrue(set(np.unique(resized)).issubset({0, 4, 8, 32}))

    def test_similarity_decisions(self):
        self.assertEqual(
            classify_similarity({"similarity": 0.90, "template_match": 0.90, "edge_density_ratio": 1.0}),
            "PRESENT",
        )
        self.assertEqual(
            classify_similarity({"similarity": 0.20, "template_match": 0.10, "edge_density_ratio": 0.05}),
            "ABSENT",
        )
        self.assertEqual(
            classify_similarity({"similarity": 0.55, "template_match": 0.50, "edge_density_ratio": 0.40}),
            "UNCERTAIN",
        )


if __name__ == "__main__":
    unittest.main()
