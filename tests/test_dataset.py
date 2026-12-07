"""Dataset-integrity tests for the files bundled with this project."""
import unittest

from src.config import DATA_DIR
from src.data_loader import load_view, available_test_images
from src.mask_processor import get_label_plane, resize_label_mask


class TestBundledDataset(unittest.TestCase):
    def test_open_box_files_load(self):
        view = load_view("open_box")
        self.assertGreater(view.cad_bgr.size, 0)
        self.assertGreater(view.reference_bgr.size, 0)
        self.assertEqual(len(view.parts), 32)

    def test_mask_contains_expected_ids(self):
        view = load_view("open_box")
        labels = get_label_plane(view.mask_rgb)
        labels = resize_label_mask(
            labels,
            (view.cad_bgr.shape[1], view.cad_bgr.shape[0]),
        )
        found = set(int(value) for value in set(labels.ravel()) if value != 0)
        self.assertIn(1, found)
        self.assertIn(28, found)
        self.assertIn(32, found)
        # IDs 29-31 are not projected into this particular supplied mask.
        self.assertNotIn(29, found)
        self.assertNotIn(30, found)
        self.assertNotIn(31, found)

    def test_four_test_photos_are_available(self):
        self.assertEqual(len(available_test_images(DATA_DIR)), 4)
        self.assertIn("BG_00_TestImage4.webp", available_test_images(DATA_DIR))

    def test_added_good_photo_is_present_without_anomaly(self):
        # This newly added user-supplied photo is a positive control: all five
        # front-facing fasteners are visibly present in this fixed-view sample.
        from src.pipeline import run_open_box_inspection

        report = run_open_box_inspection("BG_00_TestImage4.webp")
        summary = report["inspection_summary"]
        self.assertEqual(summary["present"], 5)
        self.assertEqual(summary["absent"], 0)
        self.assertEqual(summary["uncertain"], 0)
        self.assertEqual(summary["visual_anomalies"], 0)
        self.assertEqual(summary["overall_status"], "PASS")
        self.assertEqual(
            report["test_to_reference_alignment"]["method"],
            "SIFT_RANSAC_HOMOGRAPHY",
        )


if __name__ == "__main__":
    unittest.main()
