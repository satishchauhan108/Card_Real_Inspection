import unittest

from src.scoring import add_decision


class TestPresenceAndVisualAnomalyAreSeparate(unittest.TestCase):
    def test_present_component_can_also_be_visual_anomaly(self):
        metrics = {
            "similarity": 0.60,
            "ssim": 0.55,
            "edge_iou": 0.15,
            "edge_density_ratio": 1.0,
            "template_match": 0.85,
        }
        result = add_decision(metrics)
        self.assertEqual(result["status"], "PRESENT")
        self.assertTrue(result["visual_anomaly"])
        self.assertEqual(result["appearance_status"], "VISUAL_ANOMALY")
        self.assertGreater(len(result["anomaly_reasons"]), 0)

    def test_normal_present_component_has_no_anomaly(self):
        metrics = {
            "similarity": 0.90,
            "ssim": 0.92,
            "edge_iou": 0.78,
            "edge_density_ratio": 1.0,
            "template_match": 0.90,
        }
        result = add_decision(metrics)
        self.assertEqual(result["status"], "PRESENT")
        self.assertFalse(result["visual_anomaly"])

    def test_edge_difference_alone_is_not_a_visual_anomaly(self):
        # Lower edge IoU can result from image resizing/warping. Strong SSIM and
        # template matching should prevent a false appearance-anomaly flag.
        metrics = {
            "similarity": 0.74,
            "ssim": 0.93,
            "edge_iou": 0.12,
            "edge_density_ratio": 0.55,
            "template_match": 0.96,
        }
        result = add_decision(metrics)
        self.assertEqual(result["status"], "PRESENT")
        self.assertFalse(result["visual_anomaly"])

    def test_missing_component_is_not_counted_as_visual_anomaly(self):
        metrics = {
            "similarity": 0.20,
            "ssim": 0.20,
            "edge_iou": 0.05,
            "edge_density_ratio": 0.05,
            "template_match": 0.10,
        }
        result = add_decision(metrics)
        self.assertEqual(result["status"], "ABSENT")
        self.assertFalse(result["visual_anomaly"])


if __name__ == "__main__":
    unittest.main()
