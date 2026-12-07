import unittest

from src.component_catalog import build_component_catalog


class TestComponentCatalog(unittest.TestCase):
    def test_catalog_contains_all_json_components(self):
        rows = build_component_catalog()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({row["stencil_value"] for row in rows}), 32)

    def test_both_views_are_represented_in_catalog(self):
        rows = build_component_catalog()
        self.assertTrue(all("open_box_visible_in_mask" in row for row in rows))
        self.assertTrue(all("side_cover_visible_in_mask" in row for row in rows))
        covered = {
            row["stencil_value"]
            for row in rows
            if row["open_box_visible_in_mask"] or row["side_cover_visible_in_mask"]
        }
        self.assertEqual(len(covered), 32)


if __name__ == "__main__":
    unittest.main()
