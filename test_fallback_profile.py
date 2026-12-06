import unittest
from unittest.mock import patch

import numpy as np

from section_geology import _fallback_ore, interpret_fallback_profile
from section_hatch_match import HatchMatch
from section_intervals import parse_interval


class FallbackProfileTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((145, 210, 3), 255, np.uint8)
        self.well = dict(number="23", mouth_px=[105, 15], bottom_px=[105, 115],
                         elevation_m=500, depth_m=100, contacts=[], ore_intervals=[])

    def test_blank_shaft_has_one_unclassified_interval_and_no_invented_ore(self):
        interpret_fallback_profile(self.image, [self.well], None, None, {"legend": "appendix10"})
        self.assertEqual(self.well["contacts"], [])
        self.assertEqual(self.well["layer_search"]["status"], "undivided")
        tail = self.well["bottom_interval"]
        self.assertEqual((tail["top_y_px"], tail["bottom_y_px"], tail["lithology"]), (15, 115, None))
        self.assertEqual(self.well["ore_intervals"], [])
        self.assertEqual(self.well["ore_search"]["status"], "insufficient_evidence")

    def test_unconfirmed_colored_stroke_remains_a_pixel_candidate(self):
        # A horizontal red stroke crosses both sides; a legend is needed to interpret it.
        self.image[42:47, 45:156] = (0, 0, 220)
        with patch("section_geology.interval_labels", return_value=[]):
            _fallback_ore(self.image, self.well, object(), None, "appendix22", None)
        self.assertEqual(self.well["ore_search"]["status"], "insufficient_evidence")
        self.assertEqual(self.well["ore_intervals"], [])
        self.assertEqual(self.well["ore_candidates_px"], [{"top_y_px": 42, "bottom_y_px": 46, "color": "red"}])

    def test_assay_rows_survive_different_catalog_and_do_not_duplicate_separate_edges(self):
        self.image[35:38, 45:156] = (0, 0, 220)
        self.image[46:49, 45:156] = (0, 0, 220)
        row = parse_interval("20.00-33.00-13.00-0.020-0.260")
        row["label_px"] = [89, 120, 21, 7]
        with patch("section_geology.interval_labels", return_value=[row]):
            _fallback_ore(self.image, self.well, object(), None, "appendix22", None)
        ore, = self.well["ore_intervals"]
        self.assertEqual((ore["top_depth_m"], ore["bottom_depth_m"], ore["grade_percent"]), (20, 33, .02))
        self.assertIsNone(ore["category"])
        self.assertEqual(self.well["ore_search"]["status"], "detected")

    def test_unattributed_manual_contacts_and_ore_survive_multiple_runs(self):
        manual_contact = {"y": 45, "lithology": "Ручной слой"}
        blank_manual = {"y": 53, "lithology": None}
        manual_ore = {"top_depth_m": 9, "bottom_depth_m": 12, "category": None}
        self.well.update(contacts=[manual_contact, blank_manual], ore_intervals=[manual_ore])
        for _ in range(2):
            interpret_fallback_profile(self.image, [self.well], None, None, {"legend": "appendix22"})
            self.assertEqual(self.well["contacts"], [manual_contact, blank_manual])
            self.assertEqual(self.well["ore_intervals"], [manual_ore])

    def test_conflicting_second_catalog_identifies_which_legend_proposed_it(self):
        primary = {"y": 45, "lithology": "Алевриты", "source": "Подсказка",
                   "hatch_match": {"region_px": [20, 20, 55, 33]}}
        secondary = HatchMatch(name="Супеси", score=.68, margin=.38, accepted=True)
        selection = {"legend": "appendix10", "basis": "hatches", "confidence": "low",
                     "scores": [{"legend": "appendix10"}, {"legend": "appendix22"}]}
        with patch("section_geology.automatic_floors", return_value=[45]), \
                patch("section_geology.classify_floors", return_value=[primary]), \
                patch("section_geology.match_hatch", return_value=secondary):
            interpret_fallback_profile(self.image, [self.well], None, None, selection)
        row, = self.well["contacts"]
        self.assertEqual(row["lithology"], "Алевриты")
        self.assertEqual(row["hatch_match"]["alternative_catalog"]["candidate"], "Супеси")
        self.assertIn("приложению 22", row["source"])


if __name__ == "__main__":
    unittest.main()
