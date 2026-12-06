import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from section_groundwater_profile import needs_profile_water, refresh_profile_water
from section_source import save_project
from section_water_level import resolve_water_level


class GroundwaterWorkflowTest(unittest.TestCase):
    def test_correcting_total_depth_rechecks_local_water_label(self):
        well = dict(mouth_px=[45, 50], bottom_px=[45, 250], depth_m=4.9)
        hit = dict(kind="marker", point_px=[45, 72])
        with patch("section_groundwater_profile.find_groundwater_intersections", return_value=[hit]), \
                patch("axcore.water_label.read_marker_depth", side_effect=[None, {"depth_m":5}]) as read:
            refresh_profile_water(None, [well], engine=object())
            self.assertNotIn("label", well["groundwater"])
            self.assertFalse(needs_profile_water([well]))
            well["depth_m"] = 50
            refresh_profile_water(None, [well], engine=object())
            self.assertEqual(well["groundwater"]["label"]["depth_m"], 5)
            self.assertEqual(read.call_count, 2)

    def test_unrelated_number_cannot_fill_water_on_a_sheet_without_a_water_symbol(self):
        well = dict(elevation_m=1200, depth_m=60, water_depth_m=12,
                    groundwater=dict(status="not_found"), ocr_text={"water_depth_m": "12.0"})
        self.assertIsNone(resolve_water_level(well).elevation_m)
        well["groundwater"]["status"] = "ambiguous"
        self.assertIsNone(resolve_water_level(well).elevation_m)
        well["water_depth_reviewed"] = True
        self.assertEqual(resolve_water_level(well).elevation_m, 1188)

    def test_neighbor_removal_rechecks_curve_and_preserves_manual_point(self):
        bounds = [0, 0, 500, 300]
        first = dict(mouth_px=[45, 50], bottom_px=[45, 250])
        second = dict(mouth_px=[90, 50], bottom_px=[90, 250])
        manual = dict(mouth_px=[110, 50], bottom_px=[110, 250],
                      groundwater=dict(status="manual", point_px=[110, 72]))
        wells = [first, second, manual]
        hits = [dict(kind="curve", point_px=[x, 74]) for x in (45, 90, 110)]
        with patch("section_groundwater_profile.find_groundwater_intersections",
                   side_effect=[hits, [None, None]]) as detect:
            self.assertTrue(refresh_profile_water(None, wells, tuple(bounds), "appendix23"))
            self.assertFalse(needs_profile_water(wells[::-1], bounds, "appendix23"))
            self.assertFalse(refresh_profile_water(None, wells, bounds, "appendix23"))
            self.assertEqual(second["groundwater"]["status"], "detected")
            self.assertTrue(refresh_profile_water(None, [second, manual], bounds, "appendix23"))
            self.assertEqual(second["groundwater"]["status"], "not_found")
            self.assertEqual(manual["groundwater"], dict(status="manual", point_px=[110, 72]))
            self.assertEqual(detect.call_count, 2)

    def test_save_uses_current_calibration_and_keeps_unknown_elevation_empty(self):
        well = dict(mouth_px=[15, 20], bottom_px=[35, 220], elevation_m=100, depth_m=50,
                    groundwater=dict(status="detected", kind="curve", point_px=[20, 70],
                                     geometry_px=[15, 20, 35, 220]))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"проект.json"
            project = dict(image=str(Path(tmp)/"лист.png"), profiles=[dict(wells=[well])])
            for head, total, expected in ((100, 50, 87.5), (101, 80, 81.0), (None, 80, None)):
                well.update(elevation_m=head, depth_m=total)
                save_project(project, output)
                saved = json.loads(output.read_text(encoding="utf-8"))["profiles"][0]["wells"][0]
                self.assertEqual(saved["water_elevation_m"], expected)
                self.assertEqual(saved["groundwater"]["point_px"], [20, 70])
                self.assertIn("Пересечение", saved["water_elevation_source"])


if __name__ == "__main__":
    unittest.main()
