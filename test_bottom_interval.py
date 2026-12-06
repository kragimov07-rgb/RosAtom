import unittest
from pathlib import Path

import cv2
import numpy as np

from section_beds import nearby_hatch_axes
from section_geology import classify_bottom_interval, classify_floors, upgrade_bottom_intervals
from section_source import read_sheet


class BottomIntervalTest(unittest.TestCase):
    def test_blank_interval_ends_at_tick_and_ignores_hatch_underneath(self):
        image = np.full((125, 245, 3), 255, np.uint8)
        for x in range(10, 240, 14):
            for y in range(78, 124, 9):
                cv2.circle(image, (x, y), 2, (0, 0, 0), -1)
        cv2.line(image, (99, 73), (114, 73), (30, 30, 30), 1)
        well = {"mouth_px": [103, 5], "bottom_px": [106, 73], "contacts": [{"y": 45}],
                "overlays": [], "overlay_legend": "appendix17"}
        bottom = classify_bottom_interval(image, well, "appendix17")
        self.assertEqual((bottom["top_y_px"], bottom["bottom_y_px"]), (45, 73))
        self.assertIsNone(bottom["lithology"])
        self.assertIn("сверка", bottom["source"])
        self.assertEqual(well["contacts"], [{"y": 45}])
        well["contacts"].append({"y": 73})
        self.assertIsNone(classify_bottom_interval(image, well, "appendix17"))

    def test_legacy_and_manual_intervals_survive_without_original_raster(self):
        well = {"mouth_px": [20, 2], "bottom_px": [28, 83], "contacts": []}
        project = {"profiles": [{"wells": [well]}], "legend": "appendix17"}
        self.assertTrue(upgrade_bottom_intervals(project, None))
        self.assertFalse(upgrade_bottom_intervals(project, None))
        self.assertEqual(well["bottom_interval"]["top_y_px"], 2)
        well["bottom_interval"].update(rock_reviewed=True, lithology="Ручная проверка")
        well["contacts"] = [{"y": 40}]
        reviewed = classify_bottom_interval(None, well, "appendix17")
        self.assertEqual((reviewed["top_y_px"], reviewed["lithology"]), (40, "Ручная проверка"))
        self.assertIn("изменены", reviewed["review_reason"])


class ArchivedHatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = read_sheet(Path(__file__).with_name("17363.pdf"), 3)

    def test_two_nearby_wells_share_upper_sand_and_silt_and_keep_ambiguous_mixture_open(self):
        pair = [{"mouth_px": [235, 392], "bottom_px": [235, 790]},
                {"mouth_px": [267, 390], "bottom_px": [267, 678]}]
        nearby_hatch_axes(self.image.shape[1], pair)
        for well, floors in zip(pair, ([426.1, 510.9, 557.5], [424.6, 511.9, 543.9])):
            rows = classify_floors(self.image, well, floors, "appendix17", "auto")
            self.assertEqual([r["lithology"] for r in rows],
                             ["Пески, песчаники разнозернистые слабосвязанные", "Алевриты", None])
            self.assertTrue(all(r["hatch_match"]["region_px"][2] < 235 for r in rows))
            self.assertIn("сверка", rows[-1]["source"])

    def test_terminal_ornaments_on_archived_wells(self):
        gravel = "Песчано-дресвянистые отложения с примесью щебня и мелкой слабоокатанной гальки"
        for number, mouth, bottom, contact, expected in [
                ("7434", [859, 399], [859, 664], 583.7, "Песчаники метаморфизованные"),
                ("4105", [4339, 268], [4339, 857], 754.6, "Коры выветривания пород кристаллического фундамента"),
                ("7400", [3975, 268], [3976, 795], 730.3, gravel),
                ("7401", [3855, 214], [3855, 773], 690.0, gravel),
                ("7442", [235, 392], [235, 790], 557.5, None)]:
            with self.subTest(well=number):
                well = {"mouth_px": mouth, "bottom_px": bottom, "contacts": [{"y": contact}]}
                row = classify_bottom_interval(self.image, well, "appendix17")
                self.assertEqual(row["lithology"], expected)
                self.assertEqual((row["top_y_px"], row["bottom_y_px"]), (contact, bottom[1]))
                self.assertEqual([f["side"] for f in row["hatch_match"]["flanks"]], ["left", "right"])
