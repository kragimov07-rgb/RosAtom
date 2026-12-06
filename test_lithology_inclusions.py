import unittest
from pathlib import Path

import cv2
import numpy as np

from section_geology import classify_bottom_interval, classify_floors
from section_legend_evidence import has_oblique_ruling, remove_printed_inclusions
from section_source import read_sheet


class LithologyInclusionTest(unittest.TestCase):
    def test_isolated_marks_do_not_supply_a_host_rock(self):
        image = np.full((18, 110, 3), 255, np.uint8)
        for x in (20, 72):
            cv2.line(image, (x, 17), (x+16, 0), (25, 25, 25), 1)
        self.assertFalse(has_oblique_ruling(image))
        clean, inclusions = remove_printed_inclusions(image)
        self.assertIs(clean, image)
        self.assertEqual(inclusions, ())

    def test_printed_inclusion_and_clipped_bed_on_section_17435(self):
        source = Path(__file__).with_name("17435.pdf")
        image = read_sheet(source, 2, 4500)
        well = {"mouth_px": [394,224], "bottom_px": [393,717],
                "overlays": [], "overlay_legend": "appendix22"}
        layers = classify_floors(image, well, [562.8, 615.8], "appendix22", "auto")
        self.assertEqual(layers[-1]["lithology"], "Пески, песчаники разнозернистые слабосвязанные")
        self.assertIn("Фрагменты растительной органики", layers[-1]["source"])

        weathered = {"mouth_px": [2445,215], "bottom_px": [2444,709], "contacts": [{"y": 678.7}],
                     "overlays": [], "overlay_legend": "appendix22"}
        tail = classify_bottom_interval(image, weathered, "appendix22")
        self.assertEqual(tail["lithology"], "Коры выветривания пород кристаллического фундамента")
        self.assertEqual({s["side"] for s in tail["hatch_match"]["winding_marks"]}, {"left", "right"})

        image = read_sheet(source, 3, 4500)
        well = {"mouth_px": [437,158], "bottom_px": [440,702], "contacts": [{"y": 682.6}],
                "overlays": [], "overlay_legend": "appendix22"}
        tail = classify_bottom_interval(image, well, "appendix22")
        self.assertEqual(tail["lithology"], "Песчаники метаморфизованные")
        self.assertTrue(all(f.get("near_oblique_ruling") for f in tail["hatch_match"]["flanks"]))
