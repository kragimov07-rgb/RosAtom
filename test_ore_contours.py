import unittest
from pathlib import Path

import cv2
import numpy as np

from section_ore_contours import ore_contours
from section_source import read_sheet


def well(x=120):
    return dict(mouth_px=[x, 0], bottom_px=[x, 100], depth_m=100)


class OreContoursTest(unittest.TestCase):
    def test_original_section_graphic_crossings(self):
        image = read_sheet(Path(__file__).parent / "Разрез_1.jpg")
        # Ручная сверка пересечений на исходном JPG, до чтения подписей под стволом.
        cases = [
            (633, 529, 633, 1235, None), (1030, 497, 1004, 1320, None),
            (1508, 458, 1514, 1254, (1160, 1169)), (1805, 426, 1805, 1243, (943, 948)),
            (2290, 400, 2301, 1189, (938, 966.5)), (3021, 353, 3021, 1029, None),
        ]
        for mx, my, bx, by, expected in cases:
            w = dict(mouth_px=[mx, my], bottom_px=[bx, by], depth_m=100)
            results = ore_contours(image, w, legend="appendix23")
            with self.subTest(x=mx):
                if expected is None:
                    self.assertEqual(results, [])
                else:
                    interval, = results
                    self.assertEqual(interval["category"], ">=0.01")
                    for field, height in zip(("contour_top_y_px","contour_bottom_y_px"), expected):
                        self.assertAlmostEqual(interval[field], height, delta=2)

    def test_two_separate_bodies_and_one_sided_log_stay_separate(self):
        image = np.full((101,241,3),255,np.uint8)
        cv2.rectangle(image, (35,30), (200,34), (0,0,180), -1)
        cv2.rectangle(image, (35,50), (200,54), (0,0,180), -1)
        cv2.line(image, (127,4), (127,96), (0,0,180), 1)
        cv2.line(image, (137,4), (137,96), (0,165,0), 2)
        expected = [(30,34), (50,54)]
        for legend in ("appendix23", "appendix10"):
            result = ore_contours(image, well(), legend=legend)
            self.assertEqual([(o["top_depth_m"], o["bottom_depth_m"]) for o in result], expected)
        self.assertEqual(ore_contours(image, well(), legend="appendix9"), [])

    def test_lens_crossed_twice_with_enclosed_interior_or_solid_marker(self):
        for green in (False, True):
            color = (0,170,0) if green else (0,0,195)
            for full_contour in (False,True):
                image = np.full((101,241,3),255,np.uint8)
                if full_contour:
                    cv2.rectangle(image, (85,32), (145,63), color, 3)
                else:
                    for y in (32,63):
                        cv2.line(image, (5,y), (230,y), color, 3)
                    cv2.rectangle(image, (120,32), (127,63), color, -1)
                with self.subTest(green=green, closed=full_contour):
                    interval, = ore_contours(image, well(), legend="appendix23")
                    self.assertAlmostEqual(interval["top_depth_m"], 32, delta=1)
                    self.assertAlmostEqual(interval["bottom_depth_m"], 63, delta=1)
                    self.assertEqual(interval["category"], "<0.01" if green else ">=0.01")

    def test_pale_lens_fill_is_bounded_by_its_two_rims(self):
        image = np.full((101,241,3),255,np.uint8)
        for y in (30,58):
            cv2.line(image, (8,y), (230,y), (0,0,180), 3)
        image[33:56] = (216,226,250)
        ore, = ore_contours(image, well(), legend="appendix23")
        self.assertAlmostEqual(ore["top_depth_m"],30,delta=1)
        self.assertAlmostEqual(ore["bottom_depth_m"],58,delta=1)
        # Продолжающийся через всю скважину оттенок породы не связывает контуры.
        image[:28] = image[61:] = (216,226,250)
        self.assertEqual(len(ore_contours(image, well(), legend="appendix23")), 2)
