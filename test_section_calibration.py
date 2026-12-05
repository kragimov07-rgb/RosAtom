import unittest
from unittest.mock import patch

import cv2
import numpy as np

from section_calibration import HORIZON_SOURCE, _horizon_extent, _triangle_surface, apply_profile_calibration, parse_horizon_label, vertical_scale
from section_export import measure_well
from section_geology import without_horizon_candidates


def example(number, x, depth):
    return {
        "number": number, "depth_m": depth, "elevation_m": 120.0,
        "mouth_px": [x, 20], "bottom_px": [x, 220],
        "contacts": [{"y": 120, "lithology": "Алевриты"}],
    }


class CalibrationTest(unittest.TestCase):
    def test_downward_collar_marker_needs_ground_on_both_sides(self):
        image = np.full((230,260),255,np.uint8)
        cv2.polylines(image,[np.int32([[124,88],[130,101],[136,88]])],True,70,1,cv2.LINE_AA)
        cv2.line(image,(130,101),(130,218),80,1,cv2.LINE_AA)
        self.assertIsNone(_triangle_surface(image,130,82,200))
        cv2.line(image,(130,101),(232,91),70,1,cv2.LINE_AA)
        self.assertIsNone(_triangle_surface(image,130,82,200))
        cv2.line(image,(28,111),(130,101),70,1,cv2.LINE_AA)
        self.assertAlmostEqual(_triangle_surface(image,130,82,200),101,delta=1)

    def test_interrupted_horizon_requires_visible_stroke_past_outer_well(self):
        ink = np.zeros((200, 500), np.uint8)
        ink[80, 10:450] = 1
        ink[20:160, 470] = 1
        mouths = [40, 470]
        self.assertIsNone(_horizon_extent(ink, 10, 449, 0, 80, mouths))
        ink[80, 470:490] = 1
        self.assertEqual(_horizon_extent(ink, 10, 449, 0, 80, mouths), (10, 470))
        self.assertIsNone(_horizon_extent(ink, 10, 400, 0, 80, mouths))

    def test_horizon_label_in_left_margin_keeps_full_sheet_coordinates(self):
        image = np.full((260, 640, 3), 255, np.uint8)
        cv2.line(image, (105, 130), (590, 130), (0, 0, 0), 1)
        image[110:121, 65:84] = 90
        wells = [example("01", 160, 40), example("02", 450, 40)]
        def read_margin(gray, start, y, width, engine):
            ys, xs = np.where(gray == 90)
            if len(xs):
                return 100, "Fop.100M", .99, [xs.min(), ys.min(), xs.max()+1, ys.max()+1]
        with patch("section_calibration._read_label", side_effect=read_margin):
            apply_profile_calibration(wells, image, object(), [100, 20, 600, 230], read_horizons=True)
        for well in wells:
            reference, = well["height_references"]
            self.assertEqual(reference["label_box_px"], [65, 110, 84, 121])
            self.assertAlmostEqual(reference["y_at_mouth_x_px"], 130)

    def test_signed_horizon_recovers_missing_depth_at_two_resolutions(self):
        for zoom in (1, 2):
            reference = example("01", 20, 40)
            target = example("02", 200, None)
            for well in (reference, target):
                well["mouth_px"] = [well["mouth_px"][0] * zoom, 19 * zoom]
                well["bottom_px"] = [well["bottom_px"][0] * zoom, 220 * zoom]
                well["contacts"][0]["y"] = 70 * zoom
                well["height_references"] = [{
                    "observed_mouth_px": list(well["mouth_px"]), "surface_y_px": 20 * zoom,
                    "line_px": [0, 120 * zoom, 250 * zoom, 120 * zoom],
                    "y_at_mouth_x_px": 120 * zoom, "z_m": 100.0, "label": "Fop.100M",
                }]
            apply_profile_calibration([reference, target])
            self.assertIsNone(target["depth_m"])
            self.assertEqual(target["scale_calibration"]["source"], HORIZON_SOURCE)
            self.assertAlmostEqual(vertical_scale(target), 0.2 / zoom)
            self.assertEqual(measure_well(target, None)[-1][0][0], 110)
            apply_profile_calibration([reference, target])
            self.assertEqual(measure_well(target, None)[-1][0][0], 110)
            target["height_references"][0]["y_at_mouth_x_px"] = 20 * zoom
            apply_profile_calibration([reference, target])
            self.assertIsNone(vertical_scale(target))

    def test_along_hole_length_needs_independent_vertical_scale(self):
        well = example("03", 20, 40)
        well["bottom_px"][0] = 135
        self.assertIsNone(measure_well(well, None)[-1][0][0])
        self.assertEqual(measure_well(well, 0.1)[-1][0][0], 110)

    def test_height_label_requires_prefix_and_unit(self):
        self.assertEqual(parse_horizon_label("Гор. −20 м".replace("−", "-")), -20)
        self.assertEqual(parse_horizon_label("Fop.1150M"), 1150)
        self.assertIsNone(parse_horizon_label("1150M"))
        self.assertIsNone(parse_horizon_label("Гор.1150"))

    def test_signed_horizon_excludes_only_nearest_candidate_on_stem(self):
        well = example("03", 20, 40)
        well["bottom_px"] = [100, 220]
        well["contact_candidates_px"] = [90, 119.5, 121.5, 126]
        self.assertEqual(without_horizon_candidates(well), well["contact_candidates_px"])
        well["height_references"] = [{"line_px": [0, 116, 150, 129]}]
        self.assertEqual(without_horizon_candidates(well), [90, 119.5, 126])
        self.assertEqual(well["contact_candidates_px"], [90, 119.5, 121.5, 126])

    def test_scale_source_and_precedence(self):
        target = example("03", 200, None)
        wells = [example("01", 20, 40.0), example("02", 100, 40.0), target]
        apply_profile_calibration(wells)
        self.assertEqual(target["scale_calibration"]["reference_wells"], ["01", "02"])
        self.assertIsNone(target["depth_m"])
        self.assertEqual(measure_well(target, None)[-1][0][0], 100)
        self.assertEqual(measure_well(target, 0.1)[-1][0][0], 110)
        target["depth_m"] = 20.0
        self.assertEqual(measure_well(target, None)[-1][0][0], 110)
        apply_profile_calibration(wells)
        self.assertNotIn("scale_calibration", target)

    def test_weak_or_inconsistent_support_clears_previous_estimate(self):
        reference = example("01", 20, 40.0)
        for extra in ([], [example("01", 100, 40)], [example("02", 21, 40)], [example("02", 100, 45)]):
            target = example("03", 220, None)
            target["scale_calibration"] = {"m_per_px": 0.2}
            apply_profile_calibration([reference, *extra, target])
            self.assertNotIn("scale_calibration", target)
            self.assertIsNone(measure_well(target, None)[-1][0][0])
