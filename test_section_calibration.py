import unittest

from section_calibration import HORIZON_SOURCE, apply_profile_calibration, parse_horizon_label, vertical_scale
from section_export import measure_well
from section_geology import without_horizon_candidates


def example(number, x, depth):
    return {
        "number": number, "depth_m": depth, "elevation_m": 120.0,
        "mouth_px": [x, 20], "bottom_px": [x, 220],
        "contacts": [{"y": 120, "lithology": "Алевриты"}],
    }


class CalibrationTest(unittest.TestCase):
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
