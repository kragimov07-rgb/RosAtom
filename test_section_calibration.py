import unittest

from section_calibration import apply_profile_calibration
from section_export import measure_well


def example(number, x, depth):
    return {
        "number": number, "depth_m": depth, "elevation_m": 120.0,
        "mouth_px": [x, 20], "bottom_px": [x, 220],
        "contacts": [{"y": 120, "lithology": "Алевриты"}],
    }


class CalibrationTest(unittest.TestCase):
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
