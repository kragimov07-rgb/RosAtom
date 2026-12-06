import unittest
from unittest.mock import patch

import numpy as np

from section_cv import NumericReading, marked_header, recover_marked_wells


def reading(number, x, y):
    return NumericReading(number, "OCR"), x, y, .9


class MarkedWellTests(unittest.TestCase):
    def test_require_the_number_and_decimal_directly_above_the_same_triangle(self):
        image = np.full((120, 200, 3), 255, np.uint8)
        # A nearby well at x=128 has the same elevation. Do not mix the printed rows.
        upper = reading("1200", 100, 25)
        lower = reading("150.4", 128, 36)
        with patch("section_cv.recognize_numbers", return_value=[upper, lower]):
            self.assertIsNone(marked_header(image, None, 100, 50, 8))
        with patch("section_cv.recognize_numbers", return_value=[upper, lower, reading("1201", 128, 25)]):
            self.assertEqual(marked_header(image, None, 128, 50, 8)[1:], ("1201", "150.4"))

    def test_correct_doubtful_zero_only_when_reread_supports_it(self):
        readings = [reading("123Q", 100, 25), reading("123.0", 100, 36)]
        for reread, expected in [("1230", "1230"), ("1236", "123Q"), (None, "123Q")]:
            with self.subTest(reread=reread), patch("section_cv.recognize_numbers", return_value=readings), \
                    patch("section_cv.read_header_line", return_value=reread):
                self.assertEqual(marked_header(None, None, 100, 50, 8)[1], expected)

    def test_two_close_stems_with_equal_elevation_are_independent(self):
        wells = [dict(number="1230", elevation_m=130., mouth_px=[55, 55], ocr_text={})]
        def find_header(image, engine, x, y, h):
            if x == 108:  # an isolated triangle inside the drawing has no two-line label
                return None
            return 0., NumericReading("1230" if x<65 else "1231","OCR"), NumericReading("130.00","OCR")
        def label(engine, image, line, header_pair):
            return dict(number=header_pair[1], elevation_m=float(header_pair[2]),
                        mouth_px=list(line[:2]), bottom_px=list(line[2:]), ocr_text={})
        with patch("section_cv.collar_markers", return_value=[(55, 75, 8), (58, 96, 7), (84, 76, 8), (108, 99, 8)]), \
                patch("section_cv.marked_header", side_effect=find_header), \
                patch("section_cv.trace_labeled_trunk", return_value=(84, 76, 87, 215)), \
                patch("section_cv.well_labels", side_effect=label):
            recover_marked_wells(None, None, wells)
        self.assertEqual([w["number"] for w in wells], ["1230", "1231"])
        self.assertEqual([w["_confirmed_collar"] for w in wells], [[55,75], [84,76]])


if __name__ == "__main__":
    unittest.main()
