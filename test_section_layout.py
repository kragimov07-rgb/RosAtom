import unittest
from pathlib import Path

import cv2
import numpy as np

from section_layout import profile_regions, without_tables
from section_source import read_sheet


def graph(image, x, y, width, height):
    """A cross section with wavy, grayscale contacts and thin vertical bores."""
    for row in range(0, height, 6):
        points = [(x + dx, y + row + round(5 * np.sin(dx / 45))) for dx in range(width)]
        cv2.polylines(image, [np.array(points, np.int32)], False, (150, 150, 150), 1)
    for dx in (35, width // 2, width - 35):
        cv2.line(image, (x + dx, y - 10), (x + dx, y + height + 10), (75, 75, 75), 1)


class LayoutTest(unittest.TestCase):
    def test_numeric_grid_is_removed_but_stems_passing_through_contacts_survive(self):
        image = np.full((400, 600, 3), 255, np.uint8)
        for x in (40, 100, 160):
            cv2.line(image, (x, 30), (x, 180), (0, 0, 0), 1)
        for y in (70, 95, 120, 145):
            cv2.line(image, (40, y), (160, y), (0, 0, 0), 1)
        for x in (300, 360, 420, 480):
            cv2.line(image, (x, 200), (x, 352), (0, 0, 0), 1)
        for y in range(200, 353, 38):
            cv2.line(image, (300, y), (480, y), (0, 0, 0), 1)
            if y < 350:
                cv2.putText(image, '12.3', (368, y + 23), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0))
        clean = without_tables(image)
        self.assertTrue(np.all(clean[200:353, 300:481] == 255))
        np.testing.assert_array_equal(clean[:190], image[:190])
        self.assertEqual(int(image[225, 360, 0]), 0)

    def test_stacked_sections_keep_distinct_rows_even_at_same_x(self):
        image = np.full((490, 700, 3), 255, np.uint8)
        graph(image, 30, 45, 600, 95)
        graph(image, 30, 305, 550, 95)
        first, second = profile_regions(image)
        self.assertEqual(first[3], second[1])
        self.assertLess(150, first[3])
        self.assertLess(first[3], 295)
        self.assertEqual(first[:2], [0, 0])
        self.assertEqual(second[2:], [700, 490])

    def test_side_by_side_sections_and_one_unsplit_section(self):
        image = np.full((320, 900, 3), 255, np.uint8)
        graph(image, 25, 100, 325, 100)
        self.assertEqual(profile_regions(image), [None])
        redacted = image.copy()
        cv2.rectangle(redacted, (580, 180), (895, 315), (0, 0, 0), -1)
        self.assertEqual(profile_regions(redacted), [None])
        graph(image, 510, 75, 340, 130)
        left, right = profile_regions(image)
        self.assertEqual(left[2], right[0])
        self.assertLess(350, left[2])
        self.assertLess(left[2], 510)

    @unittest.skipUnless(Path(__file__).with_name("17435.pdf").is_file(), "Архив 17435 недоступен")
    def test_five_tables_under_five_bores_on_archive_17435_page_23(self):
        image = read_sheet(Path(__file__).with_name("17435.pdf"), 23, 4500)
        self.assertEqual(profile_regions(image), [None])
        clean = without_tables(image)
        # Measurements on a 1100-pixel-wide overview, well inside each printed grid.
        scale = image.shape[1] / 1100
        tables = [(53, 351, 168, 427), (212, 352, 319, 401), (430, 320, 519, 345),
                  (613, 269, 698, 323), (805, 213, 893, 248)]
        for box in tables:
            x, y, right, bottom = (round(value * scale) for value in box)
            self.assertLess(image[y:bottom, x:right].min(), 120, box)
            self.assertTrue(np.all(clean[y:bottom, x:right] == 255), box)
        # The upper drawing includes the five well heads and their trunks.
        np.testing.assert_array_equal(clean[:round(205 * scale)], image[:round(205 * scale)])


if __name__ == "__main__":
    unittest.main()
