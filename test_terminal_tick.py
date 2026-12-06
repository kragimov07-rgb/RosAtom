import unittest
from pathlib import Path

import cv2
import numpy as np

from axcore.wells import terminal_tick
from section_source import read_sheet


class TerminalTickTest(unittest.TestCase):
    def test_sloping_axis_crosses_contacts_and_ends_before_the_footer(self):
        image = np.full((330, 200, 3), 255, np.uint8)
        mouth, foot = (76, 35), (86, 255)
        cv2.line(image, mouth, foot, (137, 137, 137), 1)
        cv2.line(image, (78, 255), (94, 255), (95, 95, 95), 1)
        cv2.line(image, (0, 218), (199, 218), (80, 80, 80), 1)
        ys = np.arange(36, 272)
        xs = np.rint(88 + (ys-35)/22 + 5*np.sin(ys/3)).astype(int)
        cv2.polylines(image, [np.int32(np.column_stack((xs,ys)))], False, (30,30,30), 1)
        cv2.putText(image, '47.2', (64, 283), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,0))
        for candidate in [(95, 232), (88, 275)]:
            with self.subTest(candidate=candidate):
                result = terminal_tick(image, mouth, candidate)
                self.assertIsNotNone(result)
                self.assertLessEqual(abs(result[0]-foot[0]), 1)
                self.assertEqual(result[1], foot[1])

    def test_horizontal_contact_and_colored_curve_do_not_make_a_footer(self):
        image = np.full((285, 200, 3), 255, np.uint8)
        cv2.line(image, (75,25), (85,279), (52,52,52), 1)
        cv2.line(image, (72,189), (94,189), (20,20,20), 1)
        cv2.line(image, (93,30), (100,188), (0,0,220), 2)
        cv2.line(image, (92,188), (107,188), (0,0,220), 2)
        self.assertIsNone(terminal_tick(image, (75,25), (92,187)))

    def test_short_gap_below_a_horizontal_stroke_is_not_the_bottom(self):
        image = np.full((330, 200, 3), 255, np.uint8)
        cv2.line(image, (80,30), (80,254), (70,70,70), 1)
        cv2.line(image, (67,188), (93,188), (40,40,40), 2)
        image[190:199,78:83] = 255
        cv2.line(image, (70,254), (90,254), (40,40,40), 1)
        self.assertEqual(terminal_tick(image, (80,30), (80,215)), (80,254))

    def test_archived_end_ticks_under_two_short_detections(self):
        source = Path(__file__).with_name('17435.pdf')
        image = read_sheet(source, 12, 4500)
        for mouth, previous, foot in [
                ((2142,273), (2142,763), (2133,777)),
                ((2583,263), (2573,694), (2581,720))]:
            with self.subTest(foot=foot):
                result = terminal_tick(image, mouth, previous)
                self.assertIsNotNone(result)
                self.assertLessEqual(abs(result[0]-foot[0]), 1)
                self.assertLessEqual(abs(result[1]-foot[1]), 1)

    def test_wide_archived_ticks_with_a_dot_and_crossing_diagonal(self):
        image = read_sheet(Path(__file__).with_name('17905.pdf'), 11, 3909)
        for mouth, previous, foot in [
                ((890,232), (910,865), (889,844)),
                ((3217,218), (3220,943), (3220,904))]:
            with self.subTest(foot=foot):
                result = terminal_tick(image, mouth, previous)
                self.assertIsNotNone(result)
                self.assertLessEqual(abs(result[0]-foot[0]), 2)
                self.assertLessEqual(abs(result[1]-foot[1]), 1)
