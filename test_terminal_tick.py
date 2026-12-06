import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from axcore.wells import terminal_tick
from axcore.collar import collar_markers
from axcore.terminal import terminal_from_collar
from section_source import read_sheet


class TerminalTickTest(unittest.TestCase):
    def test_a_bar_without_depth_does_not_lock_out_horizon_calibration(self):
        from section_cv import detect_profile
        image = np.full((300,160,3),255,np.uint8)
        provisional = [81,211]
        def find_well(image, engine, wells, lines):
            wells.append(dict(number="1231",mouth_px=[80,30],bottom_px=[84,160],
                              depth_m=None,elevation_m=1200.,ocr_text={},water_label_y=None))
        def tentative(image, engine, well):
            well["_unlabeled_tick"] = provisional
        with patch("section_cv.recover_by_label",side_effect=find_well), \
                patch("section_cv.refine_symbols",side_effect=tentative),patch("section_cv.recover_depth"), \
                patch("section_cv.recover_water"),patch("section_cv.terminal_tick",return_value=None):
            well, = detect_profile(image,None)
        self.assertEqual(well["bottom_px"],provisional)
        self.assertNotIn("bottom_tick_px",well)

    def test_upward_and_downward_triangles_require_an_axis(self):
        image = np.full((280,440,3),255,np.uint8)
        cv2.line(image,(0,65),(439,65),(89,89,89),1,cv2.LINE_AA)
        for x, apex_up, with_axis in [(75,True,True),(174,False,True),(310,True,False)]:
            outline = [[x-5,65],[x,50],[x+5,65]] if apex_up else [[x-5,50],[x,65],[x+5,50]]
            cv2.polylines(image,[np.int32(outline)],True,(25,25,25),1,cv2.LINE_AA)
            if with_axis:
                cv2.line(image,(x,65),(x+9,230),(72,72,72),1,cv2.LINE_AA)
        self.assertEqual(collar_markers(image),[(75,65),(174,65)])

    def test_archived_collars_and_caps_on_third_sheet(self):
        root = Path(__file__).parent
        image = read_sheet(root/"17363.pdf",3,4500)
        markers = collar_markers(image)
        with (root/"validation"/"wells_17363_p03.csv").open() as stream:
            for row in csv.DictReader(stream):
                with self.subTest(well=row["number"]):
                    x = int(row["collar_x_px"])
                    y = int(row["collar_y_px"])
                    expected = int(row["tick_y_px"])
                    nearby = [p for p in markers if abs(p[0]-x)<=2 and abs(p[1]-y)<=3]
                    self.assertEqual(len(nearby),1)
                    tick = terminal_from_collar(image,nearby[0],(x+10,1000))
                    self.assertIsNotNone(tick)
                    self.assertAlmostEqual(tick[0],x,delta=2)
                    self.assertAlmostEqual(tick[1],expected,delta=2)

    def test_small_offset_footers_including_the_pair_next_to_faults(self):
        from rapidocr_onnxruntime import RapidOCR
        from section_cv import read_tick_depth
        image = read_sheet(Path(__file__).with_name("17363.pdf"),3,4500)
        engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        for x,y,span,answer in [(235,790,398,"133.6"),(267,678,288,"97.0"),(4339,857,589,"198.0")]:
            with self.subTest(tick=(x,y)):
                self.assertEqual(read_tick_depth(image,engine,(x,y),span),answer)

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
        self.assertIsNone(terminal_from_collar(image,(80,30),(80,215)))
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
