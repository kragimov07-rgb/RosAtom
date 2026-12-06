import unittest
from pathlib import Path

import cv2
import numpy as np

from section_beds import _colored_annotations, traced_floors
from section_color_contacts import _printed_line, confirmed_color_floors


class ColorContactTest(unittest.TestCase):
    @unittest.skipUnless(Path(__file__).with_name("17435.pdf").is_file(),"Архив 17435 отсутствует")
    def test_faint_dotted_and_overprinted_contacts_on_sheet_two(self):
        from section_source import read_sheet

        image = read_sheet(Path(__file__).with_name("17435.pdf"),2,4500)
        cases = [
            ([394,224],[393,717],[270.4,404.2,562.8,615.8,659.9],
             [{"kind":"geochemical","top_y_px":662.5,"bottom_y_px":680.5}],682.5),
            ([3448,204],[3448,635],[276.8,344.2,602.6],[],554.3),
        ]
        for mouth,bottom,known,overlays,expected in cases:
            with self.subTest(mouth=mouth):
                well = {"mouth_px":mouth,"bottom_px":bottom}
                found = confirmed_color_floors(image,well,"appendix22",known,overlays)
                self.assertEqual(len(found),len(known)+1)
                self.assertAlmostEqual(next(v for v in found if v not in known),expected,delta=1)

    def test_neutral_ink_on_yellow_and_colored_logging_curve(self):
        image = np.full((60,180,3),(195,250,250),np.uint8)
        image[16:19,10:36] = (148,190,190)
        image[29:32,10:36] = (220,152,85)
        image[41:44,10:36] = (90,150,225)
        marked = _colored_annotations(image,image.max(axis=2))
        self.assertFalse(marked[17,20])
        self.assertTrue(marked[30,20])
        self.assertTrue(marked[42,20])
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        gray3 = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        self.assertFalse(_colored_annotations(gray3,gray).any())

    def test_step_in_background_and_one_sided_line_do_not_confirm_contact(self):
        image = np.full((190,300,3),255,np.uint8)
        image[90:] = (170,226,240)
        well = {"mouth_px":[150,14],"bottom_px":[150,170]}
        rows = [{"kind":"geochemical","top_y_px":90,"bottom_y_px":170}]
        self.assertFalse(_printed_line(image,well,90))
        image[90,151:] = 110
        self.assertFalse(_printed_line(image,well,90))
        self.assertEqual(confirmed_color_floors(image,well,"appendix17",[136],rows),[136])

    def test_same_repeating_host_on_both_sides_of_a_printed_color_edge(self):
        image = np.full((200,520,3),255,np.uint8)
        image[100:] = (195,250,250)
        for y in range(10,185,17):
            for x in range(12,510,21):
                ink = (100,100,100) if y<100 else (85,109,109)
                cv2.line(image,(x,y),(x+6,y),ink,1)
                cv2.line(image,(x,y),(x,y+6),ink,1)
        image[100] = 90
        well = {"mouth_px":[260,14],"bottom_px":[260,184]}
        self.assertTrue(_printed_line(image,well,100))
        self.assertTrue(traced_floors(image,well,[100]))
        rows = [{"kind":"geochemical","top_y_px":100,"bottom_y_px":184}]
        self.assertEqual(confirmed_color_floors(image,well,"appendix17",[],rows),[])

    @unittest.skipUnless(Path(__file__).with_name("17363.pdf").is_file(),"Архив 17363 отсутствует")
    def test_7790_original_sheet_colored_tuff_breccia_between_basalts(self):
        from section_geochemistry import geochemical_intervals
        from section_geology import classify_floors
        from section_source import read_sheet
        from section_tectonics import detect_tectonics

        image = read_sheet(Path(__file__).with_name("17363.pdf"),18,4500)
        well = {"mouth_px":[496,283],"bottom_px":[494,762]}
        key = "appendix17"
        well["overlays"] = geochemical_intervals(image,well,key)+detect_tectonics(image,well,key)
        well["overlay_legend"] = key
        supplied = [410.1,495.2]
        floors = confirmed_color_floors(image,well,key,supplied,well["overlays"])
        self.assertEqual(len(floors),3)
        self.assertAlmostEqual(floors[0],374,delta=1)
        self.assertEqual(floors[1:],supplied)
        names = [c["lithology"] for c in classify_floors(image,well,floors,key,"auto")]
        self.assertTrue(names[0].startswith("Базальты массивные"))
        self.assertTrue(names[1].startswith("Туфобрекчии"))
        self.assertTrue(names[2].startswith("Базальты крупнопористые"))
