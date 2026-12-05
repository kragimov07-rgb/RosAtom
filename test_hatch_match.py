import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook

from section_export import export_workbook
from section_geology import hatch_contacts, refresh_hatch_contacts
from section_hatch_match import _cut, build_templates, match_symbols
from section_hatch_overlap import overlap_match, overlap_scores


class HatchMatchTest(unittest.TestCase):
    def test_partial_symbol_and_indistinguishable_legend_entries(self):
        dots = np.full((48,96),255,np.uint8)
        corners = dots.copy()
        for x in (8,36,64):
            for y in (5,30):
                cv2.circle(dots,(x+4,y+4),2,0,-1)
                cv2.line(corners,(x,y),(x+12,y),0,2)
                cv2.line(corners,(x,y),(x,y+11),0,2)
        patch = corners[3:12,4:91]
        matched = match_symbols(patch,build_templates([corners,dots],["Угол","Точка"]))
        self.assertEqual(matched.name,"Угол")
        ambiguous = match_symbols(patch,build_templates([corners,corners],["А","Б"]))
        self.assertEqual(ambiguous.margin,0)
        self.assertFalse(ambiguous.accepted)
        self.assertEqual(_cut(np.ones((20,10),np.uint8),12,.35).shape,(7,10))

    def test_empty_shapes_and_ambiguous_pixel_match_abstain(self):
        empty = np.full((48,96,3),255,np.uint8)
        self.assertIsNone(match_symbols(empty,build_templates([empty],["Пески"])).name)
        self.assertEqual(overlap_scores(empty,"appendix23"),{})
        self.assertFalse(overlap_match({"А":.8,"Б":.79}).accepted)
        self.assertTrue(overlap_match({"А":.7,"Б":.42}).accepted)

    def test_empty_interval_keeps_floor_and_exports_review_fields(self):
        image = np.full((140,220,3),255,np.uint8)
        well = {"mouth_px":[180,0],"bottom_px":[180,130],"number":"7351","depth_m":130,"elevation_m":1149.5}
        well["contacts"] = hatch_contacts(image,well,[100],"sample_xlsx","symbols")
        self.assertEqual(well["contacts"][0]["hatch_match"]["legend"],"appendix23")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.xlsx"
            export_workbook({"profiles":[{"name":"test","wells":[well]}]},path)
            book = load_workbook(path,read_only=True)
            try:
                sheet = book["Слои"]
                self.assertEqual(sheet["H2"].value,100)
                self.assertIsNone(sheet["F2"].value)
                self.assertEqual(sheet["J1"].value,"Кандидат по легенде")
                self.assertEqual(sheet["K2"].value,0)
            finally:
                book.close()

    def test_inserted_manual_floor_updates_neighbor_crop(self):
        image = np.full((120,220,3),255,np.uint8)
        well = {"mouth_px":[180,0],"bottom_px":[180,120]}
        contacts = hatch_contacts(image,well,[40,90],"appendix23","symbols")
        first_box = contacts[0]["hatch_match"]["region_px"]
        previous_top = contacts[1]["hatch_match"]["region_px"][1]
        manual = {"y":60,"lithology":"Ручная разметка"}
        contacts.append(manual)
        refresh_hatch_contacts(image,well,contacts)
        self.assertEqual(contacts[0]["hatch_match"]["region_px"],first_box)
        self.assertGreater(contacts[1]["hatch_match"]["region_px"][1],previous_top)
        self.assertEqual(manual,{"y":60,"lithology":"Ручная разметка"})
