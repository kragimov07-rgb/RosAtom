import unittest
from pathlib import Path

import cv2
import numpy as np

from section_geochemistry import color_legends, geochemical_intervals


class GeochemistryTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 200, 3), 255, np.uint8)
        self.well = {"mouth_px":[100,8.5],"bottom_px":[104,94.25]}

    def test_fill_boundaries_are_independent_and_clip_to_the_well(self):
        yellow = (199,252,255)
        green = (225,247,242)
        self.image[:30] = yellow
        self.image[35:60] = green
        self.image[70:] = yellow
        cv2.line(self.image,(0,47),(199,47),(50,50,50),1)
        cv2.line(self.image,(100,8),(104,94),(20,20,20),1)
        found = geochemical_intervals(self.image,self.well,"appendix17")
        self.assertEqual([(r["top_y_px"],r["bottom_y_px"]) for r in found],
                         [(8.5,29.5),(34.5,59.5),(69.5,94.25)])
        self.assertEqual(found[1]["name"],"Полуокисленные, монтмориллонитизированные")
        self.assertEqual(found[1]["color_hex"],"#F2F7E1")
        self.assertIn("17363.pdf, стр. 2",found[1]["source"])

    def test_white_gray_ore_and_thin_colored_lines_are_not_background(self):
        for i,sample in enumerate(color_legends()["appendix17"]["exclusions"]):
            self.image[10+i*18:24+i*18] = sample["rgb"][::-1]
        self.image[56:57] = (199,252,255)
        self.image[:,92:94] = (199,252,255)
        self.assertEqual(geochemical_intervals(self.image,self.well,"appendix17"),[])

    def test_observed_color_keeps_meaning_from_current_legend(self):
        self.image[20:40] = (199,252,255)
        self.assertIn("лимонитизированные",geochemical_intervals(self.image,self.well,"appendix17")[0]["name"])
        self.assertIn("желтоцветные",geochemical_intervals(self.image,self.well,"appendix13")[0]["name"])
        self.assertEqual(geochemical_intervals(self.image,self.well,None),[])
        self.assertEqual(geochemical_intervals(self.image,self.well,"unknown"),[])

    def test_sloping_color_belt_crosses_axis_but_colored_stem_is_excluded(self):
        image = np.full((145,2400,3),255,np.uint8)
        well = {"mouth_px":[900,5],"bottom_px":[900,140]}
        pink = (247,240,255)
        for y in range(10,125):
            x = round(910 - .37*(y-45))
            image[y,x-8:x+9] = pink
        cv2.line(image,(900,5),(900,139),(60,60,60),2)
        result = geochemical_intervals(image,well,"appendix17")
        crossings = [r for r in result if r["top_y_px"]<70<r["bottom_y_px"]]
        self.assertEqual(len(crossings),1)
        self.assertEqual(crossings[0]["name"],"Окисленные, гидрогематитизированные")
        self.assertTrue(crossings[0]["review"])
        self.assertTrue(all(r["top_y_px"]>36 and r["bottom_y_px"]<107 for r in result))
        image[:] = 255
        image[10:125,897:904] = pink
        self.assertEqual(geochemical_intervals(image,well,"appendix17"),[])

    def test_very_similar_organic_swatch_is_not_the_blue_facies(self):
        legend = color_legends()["appendix30"]
        self.image[15:35] = legend["exclusions"][1]["rgb"][::-1]
        self.image[50:80] = legend["swatches"][0]["rgb"][::-1]
        result = geochemical_intervals(self.image,self.well,"appendix30")
        self.assertEqual(len(result),1)
        self.assertEqual((result[0]["top_y_px"],result[0]["bottom_y_px"]),(49.5,79.5))
        self.assertTrue(result[0]["review"])

    @unittest.skipUnless(Path(__file__).with_name("17363.pdf").is_file(), "Нет исходного архивного разреза")
    def test_two_visible_colors_and_uncolored_bands_on_original_section(self):
        from section_source import read_sheet

        image = read_sheet(Path(__file__).with_name("17363.pdf"),11,4500)
        measured = {"mouth_px":[318,177],"bottom_px":[318,427]}
        result = geochemical_intervals(image,measured,"appendix17")
        def at(y):
            return [r["name"] for r in result if r["top_y_px"]<y<r["bottom_y_px"]]
        self.assertEqual(at(390),["Полуокисленные, обеленные (каолинизированные)"])
        self.assertEqual(at(409),["Полуокисленные, хлоритизированные"])
        self.assertEqual(at(335),[])  # Серая полоса с органикой.
        self.assertEqual(at(423),[])  # Белый фон под голубовато-зелёной полосой.
