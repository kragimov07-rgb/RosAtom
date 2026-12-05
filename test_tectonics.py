import unittest
from pathlib import Path

import cv2
import numpy as np

from section_tectonics import BRECCIA, CATACLASIS, clean_tectonic_patch, detect_tectonics


class TectonicOverlayTest(unittest.TestCase):
    def test_sand_ornament_survives_removal_of_fracture_symbols(self):
        image=np.full((320,410,3),255,np.uint8)
        sand=np.full_like(image,255)
        for y in range(10,310,16):
            for x in range(10,400,20):
                cv2.circle(sand,(x,y),1,(100,100,100),-1)
        image[:]=sand
        axis=lambda y:round(286-.5*y)
        for y in range(12,293,20):
            for dx in (0,40):
                cv2.line(image,(axis(y)+dx,y),(axis(y+12)+dx,y+12),(15,15,15),2)
            x=axis(y)+21
            cv2.polylines(image,[np.int32([[x-4,y+6],[x,y-2],[x+4,y+6]])],True,(105,105,105),1)
        well={"mouth_px":[211,10],"bottom_px":[211,308]}
        zone,=detect_tectonics(image,well,"appendix17")
        self.assertEqual(zone["name"],BRECCIA)
        self.assertAlmostEqual(zone["top_y_px"],150,delta=4)
        self.assertAlmostEqual(zone["bottom_y_px"],230,delta=4)
        clean,(left,top,right,bottom)=clean_tectonic_patch(image,[0,0,410,320],[zone],return_box=True)
        self.assertTrue(np.array_equal(clean,sand[top:bottom,left:right]))
        self.assertGreater(np.count_nonzero(clean<200),50)
        self.assertLess(clean.shape[1],image.shape[1])
        self.assertEqual(detect_tectonics(image,well,"appendix30"),[])
        self.assertEqual(detect_tectonics(sand,well,"appendix17"),[])

    def test_triangles_of_tuff_breccia_without_zone_boundaries(self):
        patch=np.full((140,320,3),255,np.uint8)
        for y in range(15,120,23):
            for x in range(10,300,42):
                cv2.polylines(patch,[np.int32([[x,y+8],[x+4,y],[x+9,y+8]])],True,(25,25,25),1)
                cv2.ellipse(patch,(x+22,y+6),(6,6),0,20,280,(25,25,25),1)
        self.assertEqual(detect_tectonics(patch,{"mouth_px":[150,4],"bottom_px":[150,135]},"appendix17"),[])

    def test_only_tectonic_symbols_leave_no_host_prediction(self):
        from section_synthetic_model import predict_synthetic
        image=np.full((45,30,3),255,np.uint8)
        for x,y in ((8,11),(20,21),(11,34)):
            cv2.polylines(image,[np.int32([[x-3,y+3],[x,y-3],[x+3,y+3]])],True,(90,90,90),1,cv2.LINE_AA)
        zone={"kind":"tectonic","symbol":"triangle","symbol_size_px":8,
              "borders_px":[[35,30,10,170],[119,30,90,170]]}
        clean,box=clean_tectonic_patch(image,[40,80,70,125],[zone],return_box=True)
        self.assertEqual(box,[40,80,70,125])
        self.assertIsNone(predict_synthetic(clean,"appendix17"))


@unittest.skipUnless(Path(__file__).with_name("17363.pdf").is_file(),"Архив 17363 отсутствует")
class ArchiveTectonicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from section_source import read_sheet
        cls.sheet=read_sheet(Path(__file__).with_name("17363.pdf"),18,4500)

    def test_independent_tectonic_and_rock_ornaments_on_page_18(self):
        def find(x,top,bottom):
            return detect_tectonics(self.sheet,{"mouth_px":[x,top],"bottom_px":[x,bottom]},"appendix17")
        basalt_belt,=find(496,276,765)
        self.assertEqual(basalt_belt["name"],BRECCIA)
        self.assertLess(basalt_belt["top_y_px"],640)
        self.assertGreater(basalt_belt["bottom_y_px"],680)
        cataclasis,=find(2399,423,922)
        self.assertEqual(cataclasis["name"],CATACLASIS)
        self.assertLess(cataclasis["top_y_px"],810)
        self.assertGreater(cataclasis["bottom_y_px"],825)
        self.assertEqual(find(996,258,1018),[])

