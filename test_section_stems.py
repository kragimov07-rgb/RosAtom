import unittest
from unittest.mock import patch

import cv2
import numpy as np

from section_cv import recover_depth, trace_labeled_trunk


class StemTest(unittest.TestCase):
    def test_header_anchor_recovers_a_faint_deviated_stem(self):
        image=np.full((420,270,3),255,np.uint8)
        cv2.line(image,(105,66),(116,342),(224,224,224),1)
        cv2.line(image,(110,205),(110,207),(255,255,255),5)
        cv2.line(image,(20,170),(255,170),(140,140,140),1)
        cv2.line(image,(110,342),(121,342),(220,220,220),1)
        result=trace_labeled_trunk(image,(79,28,58,16))
        self.assertIsNotNone(result)
        x,y,u,v=result
        self.assertLess(abs(x-105),6)
        self.assertLess(abs(y-66),18)
        self.assertLess(abs(u-116),7)
        self.assertLess(abs(v-342),25)

    def test_horizontal_lines_do_not_form_a_well(self):
        image=np.full((350,240,3),255,np.uint8)
        for y in range(60,300,30):
            cv2.line(image,(20,y),(220,y),(80,80,80),1)
        self.assertIsNone(trace_labeled_trunk(image,(88,18,60,15)))

    def test_dark_tick_inside_a_wide_gray_halo(self):
        image=np.full((280,200,3),255,np.uint8)
        cv2.rectangle(image,(88,190),(112,201),(200,200,200),-1)
        cv2.line(image,(100,41),(100,195),(70,70,70),1)
        cv2.line(image,(91,195),(109,195),(60,60,60),1)
        well=dict(mouth_px=[100,40],bottom_px=[100,207],depth_m=None,ocr_text={})
        with patch('section_cv.recognize_numbers', return_value=[('15.5',100,208,.98)]):
            recover_depth(image,None,well,.1)
            self.assertIsNone(well['depth_m'])
            recover_depth(image,None,well,.1,ink_threshold=170)
        self.assertEqual((well['depth_m'],well['bottom_px']),(15.5,[100,195]))
