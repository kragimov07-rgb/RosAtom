import unittest
from unittest.mock import patch

import cv2
import numpy as np

from section_cv import NumericReading, detect_profile, label_candidates, offsets_below_tick, read_offset_footer, recover_depth, recover_water, trace_labeled_trunk


class StemTest(unittest.TestCase):
    def test_arrow_annotation_can_correct_a_wide_water_reading(self):
        image = np.full((230,200,3),255,np.uint8)
        cyan = (220,195,0)
        cv2.putText(image, '14.0', (51,93), cv2.FONT_HERSHEY_SIMPLEX, .43, cyan, 1)
        cv2.line(image,(51,96),(92,96),cyan,1)
        cv2.line(image,(92,96),(92,113),cyan,1)
        cv2.line(image,(83,113),(111,113),cyan,1)
        original = dict(mouth_px=[111,40],bottom_px=[111,210],depth_m=35,water_depth_m=14.4)
        well = dict(original,ocr_text={})
        with patch('section_cv.read_decimal_line',return_value=NumericReading('14.0','OCR')):
            recover_water(image,None,well)
            self.assertEqual(well['water_depth_m'],14.)
            self.assertIn('стрелкой', well['ocr_text']['water_depth_m'].method)
            image[98:112,:,:] = 255
            well = dict(original,ocr_text={})
            recover_water(image,None,well)
            self.assertEqual(well['water_depth_m'],14.4)

    def test_selected_profile_translates_surface_marker_with_well(self):
        image = np.full((300, 400, 3), 255, np.uint8)
        detected = dict(number="7", mouth_px=[55, 30], surface_marker_px=[55, 30],
                        bottom_px=[55, 180], elevation_m=120, depth_m=30,
                        water_depth_m=4, water_label_y=50, ocr_text={})
        def find_well(crop, engine, wells, lines):
            wells.append(detected)
        with patch("section_cv.detect_trunks", return_value=[]), \
                patch("section_cv.inclined_candidates", return_value=[]), \
                patch("section_cv.recover_by_label", side_effect=find_well), \
                patch("section_cv.refine_symbols"), patch("section_cv.contact_candidates", return_value=[80]):
            well, = detect_profile(image, None, [100, 25, 350, 260])
        self.assertEqual(well["surface_marker_px"], [155, 55])
        self.assertEqual(well["surface_marker_px"], well["mouth_px"])
        self.assertEqual(well["bottom_px"], [155, 205])
        self.assertEqual(well["contact_candidates_px"], [105])

    def test_fragmented_grid_cross_next_to_footer(self):
        image = np.full((500,220,3),255,np.uint8)
        cv2.line(image,(110,30),(110,155),(0,0,0),1)
        cv2.line(image,(99,155),(121,155),(0,0,0),1)
        # Three glyphs and a decimal point; the two thin strokes on the right belong to a grid cross.
        for x in (74,87,107):
            cv2.rectangle(image,(x,167),(x+8,183),(0,0,0),2)
        cv2.rectangle(image,(99,181),(101,183),(0,0,0),-1)
        for x in (120,135):
            cv2.line(image,(x,174),(x+10,174),(0,0,0),1)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        ordinary = offsets_below_tick(gray,110,155,23)
        isolated = offsets_below_tick(gray,110,155,23,remove_grid=True)
        self.assertEqual(len(isolated),1)
        self.assertGreater(ordinary[0][2],isolated[0][2]+10)
        self.assertGreaterEqual(isolated[0][0]+isolated[0][2],116)

        def read_row(engine, source, box, identifier):
            return NumericReading("15,00","OCR") if box[2] == isolated[0][2] else None
        well = dict(mouth_px=[110,30], bottom_px=[110,184], depth_m=None, ocr_text={})
        with patch("section_cv.recognize_numbers",return_value=[]), patch("section_cv.read_decimal_line",return_value=None), \
                patch("section_cv.read_header_line",side_effect=read_row):
            recover_depth(image,None,well,.12)
            self.assertIsNone(well["depth_m"])
            recover_depth(image,None,well,.24,170,try_grid=True)
            self.assertIsNone(well["depth_m"])
            recover_depth(image,None,well,.12,170,try_grid=True)
        self.assertEqual((well["depth_m"],well["bottom_px"]),(15.0,[110,155]))
        value = well["ocr_text"]["depth_m"]
        self.assertEqual((str(value),value.raw),("15.00","15,00"))
        self.assertIn("сетки",value.method)

    def test_underlined_header_with_gap_at_decimal(self):
        image=np.full((220,230,3),255,np.uint8)
        # Two groups separated by a decimal gap have different centres from the number.
        cv2.rectangle(image,(77,28),(125,43),(0,0,0),1)
        cv2.line(image,(76,46),(126,46),(0,0,0),1)
        cv2.rectangle(image,(56,55),(105,72),(0,0,0),1)
        cv2.rectangle(image,(117,55),(145,72),(0,0,0),1)
        self.assertFalse(list(label_candidates(image,[])))
        self.assertEqual(len(list(label_candidates(image,[],13))),1)
        image[46,:,:]=255
        image[43,78:125,:]=255
        self.assertFalse(list(label_candidates(image,[],13)))

    def test_offset_depth_correction_keeps_printed_punctuation(self):
        well=dict(mouth_px=[90,30],bottom_px=[90,230],depth_m=4.8,ocr_text={'depth_m':'04.8'})
        image=np.zeros((300,200,3),np.uint8)
        readings=[(NumericReading('104,80','OCR'),78,245,.87)]
        with patch('section_cv.recognize_numbers', return_value=readings):
            self.assertFalse(read_offset_footer(image,None,well,.1))
            self.assertTrue(read_offset_footer(image,None,well,.524))
        self.assertEqual(well['ocr_text']['depth_m'],'104.80')
        self.assertEqual(well['ocr_text']['depth_m'].raw,'104,80')
        self.assertEqual(NumericReading('0073','OCR'),'0073')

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
