import unittest

import cv2
import numpy as np

from section_cv import contact_candidates
from section_calibration import apply_profile_calibration, vertical_scale
from section_geology import without_horizon_candidates


class ContactTest(unittest.TestCase):
    def test_short_continuous_contact_survives_without_hatch_dashes_or_datum(self):
        from section_beds import traced_floors
        image = np.full((565, 3700, 3), 255, np.uint8)
        well = dict(mouth_px=[300, 60], bottom_px=[300, 545],
                    height_references=[dict(line_px=[50, 320, 3600, 320])])
        cv2.line(image,(300,60),(300,545),(0,0,0),1)
        for x in range(230,390,19):
            cv2.line(image,(x,180),(x+8,180),(75,75,75),1)
        cv2.line(image,(232,280),(359,280),(70,70,70),1)
        cv2.line(image,(50,320),(3600,320),(70,70,70),1)
        self.assertEqual(traced_floors(image,well,[180,280,320]), [280])

    def test_symmetric_thick_boundary_is_measured_at_center(self):
        image = np.full((220, 280, 3), 255, np.uint8)
        line = (140, 20, 140, 200)
        cv2.line(image, line[:2], line[2:], (0, 0, 0), 1)
        cv2.line(image, (0, 116), (279, 116), (70, 70, 70), 5, cv2.LINE_AA)
        found = contact_candidates(image, line)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0], 116, delta=0.6)

    def test_signed_horizon_without_surface_can_only_exclude_a_floor(self):
        well = {
            "number": "70", "mouth_px": [240, 32], "bottom_px": [240, 180],
            "depth_m": None, "elevation_m": 116.0, "contact_candidates_px": [85.5, 120],
            "height_references": [{
                "observed_mouth_px": [240, 32], "surface_y_px": None, "line_px": [10, 86, 720, 86],
                "y_at_mouth_x_px": 86, "z_m": 100.0,
            }],
        }
        apply_profile_calibration([well])
        self.assertIsNone(vertical_scale(well))
        self.assertEqual(without_horizon_candidates(well), [120])

    def test_intersections_follow_the_inclined_well(self):
        image = np.full((300,300,3),255,np.uint8)
        line = (130,12,154,270)
        cv2.line(image,line[:2],line[2:],(0,0,0),2)
        cv2.line(image,(0,65),(299,125),(80,80,80),1,cv2.LINE_AA)
        cv2.line(image,(0,175),(299,175),(90,90,90),1,cv2.LINE_AA)
        cv2.line(image,(0,148),(299,148),(255,155,0),2,cv2.LINE_AA)
        observed = contact_candidates(image,line)
        first = (65+.2*(130-12*24/258))/(1-.2*24/258)
        self.assertEqual(len(observed),2)
        self.assertAlmostEqual(observed[0],first,delta=2)
        self.assertAlmostEqual(observed[1],175,delta=2)

    def test_very_short_and_empty_views(self):
        image = np.full((30,30,3),255,np.uint8)
        self.assertEqual(contact_candidates(image,(0,2,1,7)),[])
        self.assertEqual(contact_candidates(image,(0,2,3,28)),[])
