import unittest

import cv2
import numpy as np

from section_cv import contact_candidates


class ContactTest(unittest.TestCase):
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
