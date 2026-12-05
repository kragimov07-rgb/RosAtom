import unittest
from unittest.mock import patch

import cv2
import numpy as np

from section_geology import automatic_floors
from section_legend_evidence import _pattern, check_texture_votes


class InferenceRevisionTest(unittest.TestCase):
    def test_local_group_of_dots_does_not_override_the_surrounding_hatch(self):
        image = np.full((90,320,3),255,np.uint8)
        for y in (16,45,73):
            for x in range(10,290,40):
                cv2.line(image,(x,y),(x+18,y),(25,25,25),1)
        for x in (132,141,150):
            for y in (29,36):
                cv2.rectangle(image,(x-1,y-1),(x+1,y+1),(25,25,25),-1)
        self.assertIn("точки", _pattern(image)[0])
        self.assertNotIn("точки", _pattern(image,require_separation=True)[0])
        votes = {"штрихи":.40,"штрихи с точками":.20}
        self.assertEqual(check_texture_votes(image,"unused",votes),(votes,()))

    def test_short_lens_branch_can_end_before_the_long_trace(self):
        image = np.full((550,3200,3),255,np.uint8)
        well = {"mouth_px":[1000,30],"bottom_px":[1000,510],"contact_candidates_px":[203]}
        cv2.line(image,(968,201),(1260,217),(0,0,0),2,cv2.LINE_AA)
        found = automatic_floors(image,well,"appendix13")
        self.assertEqual(len(found),1)
        self.assertAlmostEqual(found[0],203,delta=1)

    def test_geological_line_can_cross_a_printed_datum_at_the_well(self):
        image = np.full((300,1000,3),255,np.uint8)
        well = {"mouth_px":[500,20],"bottom_px":[500,280],"contact_candidates_px":[145,201],
                "height_references":[{"line_px":[0,145,999,145]}]}
        cv2.line(image,(0,145),(999,145),(15,15,15),1,cv2.LINE_AA)
        cv2.line(image,(500,203),(850,183),(75,75,75),2,cv2.LINE_AA)
        self.assertEqual(automatic_floors(image,well,"appendix30"),[])
        cv2.line(image,(0,75),(999,215),(30,30,30),1,cv2.LINE_AA)
        floors = automatic_floors(image,well,"appendix30")
        self.assertEqual(len(floors),1)
        self.assertAlmostEqual(floors[0],145,delta=1)

    def test_recurring_closed_sign_survives_an_ambiguous_texture_vote(self):
        image = np.full((96,275,3),255,np.uint8)
        for x in range(10,250,42):
            cv2.polylines(image,[np.int32([[x,28],[x+7,15],[x+15,28]])],True,(30,30,30),1)
            cv2.ellipse(image,(x+13,68),(7,7),0,20,292,(30,30,30),1)
        counts, _ = _pattern(image)
        self.assertEqual(set(counts), {"треугольные знаки","открытые знаки"})
        catalog = {"дуги":[({"открытые знаки":2},None)],"смесь":[(counts,None)]}
        votes = {"дуги":.41,"смесь":.37}
        with patch("section_legend_evidence._legend_patterns",return_value=catalog):
            checked, evidence = check_texture_votes(image,"legend",votes)
            self.assertEqual(checked,{"смесь":.37})
            self.assertTrue(evidence)
            self.assertEqual(check_texture_votes(image,"legend",{"дуги":.70,"смесь":.10})[0],{"смесь":.10})
            self.assertEqual(check_texture_votes(image,"legend",{"дуги":.95,"смесь":.01})[0]["дуги"],.95)
            self.assertEqual(check_texture_votes(image[:10],"legend",votes),(votes,()))
        self.assertEqual(votes,{"дуги":.41,"смесь":.37})

    def test_round_holes_cannot_promote_a_weak_second_choice(self):
        image = np.full((80,240,3),255,np.uint8)
        for x in range(20,220,40):
            cv2.circle(image,(x,22),8,(30,30,30),1)
            cv2.ellipse(image,(x,56),(8,8),0,20,292,(30,30,30),1)
        counts, _ = _pattern(image,require_separation=True)
        self.assertEqual(set(counts), {"замкнутые знаки","открытые знаки"})
        catalog = {"дуги":[({"открытые знаки":2},None)],"смесь":[(counts,None)]}
        votes = {"дуги":.70,"смесь":.10}
        with patch("section_legend_evidence._legend_patterns",return_value=catalog):
            self.assertEqual(check_texture_votes(image,"legend",votes),(votes,()))
