import unittest

from section_model import collect_columns, connections, coordinates


class SpatialModelTests(unittest.TestCase):
    def test_inclined_length_requires_independent_vertical_scale(self):
        well = dict(number="909",mouth_px=[10,20],bottom_px=[90,120],elevation_m=120,depth_m=40)
        self.assertIsNone(collect_columns({"wells":[well]}, 1)[0].bottom)
        self.assertEqual(collect_columns({"wells":[well],"vertical_m_per_px":.3}, 1)[0].bottom, 90)

    def test_registered_points_and_gap_in_repeat_surface(self):
        wells = []
        for i,plan in enumerate(([100,200],None,[120,192])):
            well = dict(number=str(i),mouth_px=[10*i,0],bottom_px=[10*i,100],
                        elevation_m=120,depth_m=25,water_depth_m=7,
                        contacts=[{"y":20,"lithology":"Песок"},{"y":35,"lithology":"Глина"},
                                  {"y":60,"lithology":"Песок"}])
            if plan:
                well["plan_px"] = plan
            wells.append(well)
        cols = collect_columns(dict(wells=wells),.5)
        self.assertEqual(coordinates(cols,True),[(0,0),None,(10,4)])
        self.assertEqual(coordinates(cols,False),[(0,0),(5,0),(10,0)])
        self.assertEqual(connections(coordinates(cols,True)),[])
        self.assertEqual((cols[0].head,cols[0].water,cols[0].bottom),(120,113,95))
        self.assertEqual(cols[1].boundary("Песок",1),115)
        self.assertEqual(cols[1].boundary("Песок",2),105)
        self.assertIsNone(cols[1].boundary("Глина",2))
