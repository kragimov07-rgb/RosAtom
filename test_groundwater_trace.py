import csv
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from section_groundwater import find_groundwater_intersections
from section_source import read_sheet


ROOT = Path(__file__).parent
BLUE = (196, 146, 12)


def sheet():
    return np.full((300, 610, 3), 255, np.uint8)


def shaft(x, bottom_x=None):
    return dict(mouth_px=[x, 30], bottom_px=[x if bottom_x is None else bottom_x, 275])


def arrow(im, x, y):
    elbow = x + 17
    cv2.line(im, (x, y), (elbow, y), BLUE, 1)
    cv2.line(im, (elbow, y), (elbow, y-15), BLUE, 1)
    cv2.line(im, (elbow, y-15), (elbow+16, y-15), BLUE, 1)
    cv2.fillConvexPoly(im, np.int32([[elbow-4,y-8], [elbow+4,y-8], [elbow,y-1]]), BLUE)


class GroundwaterTraceTest(unittest.TestCase):
    def test_appendix23_curve_without_any_arrow(self):
        im = sheet()
        points = np.int32([[40,99], [150,105], [300,120], [480,123], [555,125]])
        cv2.polylines(im, [points], False, BLUE, 2)
        axis = shaft(300)
        hit, = find_groundwater_intersections(im, [axis], legend="appendix23")
        self.assertEqual(hit["kind"], "curve")
        self.assertAlmostEqual(hit["point_px"][1], 120, delta=1)
        for legend in (None, "appendix17"):
            self.assertEqual(find_groundwater_intersections(im, [axis], legend=legend), [None])

    def test_appendix23_unguided_curve_rejects_colored_fill_teeth_and_wrong_hue(self):
        im = sheet()
        cv2.rectangle(im, (35,75), (560,103), BLUE, -1)
        cv2.line(im, (32,155), (564,155), BLUE, 2)
        for x in range(40,560,16):
            cv2.line(im, (x,155), (x,149), BLUE, 2)
        cv2.line(im, (35,215), (560,215), (224,55,18), 2)
        self.assertEqual(find_groundwater_intersections(im, [shaft(300)], legend="appendix23"), [None])

    def test_arrow_identifies_curve_and_crossing_uses_inclined_shaft(self):
        im = sheet()
        cv2.line(im, (60, 100), (450, 139), BLUE, 2)
        arrow(im, 100, 104)
        wells = [shaft(100), shaft(220, 260), shaft(515)]
        first, second, absent = find_groundwater_intersections(im, wells, [30,10,570,285])
        self.assertEqual(first["kind"], "curve")
        self.assertAlmostEqual(first["point_px"][1], 104, delta=1)
        self.assertEqual(second["kind"], "curve")
        x, y = second["point_px"]
        self.assertAlmostEqual(y, 94+x*.1, delta=1)
        self.assertAlmostEqual(x, 220+(y-30)*40/245, delta=.2)
        self.assertLess(second["support_px"][0][0], x)
        self.assertGreater(second["support_px"][1][0], x)
        self.assertIsNone(absent)

    def test_two_arrows_without_long_curve_are_ambiguous(self):
        im = sheet()
        arrow(im, 100, 96)
        arrow(im, 100, 148)
        hit, = find_groundwater_intersections(im, [shaft(100)])
        self.assertEqual(hit["status"], "ambiguous")
        self.assertNotIn("point_px", hit)

    def test_no_interpolation_through_unmarked_gap_and_no_extrapolation(self):
        im = sheet()
        cv2.line(im, (38,96), (190,96), BLUE, 2)
        arrow(im, 100, 96)
        cv2.line(im, (260,96), (550,96), BLUE, 2)
        marked, in_gap, disconnected = find_groundwater_intersections(im, [shaft(100),shaft(221),shaft(400)])
        self.assertEqual(marked["kind"], "curve")
        self.assertIsNone(in_gap)
        self.assertIsNone(disconnected)

    def test_separate_platform_and_false_colored_features(self):
        im = sheet()
        arrow(im, 100, 67)
        cv2.rectangle(im, (30,148), (570,165), (240,210,120), -1)
        cv2.line(im, (18, 194), (580, 194), BLUE, 2)
        for x in range(25,579,20):
            cv2.line(im, (x,194), (x,187), BLUE, 1)
        first, second = find_groundwater_intersections(im, [shaft(100),shaft(400)])
        self.assertEqual(first["kind"], "marker")
        self.assertAlmostEqual(first["point_px"][1], 67, delta=1)
        self.assertLess(first["leader_px"][0][1], first["point_px"][1])
        self.assertIsNone(second)
        # У второго ствола даже случайное совпадение уровней в одном месте
        # не превращает зубчатую линию в водоносный горизонт по всему профилю.
        arrow(im, 400, 194)
        second, third = find_groundwater_intersections(im, [shaft(400),shaft(505)])
        self.assertEqual(second["kind"], "marker")
        self.assertIsNone(third)

    def test_hand_checked_archived_levels_and_negative_wells(self):
        # Эталоны сняты с исходных растров. На вход алгоритму поступают
        # только устье/забой и область профиля, без глубины или текста воды.
        with (ROOT/"validation/groundwater_visual.csv").open(encoding="utf-8-sig", newline="") as stream:
            controls = list(csv.DictReader(stream))
        cases = [
            ("Разрез_1.jpg", None, "work/well_geometry/sample.json"),
            ("17363.pdf", 18, "work/well_geometry/17363_p18.json"),
            ("17363.pdf", 3, None),
            ("полная 1 папка .pdf", 1, "work/well_geometry/full_sheet.json"),
            ("Папка 3.pdf", 7, "deliverables/validation/part3_p07.json"),
            ("Папка 3.pdf", 30, "deliverables/validation/part3_p30.json"),
        ]
        for source, page, geometry in cases:
            refs = [row for row in controls if row["source"] == source and row["page"] == str(page or "")]
            self.assertTrue(refs)
            image = read_sheet(ROOT/source, page, int(refs[0]["raster_width"]))
            self.assertEqual(image.shape[:2], (int(refs[0]["raster_height"]), int(refs[0]["raster_width"])))
            if geometry:
                project = json.loads((ROOT/geometry).read_text(encoding="utf-8-sig"))
                profiles = project["profiles"]
                sx = image.shape[1] / project["image_size_px"][0]
                sy = image.shape[0] / project["image_size_px"][1]
                if source == "полная 1 папка .pdf":
                    native = read_sheet(ROOT/source, page, project["pdf_max_dim"])
                    middle = profiles[1]
                    zero = next(w for w in middle["wells"] if w["number"] == "8564")
                    axes = {key:zero[key] for key in ("mouth_px", "bottom_px")}
                    measured, = find_groundwater_intersections(native, [axes], middle["bounds_px"])
                    self.assertIsNotNone(measured)
                    self.assertEqual(measured["kind"], "marker")
                    self.assertEqual(measured["point_px"], zero["mouth_px"])
                for profile in profiles:
                    if profile.get("bounds_px"):
                        x0,y0,x1,y1 = profile["bounds_px"]
                        profile["bounds_px"] = [round(x0*sx),round(y0*sy),round(x1*sx),round(y1*sy)]
                    for well in profile["wells"]:
                        for key in ("mouth_px", "bottom_px"):
                            x,y = well[key]
                            well[key] = [round(x*sx),round(y*sy)]
            else:
                with (ROOT/"validation/wells_17363_p03.csv").open() as stream:
                    wells = [dict(number=r["number"], mouth_px=[int(r["collar_x_px"]),int(r["collar_y_px"])],
                                  bottom_px=[int(r["collar_x_px"]),int(r["tick_y_px"])])
                             for r in csv.DictReader(stream)]
                profiles = [dict(wells=wells, bounds_px=None)]
            if page == 30:
                extra = json.loads((ROOT/"work/diagnostics/stems_p30.json").read_text(encoding="utf-8-sig"))
                for well in extra["wells"]:
                    if well["number"] in {"3175","7303"}:
                        profiles[0]["wells"].append(dict(number=well["number"], mouth_px=well["mouth"],
                                                         bottom_px=well["bottom"]))
                # У скважины 3174 линия проходит через x=1048. При такой
                # обрезке стрелка и её числовая подпись целиком справа за кадром.
                well = next(w for w in profiles[0]["wells"] if w["number"] == "3174")
                bounds = [550, 160, 1065, 1600]
                self.assertEqual(find_groundwater_intersections(image, [well], bounds), [None])
                hit, = find_groundwater_intersections(image, [well], bounds, legend="appendix23")
                self.assertEqual(hit["kind"], "curve")
                self.assertAlmostEqual(hit["point_px"][1], 715.5, delta=1)
            outputs = {}
            for profile in profiles:
                wells = profile["wells"]
                axes = [{key: well[key] for key in ("mouth_px","bottom_px")} for well in wells]
                legend = {"Разрез_1.jpg": "appendix23", "Папка 3.pdf": "appendix23",
                          "17363.pdf": "appendix17"}.get(source)
                hits = find_groundwater_intersections(image, axes, profile.get("bounds_px"), legend=legend)
                for well, hit in zip(wells, hits):
                    # Один номер в старой оцифровке содержит букву Q вместо нуля.
                    outputs[well["number"].replace("Q","0")] = hit
            for row in refs:
                with self.subTest(source=source, page=page, well=row["number"]):
                    hit = outputs[row["number"]]
                    if not row["water_y_px"]:
                        self.assertIsNone(hit)
                    else:
                        self.assertIsNotNone(hit)
                        expected = "curve" if row["visual_evidence"] == "water_curve" else "marker"
                        self.assertEqual(hit.get("kind"), expected)
                        self.assertAlmostEqual(hit["point_px"][1], float(row["water_y_px"]), delta=2)


if __name__ == "__main__":
    unittest.main()
