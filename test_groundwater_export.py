import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from section_export import export_workbook
from section_model import collect_columns
from section_water_level import resolve_water_level


def well(number, **values):
    return dict(number=number, mouth_px=[10,20], bottom_px=[14,120], depth_m=50,
                elevation_m=100, **values)


class GroundwaterExportTest(unittest.TestCase):
    def test_graphic_level_is_recalculated_and_persisted_without_replacing_the_ocr(self):
        a = well("701", water_depth_m=7, ocr_text={"water_depth_m": "7.0"},
                 groundwater=dict(status="detected", kind="curve", point_px=[11.6,60]))
        b = well("702", groundwater=dict(status="not_found"))
        profile = {"name":"Профиль", "wells":[a,b]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"water.xlsx"
            for collar, expected in ((100,80), (120,100)):
                a["elevation_m"] = collar
                export_workbook({"profiles":[profile]},path)
                book = load_workbook(path,read_only=True,data_only=True)
                try:
                    self.assertEqual(book.active["C1"].value,"Абсолютная отметка уровня подземных вод")
                    self.assertEqual(book.active["C2"].value,expected)
                    self.assertIsNone(book.active["C3"].value)
                    header, first, second = book["Проверка"].values
                    rec = dict(zip(header,first))
                    self.assertEqual(rec["Уровень подземных вод, м абс."],expected)
                    self.assertEqual(rec["Отметка по рисунку, м абс."],expected)
                    self.assertEqual(rec["Глубина до воды, м"],20)
                    self.assertEqual(rec["Исходная глубина до воды, м"],7)
                    self.assertEqual((rec["Уровень воды X, px"],rec["Уровень воды Y, px"]),(11.6,60))
                    self.assertIn("Пересечение",rec["Источник уровня воды"])
                    self.assertIn("расходится",rec["Статус уровня воды"])
                    self.assertIn("не определён",dict(zip(header,second))["Статус уровня воды"])
                finally:
                    book.close()
                self.assertEqual([c.water for c in collect_columns(profile,1)], [expected,None])
            self.assertEqual(a["water_depth_m"],7)

    def test_manual_value_precedence_and_zero(self):
        a = well("1", labels_reviewed=True, water_depth_m=0,
                 groundwater=dict(status="detected", kind="marker", point_px=[11,40]))
        self.assertEqual(resolve_water_level(a).elevation_m,100)
        a["water_depth_reviewed"] = False
        calculated = resolve_water_level(a)
        self.assertEqual(calculated.elevation_m,90)
        self.assertIn("указатель",calculated.source)
        a["water_depth_reviewed"] = True
        a["groundwater"]["status"] = "manual"
        self.assertEqual(resolve_water_level(a).elevation_m,90)
        a["water_depth_m"] = None
        self.assertEqual(resolve_water_level(a).elevation_m,90)

    def test_arrow_label_measures_depth_and_curve_measures_elevation_on_the_axis(self):
        a = well("701", water_depth_m=5, ocr_evidence={
            "water_depth_m": {"method": "Голубая подпись над стрелкой уровня воды", "normalized": "5.0"}},
            groundwater=dict(status="detected", kind="marker", point_px=[11,40]))
        a["elevation_m"] = 908
        marker_level = resolve_water_level(a)
        self.assertEqual(marker_level.elevation_m,903)
        self.assertIn("Подпись",marker_level.source)
        self.assertIn("расходится",marker_level.status)
        self.assertEqual(marker_level.point_px,(11,40))
        a["groundwater"]["kind"] = "curve"
        self.assertEqual(resolve_water_level(a).elevation_m,898)
        a["groundwater"]["kind"] = "marker"
        a["ocr_evidence"]["water_depth_m"]["normalized"] = "4.0"
        self.assertEqual(resolve_water_level(a).elevation_m,898)
        a["ocr_evidence"]["water_depth_m"]["normalized"] = "5.0"
        a["ocr_evidence"]["water_depth_m"]["method"] = "Числа на цветовой маске"
        self.assertEqual(resolve_water_level(a).elevation_m,898)

    def test_ambiguity_stale_geometry_and_off_axis_cannot_produce_a_graphic_height(self):
        a = well("2")
        for observed in (dict(status="ambiguous", point_px=[11,40]),
                         dict(status="detected", point_px=[22,40]),
                         dict(status="detected", point_px=[11,15]),
                         dict(status="detected", point_px=[11,40],geometry_px=[10,15,14,120])):
            a["groundwater"] = observed
            with self.subTest(observed=observed):
                value = resolve_water_level(a)
                self.assertIsNone(value.elevation_m)
                self.assertIsNone(value.point_px)
        a.update(water_depth_m=15,ocr_text={"water_depth_m":"15.0"})
        fallback = resolve_water_level(a)
        self.assertEqual(fallback.elevation_m,85)
        self.assertIn("подпись",fallback.source)

    def test_isolated_marker_label_with_empty_or_conflicting_project_depth(self):
        a = well("701", groundwater={
            "status":"detected", "kind":"marker", "point_px":[11,40],
            "label":{"depth_m":5.0, "raw_text":"5,0", "method":"Подпись у стрелки уровня воды", "label_y":25}})
        self.assertEqual(resolve_water_level(a).elevation_m,95)
        a["water_depth_m"] = 2
        level = resolve_water_level(a)
        self.assertEqual(level.elevation_m,95)
        self.assertIn("отличается",level.status)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"water.xlsx"
            export_workbook({"profiles":[{"name":"Тест","wells":[a]}]},path)
            book = load_workbook(path,read_only=True,data_only=True)
            try:
                header,row = book["Проверка"].values
                audit = dict(zip(header,row))
                self.assertEqual(book.active["C2"].value,95)
                self.assertEqual(audit["Отметка по рисунку, м абс."],90)
                self.assertEqual(audit["Исходная глубина до воды, м"],2)
                self.assertEqual(audit["Глубина по подписи у указателя, м"],5)
                self.assertEqual(audit["Подпись у указателя OCR"],"5,0")
            finally:
                book.close()
        a["water_depth_reviewed"] = True
        self.assertEqual(resolve_water_level(a).elevation_m,98)
        a["water_depth_reviewed"] = False
        a["groundwater"]["kind"] = "curve"
        self.assertEqual(resolve_water_level(a).elevation_m,90)
        a["depth_m"] = None
        self.assertEqual(resolve_water_level(a).elevation_m,95)
        del a["groundwater"]["label"]
        self.assertIsNone(resolve_water_level(a).elevation_m)

    def test_missing_scale_or_collar_and_signed_absolute_heights(self):
        a = well("3",groundwater=dict(status="detected",kind="curve",point_px=[11,50]))
        a.update(depth_m=None,elevation_m=0)
        level = resolve_water_level(a)
        self.assertIsNone(level.elevation_m)
        self.assertEqual(level.point_px,(11,50))
        self.assertIn("масштаб",level.status)
        self.assertEqual(resolve_water_level(a,.5).elevation_m,-15)
        a["elevation_m"] = None
        level = resolve_water_level(a,.5)
        self.assertIsNone(level.elevation_m)
        self.assertEqual(level.depth_m,15)
        self.assertIn("устья",level.status)
