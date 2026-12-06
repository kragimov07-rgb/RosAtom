import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from openpyxl import load_workbook

from section_export import export_workbook
from section_intervals import parse_interval, reconcile_intervals
from section_ore import iter_ore_intervals


class OreIntervalsExportTests(unittest.TestCase):
    def test_suggest_replaces_old_lens_and_keeps_manual_intervals_after_repeating(self):
        from section_app import Workbench

        old = dict(top_depth_m=68.0, bottom_depth_m=68.5, category=">=0.01", source="Цветной контур, приложение 23")
        manual = dict(top_depth_m=20.0, bottom_depth_m=21.0, category="<0.01", source="Проверено пользователем")
        detected = dict(top_depth_m=68.15, bottom_depth_m=71.95, category=">=0.01",
                        source="Границы по подписи, бортовая категория по контуру приложения 23")
        app = Mock(busy=False, well=dict(number="7322",ore_intervals=[old,manual]), profile={}, project={})
        app.selected_legend.return_value = "appendix23"
        with patch("section_app.overlays_for_well", return_value=[]), \
                patch("section_app.suggestions", return_value=([],[detected])), \
                patch("section_app.classify_bottom_interval", return_value=None), \
                patch("section_app.messagebox.askyesno", return_value=True):
            Workbench.suggest(app)
            Workbench.suggest(app)
        self.assertEqual(len(app.well["ore_intervals"]), 2)
        self.assertIn(manual, app.well["ore_intervals"])
        self.assertIn(detected, app.well["ore_intervals"])

    def test_appendix23_deposit_cutoff_and_local_mean_survive_excel_export(self):
        assay = parse_interval("65.65-66.25-0.60-0.008-0.0045")
        contour = dict(top_depth_m=65.5, bottom_depth_m=66.51, category=">=0.01",
                       contour_top_y_px=943.0, contour_bottom_y_px=951.0)
        ore, = reconcile_intervals([assay], [contour], .127, legend="appendix23")
        self.assertEqual(ore["contour_top_y_px"], 943.0)
        self.assertEqual(ore["category"], ">=0.01")
        well = dict(number="7350", mouth_px=[1805,426], bottom_px=[1805,1242],
                    elevation_m=1158.7, depth_m=103.7, ore_intervals=[ore])
        project = dict(profiles=[dict(name="Разрез 1", wells=[well])])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"разрез.xlsx"
            export_workbook(project, path)
            book = load_workbook(path, read_only=True, data_only=True)
            try:
                sheet = book.active
                self.assertEqual(tuple(sheet[f"{c}2"].value for c in ("AN","AO","AP","AQ","AR")),
                                 (65.65,66.25,None,None,1))
                headers, row = book["Оруднение"].values
                actual = dict(zip(headers,row))
                self.assertEqual(actual["Содержание, %"], .008)
                self.assertEqual((actual["Кровля контура, м"], actual["Подошва контура, м"]), (65.5,66.51))
                self.assertEqual((actual["Абсолютная отметка кровли, м"], actual["Абсолютная отметка подошвы, м"]),
                                 (1093.05,1092.45))
                self.assertIn("Среднее содержание", actual["Пояснение к бортовой категории"])
            finally:
                book.close()

    def test_appendix23_matches_both_ends_and_preserves_a_real_conflict(self):
        assay = parse_interval("10.00-11.00-1.00-0.020-0.020")
        cases = [
            (dict(top_depth_m=9, bottom_depth_m=17, category=">=0.01"), 2),
            (dict(top_depth_m=11.05, bottom_depth_m=12.05, category=">=0.01"), 2),
            (dict(top_depth_m=10.05, bottom_depth_m=11.05, category="<0.01"), 1),
        ]
        for contour, expected in cases:
            with self.subTest(contour=contour):
                result = reconcile_intervals([assay], [contour], .13, legend="appendix23")
                self.assertEqual(len(result), expected)
                measured, = [r for r in result if "label_text" in r]
                self.assertIsNone(measured["category"])
                self.assertIn("review_issue", measured)
        low_assay = parse_interval("65.65-66.25-0.60-0.008-0.0045")
        red = dict(top_depth_m=65.50, bottom_depth_m=66.51, category=">=0.01")
        other_legend, = reconcile_intervals([low_assay], [red], .13, legend="appendix17")
        self.assertIsNone(other_legend["category"])
        invalid = parse_interval("65.65-66.25-0.60-0.008-0.4500")
        illegible, = reconcile_intervals([invalid], [red], .13, legend="appendix23")
        self.assertIsNone(illegible["category"])

    def test_confirming_an_inclined_well_contour_preserves_its_vertical_measurement(self):
        from section_app import Workbench

        interval = dict(top_depth_m=10, bottom_depth_m=12, category=None, source="Цветной контур, приложение 23",
                        review_issue="Сверить цвет")
        well = dict(mouth_px=[10,20], bottom_px=[80,120], elevation_m=100, depth_m=50, ore_intervals=[interval])
        app = Mock(busy=False, well=well)
        app.selected_record.return_value = ("ore_intervals", 0)
        with patch("section_app.simpledialog.askfloat", side_effect=[10,12]), \
                patch("section_app.messagebox.askyesnocancel", return_value=True):
            Workbench.edit_entry(app)
        checked, = iter_ore_intervals(well, .25)
        self.assertEqual((checked.top_elevation_m, checked.bottom_elevation_m), (90,88))
        self.assertEqual((checked.top_y_px, checked.bottom_y_px), (60,68))
        self.assertEqual(checked.category, ">=0.01")
        self.assertIsNone(checked.review_issue)
        self.assertEqual(interval["original_review_issue"], "Сверить цвет")

    def test_inclined_well_needs_vertical_calibration_for_absolute_elevation(self):
        well = dict(number="801", mouth_px=[10,20], bottom_px=[80,120], elevation_m=100, depth_m=50,
                    ore_intervals=[dict(top_depth_m=10, bottom_depth_m=12, category=None,
                                        contour_category=">=0.01", review_issue="Сверить цвет")])
        interval, = iter_ore_intervals(well)
        self.assertEqual((interval.top_y_px, interval.bottom_y_px), (40,44))
        self.assertEqual((interval.top_elevation_m, interval.bottom_elevation_m), (None,None))
        interval, = iter_ore_intervals(well, .25)
        self.assertEqual((interval.top_elevation_m, interval.bottom_elevation_m), (95,94))
        self.assertIsNone(interval.category)
        self.assertEqual(interval.review_issue, "Сверить цвет")

    def test_detail_links_respect_profile_and_no_truncation_or_fabricated_elevation(self):
        a = dict(number="007", mouth_px=[10,0], bottom_px=[11,100], depth_m=25)
        intervals = [dict(top_depth_m=i, bottom_depth_m=i+.25, category=">=0.01") for i in range(24)]
        project = dict(profiles=[
            dict(name="А", wells=[dict(a, ore_intervals=intervals[::-1])]),
            dict(name="Б", wells=[dict(a, elevation_m=100, ore_intervals=[
                 dict(top_depth_m=4, bottom_depth_m=5, category="<0.01")])]),
        ])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"ore.xlsx"
            export_workbook(project, path)
            book = load_workbook(path)
            try:
                sheet = book.active
                self.assertEqual((sheet["AN2"].value, sheet["AO2"].value), (0,.25))
                self.assertEqual(sheet["AR2"].value, 24)
                self.assertIn("Ещё 4", sheet["AS2"].value)
                self.assertEqual((sheet["AP3"].value, sheet["AQ3"].value), (4,5))
                self.assertEqual(sheet["AR3"].hyperlink.location, "'Оруднение'!A26")
                ore = book["Оруднение"]
                self.assertEqual(ore.max_row, 26)
                self.assertEqual(tuple(ore[f"{c}25"].value for c in "EF"), (23,23.25))
                self.assertIsNone(ore["P25"].value)
                self.assertEqual(ore["T25"].value, "Нет отметки устья")
                self.assertEqual(tuple(ore[f"{c}26"].value for c in "BPQ"), ("Б",96,95))
            finally:
                book.close()
