import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from section_export import OVERLAY_SHEET, export_workbook


def records(sheet):
    headers, *rows = sheet.values
    return [dict(zip(headers, row)) for row in rows]


class OverlayExportTest(unittest.TestCase):
    def test_intervals_keep_their_own_boundaries_and_host_layers(self):
        geology = [{"y": 45, "lithology": "Песок"}, {"y": 75, "lithology": "Глина"}]
        well = {
            "number": "007", "mouth_px": [30, 25], "bottom_px": [30, 125], "elevation_m": 80,
            "depth_m": 50, "contacts": geology, "overlays": [
                {"kind": "geochemical", "name": "Восстановленные", "top_y_px": 45, "bottom_y_px": 90,
                 "source": "Цветовой образец из легенды", "review": False,
                 "color_hex": "#AADDEE", "legend_color_hex": "#A0DAEC"},
                {"kind": "tectonic", "name": "Дробление", "top_y_px": 35, "bottom_y_px": 55,
                 "source": "Знаки легенды", "review": True, "review_reason": "Неполный узор"},
                {"kind": "tectonic", "name": "Разлом", "top_y_px": 45, "bottom_y_px": 45,
                 "source": "Линейный знак", "review": True},
            ],
        }
        project = {"profiles": [{"name": "А", "wells": [well]}]}
        with tempfile.TemporaryDirectory() as location:
            path = Path(location)/"проверка.xlsx"
            export_workbook(project, path)
            book = load_workbook(path)
            try:
                self.assertEqual(book.active["AR2"].value, 0)
                self.assertIsNone(book.active["AR2"].hyperlink)
                self.assertTrue(all(book.active[c].value is None for c in ("AN2","AO2","AP2","AQ2","AS2","AT2")))
                self.assertEqual(book["Оруднение"].max_row, 1)
                self.assertEqual([book.active[c].value for c in ("D2","E2","F2","G2")],
                                 [70, "Песок", 55, "Глина"])
                sand, clay = records(book["Слои"])
                self.assertEqual(sand["Тектонические нарушения"], "Дробление\nРазлом")
                self.assertIsNone(sand["Геохимические типы осадков"])
                self.assertEqual(clay["Геохимические типы осадков"], "Восстановленные")
                entries = {row["Название по легенде"]:row for row in records(book[OVERLAY_SHEET])}
                crushed = entries["Дробление"]
                self.assertEqual(crushed["Скважина"], "007")
                self.assertEqual(crushed["Слои и вмещающие породы"], "1. Песок\n2. Глина")
                self.assertEqual((crushed["Вертикальная глубина кровли, м"], crushed["Вертикальная глубина подошвы, м"]), (5, 15))
                self.assertEqual((crushed["Отметка кровли, м"], crushed["Отметка подошвы, м"]), (75, 65))
                self.assertEqual((crushed["Кровля Y, px"], crushed["Подошва Y, px"]), (35, 55))
                self.assertEqual((crushed["Источник"], crushed["Статус"], crushed["Что проверить"]),
                                 ("Знаки легенды", "Требуется сверка", "Неполный узор"))
                self.assertEqual(entries["Разлом"]["Вид записи"], "Пересечение")
                self.assertEqual(entries["Разлом"]["Слои и вмещающие породы"], "1. Песок\n2. Глина")
                color_row = entries["Восстановленные"]
                self.assertEqual(color_row["Слои и вмещающие породы"], "2. Глина\nПорода не определена")
                self.assertEqual(color_row["Цвет на рисунке, RGB"], "#AADDEE")
                self.assertEqual(book[OVERLAY_SHEET]["Q3"].fill.fgColor.rgb, "FFAADDEE")
                link = book["Проверка"].cell(2, book["Проверка"].max_column)
                self.assertEqual(link.hyperlink.location, f"'{OVERLAY_SHEET}'!A2")
            finally:
                book.close()

    def test_unscaled_well_and_unresolved_host_keep_measured_pixels(self):
        entry = {"kind": "tectonic", "name": "Дробление", "top_y_px": 21, "bottom_y_px": 26}
        well = {"number":"12","mouth_px":[10,20],"bottom_px":[10,100],"overlays":[entry]}
        project = {"profiles":[{"name":"А","wells":[well]}]}
        with tempfile.TemporaryDirectory() as location:
            path = Path(location)/"проверка.xlsx"
            export_workbook(project,path)
            book = load_workbook(path,read_only=True)
            try:
                row, = records(book[OVERLAY_SHEET])
                self.assertEqual(row["Слои и вмещающие породы"], "Порода не определена")
                self.assertEqual(row["Статус"], "Требуется сверка")
                self.assertIsNone(row["Отметка кровли, м"])
                self.assertIsNone(row["Вертикальная глубина кровли, м"])
                self.assertEqual((row["Кровля Y, px"],row["Подошва Y, px"]), (21,26))
            finally:
                book.close()
            original = path.read_bytes()
            entry["bottom_y_px"] = 110
            with self.assertRaises(ValueError):
                export_workbook(project,path)
            self.assertEqual(path.read_bytes(),original)
