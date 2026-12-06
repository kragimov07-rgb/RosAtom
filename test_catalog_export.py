import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from section_export import export_workbook


SELECTION = {"method": "hatch_catalog", "legend": "appendix22", "basis": "hatches", "confidence": "low",
             "sample_count": 1}


def rows(sheet):
    values = iter(sheet.values)
    header = next(values)
    return [dict(zip(header, row)) for row in values]


class CatalogExportTest(unittest.TestCase):
    def test_blind_wells_receive_measurements_or_status_without_fictitious_depths(self):
        unknown = dict(number="010", mouth_px=[10, 0], bottom_px=[10, 100],
                       layer_search={"status": "insufficient_evidence", "reason": "Недостаточно штрихов."},
                       ore_search={"status": "no_evidence", "reason": "Не найдены читаемые признаки оруднения."})
        measured = dict(number="020", mouth_px=[20, 0], bottom_px=[20, 100], depth_m=50, elevation_m=150,
                        contacts=[{"y": 40, "lithology": "Песок"}],
                        bottom_interval={"top_y_px": 40, "bottom_y_px": 100, "lithology": None},
                        ore_intervals=[{"category": None, "top_depth_m": 2, "bottom_depth_m": 3,
                                        "source": "Подпись под стволом", "label_text": "2.0-3.0-1.0-0.1-0.1"}])
        known = dict(number="030", mouth_px=[30, 0], bottom_px=[30, 100],
                     contacts=[{"y": 40, "lithology": "Песок", "rock_reviewed": True}])
        project = {"profiles": [{"name": "А", "wells": [unknown, measured]},
                                {"name": "Б", "legend_selection": None, "wells": [known]}],
                   "legend_selection": SELECTION}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "слепая проверка.xlsx")
            self.assertEqual(export_workbook(project, path), 3)
            book = load_workbook(path)
            try:
                ore, empty_ore = rows(book["Оруднение"])
                self.assertEqual(ore["Скважина"], "020")
                self.assertEqual((ore["Тип записи"], ore["Глубина кровли, м"], ore["Глубина подошвы, м"]),
                                 ("Рудный интервал", 2, 3))
                self.assertEqual(ore["Подобранная легенда"], "Приложение 22")
                self.assertIn("штриховке", ore["Основание выбора легенды"])
                self.assertEqual(ore["Уверенность выбора легенды"], "Низкая")
                self.assertEqual((empty_ore["Тип записи"], empty_ore["Код результата поиска"]),
                                 ("Статус проверки", "no_evidence"))
                for header in ("Категория", "Глубина кровли, м", "Глубина подошвы, м", "Содержание, %"):
                    self.assertIsNone(empty_ore[header])
                self.assertEqual(book.active["AR2"].value, 0)
                self.assertEqual(book.active["AR3"].value, 1)
                self.assertEqual(book.active["A3"].hyperlink.location, "'Оруднение'!A2")
                upper, lower, explicit, empty_layer = rows(book["Слои"])
                self.assertIn("предварительное", upper["Результат проверки"])
                self.assertIsNone(lower["Подошва, м"])
                self.assertEqual(lower["Отметка низа вскрытого интервала, м"], 100)
                self.assertIn("сверки", lower["Результат проверки"])
                self.assertIsNone(explicit["Подобранная легенда"])
                self.assertEqual(explicit["Тип записи"], "Слой")
                self.assertEqual(empty_layer["Скважина"], "010")
                self.assertIsNone(empty_layer["Подошва, м"])
                self.assertIsNone(empty_layer["Слой"])
                self.assertEqual(empty_layer["Результат проверки"], "Недостаточно штрихов.")
            finally:
                book.close()

    def test_no_detections_keep_anonymous_sheet_status_and_zero_wells(self):
        for profiles in ([], [{"name": "А", "wells": []}, {"name": "Б", "wells": []}]):
            with self.subTest(profiles=profiles), tempfile.TemporaryDirectory() as temp:
                path = Path(temp, "пустой лист.xlsx")
                self.assertEqual(export_workbook({"profiles": profiles, "legend_selection": SELECTION}, path), 0)
                book = load_workbook(path)
                try:
                    self.assertEqual(book.active.max_row, 1)
                    for sheet in ("Слои", "Оруднение"):
                        note, = rows(book[sheet])
                        self.assertEqual(note["Код результата поиска"], "no_wells")
                        self.assertEqual(note["Тип записи"], "Статус проверки")
                        self.assertIsNone(note["Скважина"])
                finally:
                    book.close()

    def test_unconfirmed_color_runs_retain_pixels_without_increasing_ore_count(self):
        marked = {"number":"054", "mouth_px":[10, 0], "bottom_px":[10, 100],
                  "ore_candidates_px":[{"top_y_px":52.5, "bottom_y_px":60.0, "color":"green"}]}
        profile = {"name":"А", "wells":[marked]}
        for basis, expected in (("printed_legend_reference", "прочитан"), ("default", "недостаточно"),
                                ("hatches", "штриховкам и цвету фона")):
            with self.subTest(basis=basis), tempfile.TemporaryDirectory() as temp:
                # The same audit row is useful both with and without other measured bodies.
                marked["ore_intervals"] = ([{"category": None, "top_depth_m": 2, "bottom_depth_m": 3,
                                             "source": "Подпись под стволом"}] if basis == "default" else [])
                file = Path(temp, "статусы.xlsx")
                selection = dict(SELECTION, basis=basis, color_evidence={"used": basis == "hatches"})
                export_workbook({"profiles":[profile], "legend_selection":selection}, file)
                book = load_workbook(file)
                try:
                    records = rows(book["Оруднение"])
                    self.assertEqual(book.active["AR2"].value, len(marked["ore_intervals"]))
                    self.assertEqual(len(records), 1 + len(marked["ore_intervals"]))
                    note = records[-1]
                    self.assertEqual(note["Тип записи"], "Статус проверки")
                    self.assertIn(expected, note["Основание выбора легенды"])
                    self.assertIsNone(note["Глубина кровли, м"])
                    self.assertIsNone(note["Глубина подошвы, м"])
                    self.assertEqual(note["Неподтверждённые цветовые пересечения, Y от верха скана, px"],
                                     "52.5 – 60 px (зелёный)")
                finally:
                    book.close()


if __name__ == "__main__":
    unittest.main()
