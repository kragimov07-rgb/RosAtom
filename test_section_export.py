import json
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook
from section_export import EXPORT_TEMPLATE, TEMPLATE, export_workbook
from section_intervals import parse_interval, reconcile_intervals


class ExportTest(unittest.TestCase):
    def test_cli_preserves_intervals_beyond_template_capacity(self):
        project = {
            "profiles": [
                {
                    "name": "Профиль A",
                    "vertical_m_per_px": 0.3,
                    "wells": [{
                        "number": "7350",
                        "elevation_m": 1158.7,
                        "water_depth_m": 18.0,
                        "depth_m": 103.7,
                        "mouth_px": [30, 50],
                        "bottom_px": [30, 1087],
                        "scale_calibration": {"m_per_px": 0.2, "source": "По отметке устья и подписанной горизонтали"},
                        "contacts": [{"y": 50 + 10 * i, "lithology": "Алевриты"} for i in range(1, 21)],
                        "ore_intervals": [
                            {"category": category, "top_depth_m": i + 1, "bottom_depth_m": i + 1.5}
                            for i, category in enumerate(["<0.01", ">=0.01", ">=0.01", None])
                        ],
                    }],
                },
                {
                    "name": "Профиль B",
                    "vertical_m_per_px": 0.1,
                    "wells": [{
                        "number": "007",
                        "elevation_m": 90,
                        "mouth_px": [30, 50],
                        "bottom_px": [32, 90],
                        "contacts": [{"y": 70, "lithology": "=1+1"}],
                    }],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp, "review.json")
            output = Path(temp, "output.xlsx")
            review.write_text(json.dumps(project), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("section_cli.py")), "export", str(review), str(output)],
                check=True, capture_output=True,
            )
            workbook = load_workbook(output)
            main, layers, ore, audit = workbook.worksheets
            self.assertEqual(main["C2"].value, 1140.7)
            self.assertEqual(main["AL2"].value, 1140.7)
            self.assertEqual(audit["F2"].value, 0.1)
            self.assertEqual(audit["N2"].value, 1055)
            self.assertIn("Глубина забоя", audit["V2"].value)
            self.assertIn("требует сверки", audit["V2"].value)
            self.assertIn("требует сверки", audit["M2"].comment.text)
            self.assertIsNone(main["AN2"].value)
            self.assertIn("AN1:AO1", main.merged_cells)
            self.assertEqual(main["A3"].value, "007")
            self.assertEqual(main["D3"].value, 88)
            self.assertEqual(main["E3"].data_type, "s")
            self.assertEqual(layers.max_row, 22)
            self.assertEqual(ore.max_row, 5)
            self.assertIsNotNone(audit["I2"].value)
            headers = {cell.value:cell.column for cell in audit[1]}
            layers_link = audit.cell(2, headers["Слои после 18-го"])
            ore_link = audit.cell(2, headers["Все интервалы оруднения"])
            self.assertEqual(layers_link.hyperlink.location, "'Слои'!A20")
            self.assertEqual(ore_link.hyperlink.location, "'Оруднение'!A2")
            self.assertEqual(ore_link.value, "Оруднение · 2–5")
            workbook.close()

    def test_exact_cutoff_zero_and_missing_survive_repeat_export(self):
        readings = [parse_interval("0,00–1,00–1,00–0,010–0,010"),
                    parse_interval("2,00–3,00–1,00–0,009–0,009")]
        contours = [dict(top_depth_m=i, bottom_depth_m=i+1, category=category)
                    for i, category in ((0, ">=0.01"), (2, "<0.01"))]
        intervals = reconcile_intervals(readings, contours, .1)
        self.assertEqual([x["category"] for x in intervals], [">=0.01", "<0.01"])
        project = {"profiles":[{"name":"А","wells":[
            {"number":"007","mouth_px":[10,10],"bottom_px":[10,110],"elevation_m":0,
             "water_depth_m":0,"ore_intervals":intervals},
            {"number":"008","mouth_px":[20,10],"bottom_px":[20,110],"water_depth_m":None},
        ]}]}
        template_sha = hashlib.sha256(EXPORT_TEMPLATE.read_bytes()).digest()
        with tempfile.TemporaryDirectory() as temp:
            previous = None
            for name in ("first.xlsx", "second.xlsx"):
                output = Path(temp, name)
                self.assertEqual(export_workbook(project, output), 2)
                book = load_workbook(output, read_only=True, data_only=True)
                try:
                    cells = {sheet.title:list(sheet.values) for sheet in book}
                    self.assertEqual(book.active["C2"].value, 0)
                    self.assertIsNone(book.active["C3"].value)
                    self.assertEqual((book.active["AN2"].value, book.active["AO2"].value), (0, 1))
                    self.assertEqual([row[3] for row in cells["Оруднение"][1:]], [">=0.01","<0.01"])
                    if previous is not None:
                        self.assertEqual(cells, previous)
                    previous = cells
                finally:
                    book.close()
            for protected in (EXPORT_TEMPLATE, TEMPLATE):
                with self.assertRaises(ValueError):
                    export_workbook(project, protected)
        self.assertEqual(hashlib.sha256(EXPORT_TEMPLATE.read_bytes()).digest(), template_sha)
