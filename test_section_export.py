import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook


class ExportTest(unittest.TestCase):
    def test_cli_preserves_intervals_beyond_template_capacity(self):
        project = {
            "profiles": [
                {
                    "name": "Профиль A",
                    "wells": [{
                        "number": "7350",
                        "elevation_m": 1158.7,
                        "water_depth_m": 18.0,
                        "depth_m": 103.7,
                        "mouth_px": [30, 50],
                        "bottom_px": [30, 1087],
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
            self.assertIsNone(main["AN2"].value)
            self.assertIn("AN1:AO1", main.merged_cells)
            self.assertEqual(main["A3"].value, "007")
            self.assertEqual(main["D3"].value, 88)
            self.assertEqual(main["E3"].data_type, "s")
            self.assertEqual(layers.max_row, 22)
            self.assertEqual(ore.max_row, 5)
            self.assertIsNotNone(audit["I2"].value)
            workbook.close()
