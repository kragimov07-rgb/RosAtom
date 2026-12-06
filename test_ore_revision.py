import csv
import json
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from section_export import export_workbook
from section_ore_revision import needs_ore_upgrade, replace_automatic_ore, upgrade_ore_contours
from section_source import read_sheet


ROOT = Path(__file__).parent


class OreRevisionTest(unittest.TestCase):
    def test_suggest_preserves_printed_measurements_when_second_ocr_misses_them(self):
        stored = dict(top_depth_m=10,bottom_depth_m=12,source="Подпись под стволом",
                      label_text="10.0-12.0-2.0-0.01-0.02",label_px=[100,400,80,10])
        well = {"ore_intervals":[stored]}
        for suggested in ([], [dict(category=">=0.01",top_depth_m=10.05,bottom_depth_m=11.94,
                                    source="Цветной контур, приложение 23")]):
            replace_automatic_ore(well, suggested, keep_unmatched=True)
            self.assertEqual(well["ore_intervals"],[stored])

    def test_existing_sample_resolves_through_normal_export_and_preserves_input(self):
        project_file = ROOT/"work/well_geometry/sample.json"
        project = json.loads(project_file.read_text(encoding="utf-8-sig"))
        with (ROOT/"validation/ore_sample_visual.csv").open(encoding="utf-8-sig", newline="") as stream:
            controls = list(csv.DictReader(stream))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"разрез.xlsx"
            export_workbook(project, path, project_file=project_file)
            book = load_workbook(path, read_only=True, data_only=True)
            try:
                used = {str(r[0]):(r[39],r[40],r[43]) for r in list(book.active.values)[1:]}
                self.assertEqual(set(used), {r["well"] for r in controls})
                rows = list(book["Оруднение"].values)[1:]
                self.assertEqual(len(rows),sum(int(r["interval_count"]) for r in controls))
                for r in controls:
                    number = r["well"]
                    if not int(r["interval_count"]):
                        self.assertEqual(used[number],(None,None,0))
                        continue
                    top, bottom = map(float,(r["printed_top_depth_m"],r["printed_bottom_depth_m"]))
                    self.assertEqual(used[number],(top,bottom,1))
                    entry, = [row for row in rows if str(row[2]) == number]
                    self.assertEqual((entry[3],entry[9],entry[15],entry[16]),
                                     (r["contour_category"],float(r["printed_grade_percent"]),
                                      float(r["top_elevation_m"]),float(r["bottom_elevation_m"])))
            finally:
                book.close()
        self.assertEqual(project, json.loads(project_file.read_text(encoding="utf-8-sig")))

    def test_migration_respects_manual_edits_removals_and_second_open(self):
        project = json.loads((ROOT/"work/well_geometry/sample.json").read_text(encoding="utf-8-sig"))
        wells = {w["number"]: w for p in project["profiles"] for w in p["wells"]}
        wells["7350"]["ore_intervals"].clear()
        manual = wells["7322"]["ore_intervals"][-1]
        manual.update(source="Проверено пользователем",top_depth_m=67.9,category="<0.01")
        image = read_sheet(ROOT/"Разрез_1.jpg")
        self.assertTrue(upgrade_ore_contours(project,image))
        self.assertEqual(wells["7350"]["ore_intervals"], [])
        self.assertEqual(wells["7322"]["ore_intervals"], [manual])
        self.assertFalse(needs_ore_upgrade(project))
        self.assertFalse(upgrade_ore_contours(project,image))
        replace_automatic_ore(wells["7322"], [dict(manual, source="Подпись под стволом",
                                                  top_depth_m=68.15, category=">=0.01")])
        self.assertEqual(wells["7322"]["ore_intervals"], [manual])
