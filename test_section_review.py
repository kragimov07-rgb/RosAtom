import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from section_export import export_workbook
from section_intervals import parse_interval, reconcile_intervals, rows_below_header
from section_source import save_project, source_path
from section_score import ordered_floor_pairs
from tools.check_numeric_labels import align


class ReviewTest(unittest.TestCase):
    def test_move_project_with_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"Пример"
            folder.mkdir()
            image = folder/"лист.pdf"
            image.touch()
            output = folder/"разметка.json"
            save_project({"image":str(image),"pdf_page":3,"pdf_max_dim":4200}, output)
            moved = folder.rename(Path(tmp)/"Другая папка")
            output = moved/output.name
            project = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(source_path(output,project), moved/image.name)
            self.assertEqual(project["pdf_page"],3)

    def test_incomplete_measurement_keeps_pixels_and_raw_evidence(self):
        well = {"number":"003б", "elevation_m":None, "mouth_px":[20,14], "bottom_px":[22,145],
                "contacts":[{"y":76,"lithology":"Глины","source":"Проверено пользователем"}],
                "ocr_text":{"number":"003b"}}
        project = {"profiles":[{"name":"А","wells":[well]}]}
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"выгрузка.xlsx"
            export_workbook(project,target)
            book = load_workbook(target)
            self.assertIsNone(book.active["D2"].value)
            self.assertEqual(book["Слои"]["H2"].value,76)
            self.assertIn("масштаб",book["Проверка"]["P2"].value)
            self.assertEqual(book["Проверка"]["Q2"].value,"003b")
            book.close()

    def test_intervals_keep_conflicting_sources_and_multiple_labels(self):
        label = parse_interval("52,05–52,35–0,30–0,011–0,0033")
        second = parse_interval("58.85-59.85-1.00-0.015-0.0152")
        self.assertIsNone(parse_interval("52.05-52.35-3.00-0.011-0.0033"))
        conflict = {"category":"<0.01","top_depth_m":52.08,"bottom_depth_m":52.4}
        first,other = reconcile_intervals([label,second],[conflict],.17)
        self.assertIsNone(first["category"])
        self.assertEqual(first["contour_category"],"<0.01")
        self.assertEqual(first["grade_percent"],.011)
        self.assertAlmostEqual(other["top_depth_m"],58.85)

    def test_missing_well_does_not_shift_following_labels(self):
        a = ("8011","1100.0","34.0","1.0")
        b = ("8012","1200.0","50.0","9.0")
        self.assertCountEqual(list(align([a,b],[b])), [(a,("",)*4),(b,b)])

    def test_numeric_grade_requires_consistent_metal_thickness(self):
        labels = [parse_interval(value) for value in ("0.00-1.00-1.00-0.010-0.0100",
                   "3.00-4.00-1.00-0.009-0.0900", "7.00-7.40-0.40-0.006-0.0025")]
        results = reconcile_intervals(labels, [], None, use_printed_grade=True)
        self.assertEqual([row["category"] for row in results], [">=0.01", None, "<0.01"])
        self.assertIn("review_issue", results[1])

    def test_fragmented_printed_row_keeps_one_baseline_and_stops_at_gap(self):
        image = np.full((145, 420), 255, dtype=np.uint8)
        for y in (28, 57, 123):
            for x in range(75, 331, 25):
                image[y:y+18, x:x+12] = 0
        boxes = list(rows_below_header(image, (180, 0, 40, 20)))
        self.assertEqual(boxes, [(75, 28, 262, 18), (75, 57, 262, 18)])

    def test_floor_matching_is_ordered_unique_and_prefers_lower_error(self):
        self.assertEqual(ordered_floor_pairs([100, 99.8], [100.18, 100.01, 99.79], .25), [(0,1),(1,2)])
        self.assertEqual(ordered_floor_pairs([100, 99.9], [None,99.91], .25), [(1,1)])
