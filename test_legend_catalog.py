import json
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

import cv2
import numpy as np

from section_legend_catalog import (CATALOG, _field_color, _palette_decision, _parse_legend_reference,
                                    catalog_index, select_fallback_legend)
from section_legend_model import SOURCES, legend_swatches


class SharedLegendTests(unittest.TestCase):
    def test_catalog_contains_every_swatch_with_its_source_and_image(self):
        expected = {"appendix10", *SOURCES}
        self.assertEqual(set(catalog_index()), expected)
        with closing(sqlite3.connect(CATALOG.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(list(db.execute("PRAGMA foreign_key_check")), [])
            for key, source, page in db.execute("SELECT id,source,page FROM legends"):
                names, images = legend_swatches(key)
                self.assertTrue(source)
                self.assertGreater(page, 0)
                rows = db.execute("SELECT lithology,png FROM swatches WHERE legend_id=? ORDER BY ordinal", (key,))
                for (stored, png), name, image in zip(rows, names, images, strict=True):
                    self.assertEqual(stored, name)
                    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                    np.testing.assert_array_equal(decoded, image)

    def test_overlay_samples_are_separate_sourced_and_preserve_their_color(self):
        assets = CATALOG.parent
        records = json.loads((assets / "section_symbols.json").read_text(encoding="utf-8"))
        palettes = json.loads((assets / "geochemical_colors.json").read_text(encoding="utf-8"))
        with closing(sqlite3.connect(CATALOG.resolve().as_uri() + "?mode=ro", uri=True)) as db, \
                np.load(assets / "section_symbols.npz", allow_pickle=False) as atlas:
            for key, kind, n, label, source, page, width, box, sample_kind, png in db.execute("SELECT * FROM symbols"):
                image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                if kind in ("tectonics", "ore"):
                    rec = records[key]
                    self.assertEqual((json.loads(box), label), tuple(rec[kind][n-1]))
                    self.assertEqual((source, page, width, sample_kind), (rec["file"], rec["page"], 1280, "printed_crop"))
                    np.testing.assert_array_equal(image, atlas[f"{key}_{kind}"][n-1])
                else:
                    rec = palettes[key]
                    sample = rec["swatches"][n-1]
                    self.assertEqual((source, page, width, sample_kind),
                                     (rec["archive"], rec["page"], rec["reference_width_px"], "sampled_rgb"))
                    self.assertEqual((json.loads(box), label), (sample["sample_box_px"], sample["name"]))
                    np.testing.assert_array_equal(image[0, 0], sample["rgb"])
            expected = sum(len(r["tectonics"])+len(r["ore"]) for r in records.values())
            expected += sum(len(r["swatches"]) for r in palettes.values())
            self.assertEqual(db.execute("SELECT count(*) FROM symbols").fetchone()[0], expected)

    def test_full_printed_reference_and_unrelated_stamp(self):
        for line in ("Условные обозначения см. прил. 22", "YcJIOBHbIe 0603HayeHH9 CM. IpHJI. 22"):
            self.assertEqual(_parse_legend_reference(line), "appendix22")
        for line in ("Приложение 22", "Приложение 22. Лист 2", "Скважина см. прил. 22",
                     "Условные обозначения 22"):
            self.assertIsNone(_parse_legend_reference(line))

    def test_only_broad_backgrounds_from_distinct_intervals_can_resolve_a_tie(self):
        tile = np.full((50, 100, 3), 255, np.uint8)
        # A water curve and a small ore contour cannot represent the field.
        cv2.line(tile, (0,20), (98,23), (220,175,40), 2)
        cv2.circle(tile, (47,30), 4, (213,224,251), 2)
        self.assertIsNone(_field_color(tile))
        observable = np.float32([254,251,218])
        tile[:30, :65] = observable[::-1]
        np.testing.assert_array_equal(_field_color(tile), observable)
        rows = [{"legend": k, "score": .36 if k == "appendix13" else .35, "support": 2}
                for k in ["appendix13", *(k for k in catalog_index() if k != "appendix13")]]
        first = {(0, 0): [observable, observable]}
        self.assertFalse(_palette_decision(first, rows)["used"])
        first[(0, 1)] = [observable]
        self.assertTrue(_palette_decision(first, rows)["used"])
        self.assertEqual(rows[0]["legend"], "appendix30")
        # This printed ore colour is not allowed to vote for lithology's palette.
        ore = np.float32([251,224,213])
        self.assertFalse(_palette_decision({(0,0): [ore], (0,1): [ore]}, rows)["used"])

    def test_empty_and_malformed_wells_have_explicit_weak_fallback(self):
        img = np.full((120, 330, 3), 255, np.uint8)
        good = {"mouth_px": [220, 8], "bottom_px": [220, 112], "contact_candidates_px": [None, "9", 55]}
        broken = {"mouth_px": None, "bottom_px": [8, 8]}
        for profiles in ([], [{"wells": [broken, {}, good, dict(good, bottom_px=good["mouth_px"])]}]):
            result = select_fallback_legend(img, profiles)
            self.assertEqual((result["sample_count"], result["basis"], result["confidence"]), (0, "default", "low"))
            self.assertIn(result["legend"], catalog_index())
            self.assertEqual(len(result["scores"]), len(catalog_index()))
            json.dumps(result, allow_nan=False)

    def test_competing_printed_references_do_not_silently_select_either(self):
        img = np.full((64, 128, 3), 255, np.uint8)
        with patch("section_legend_catalog._read_references", return_value=[
            {"legend": "appendix17", "text": "a"}, {"legend": "appendix30", "text": "b"}]):
            result = select_fallback_legend(img, [])
        self.assertEqual(result["basis"], "default")
        self.assertEqual(len(result["printed_references"]), 2)

    def test_matches_printed_patterns_without_using_well_identity_or_previous_answers(self):
        image = np.full((252, 300, 3), 255, np.uint8)
        _, swatches = legend_swatches("appendix22")
        for i, index in enumerate((2, 6, 8, 14)):
            image[12+i*60:60+i*60, 32:224] = np.tile(swatches[index], (1, 2, 1))
        well = {"mouth_px": [215, 8], "bottom_px": [215, 248], "contact_candidates_px": [68, 128, 188],
                "number": "неизвестно", "contacts": [{"y": 45, "lithology": "ошибка"}]}
        selection = select_fallback_legend(image, [{"wells": [well], "legend": "appendix30"}])
        self.assertEqual(selection["basis"], "hatches")
        self.assertEqual(selection["sample_count"], 4)
        self.assertEqual(selection["legend"], "appendix22")


if __name__ == "__main__":
    unittest.main()
