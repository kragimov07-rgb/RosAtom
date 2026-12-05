import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from section_legend_model import SOURCES, identify_archive, model, predict


class LegendModelTest(unittest.TestCase):
    def test_six_models_load_and_blank_core_is_unclassified(self):
        data = model()
        blank = np.full((48,96,3),255,np.uint8)
        for key in SOURCES:
            self.assertEqual(len(data[key+"_names"]), data[key+"_weights"].shape[1])
            self.assertIsNone(predict(blank,key,data))

    def test_filename_alone_cannot_select_an_unrelated_legend(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/"17905.pdf"
            file.write_bytes(b"other document")
            self.assertIsNone(identify_archive(file))

    def test_field_regions_do_not_cross_the_split(self):
        root = Path(__file__).parent/"validation"
        train, test = set(), set()
        for name in ("folder3_regions.csv","numbered_regions.csv","new_geology_field_boxes.csv"):
            with (root/name).open(encoding="utf-8-sig",newline="") as stream:
                for row in csv.DictReader(stream):
                    target = train if row.get("split")=="train" else test
                    target.add((row["source"],row["page"]))
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(set(SOURCES.values()),{source for source,_ in train})
