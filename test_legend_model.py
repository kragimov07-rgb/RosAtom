import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from section_geology import hatch_contacts
from section_legend_model import SOURCES, identify_archive, model, predict
from section_synthetic_model import predict_synthetic, synthetic_scores


class LegendModelTest(unittest.TestCase):
    def test_synthetic_catalogs_abstain_on_blank_input(self):
        blank = np.full((48,96,3),255,np.uint8)
        for key in (*SOURCES, "appendix10"):
            self.assertEqual(synthetic_scores(blank, key), {})

    def test_synthetic_project_records_the_same_winner_and_keeps_floors(self):
        from section_beds import interval_ornament
        from section_legend_model import legend_swatches
        names, swatches = legend_swatches("appendix23")
        image = np.full((96,210,3),255,np.uint8)
        image[2:50,25:121] = swatches[0]
        well = {"mouth_px":[190,0], "bottom_px":[190,96]}
        contacts = hatch_contacts(image,well,[52,96],"sample_xlsx","synthetic")
        self.assertEqual([contact["y"] for contact in contacts], [52,96])
        first = contacts[0]
        patch, box = interval_ornament(image,well,0,52)
        self.assertEqual(first["hatch_match"]["region_px"],box)
        votes = synthetic_scores(patch,"appendix23")
        self.assertAlmostEqual(sum(votes.values()), 1., places=5)
        self.assertIn(first["lithology"], names)
        self.assertEqual(first["lithology"], predict_synthetic(patch,"appendix23"))
        self.assertEqual(first["hatch_match"]["method"], "synthetic")
        self.assertIn("доля голосов", first["source"])
        self.assertIsNone(contacts[1]["lithology"])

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

    def test_repackaged_legend_matches_its_page_even_with_misleading_name(self):
        from axcore.pdf import open_archive
        path=Path(__file__).with_name("17905.pdf")
        if not path.is_file() or path.stat().st_size<10000:
            self.skipTest("Для проверки нужен исходный растровый PDF из Git LFS.")
        reference=open_archive(path).page_image(1,1000)
        other=Image.new("RGB",(880,620),"white")
        ImageDraw.Draw(other).line((20,30,850,590),fill="black",width=4)
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"18108.pdf"
            other.save(file,"PDF",save_all=True,append_images=[reference],quality=90)
            self.assertEqual(identify_archive(file),"appendix30")
            other.save(file,"PDF")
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
