import json
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from openpyxl import load_workbook

from section_app import Workbench
from section_beds import traced_floors
from section_geology import ROCK_METHODS, reclassified_contacts
from section_export import EXPORT_TEMPLATE, export_workbook
from section_legend_model import identify_archive


class ClassifierWorkflowTest(unittest.TestCase):
    def test_retired_spreadsheet_model_is_bypassed_on_open_and_direct_export(self):
        source = Path(__file__).with_name("Разрез_1.jpg")
        if not source.is_file() or source.stat().st_size < 1000:
            self.skipTest("Требуется исходный JPG")
        self.assertEqual(identify_archive(source),"appendix23")
        well = {"number":"7351","mouth_px":[1030,497],"bottom_px":[1005,1319],"depth_m":104.4,
                "elevation_m":1149.5,"contacts":[
                    {"y":724,"lithology":"Старая подпись","source":"Обученная модель по интервалам Разрез_1.xlsx"},
                    {"y":853,"lithology":"Ручная проверка","source":"Проверено пользователем"}]}
        project = {"image":str(source),"image_size_px":[4859,2167],"legend":"sample_xlsx",
                   "profiles":[{"name":"Разрез","wells":[well]}]}
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        expected = "Базальты массивные тонкозернистые и скрытокристаллические"
        with tempfile.TemporaryDirectory() as temp, patch("section_geology.sample_model",side_effect=AssertionError):
            folder = Path(temp)
            original = json.dumps(project,ensure_ascii=False)
            saved = folder/"legacy.json"
            saved.write_text(original,encoding="utf-8")
            output = folder/"export.xlsx"
            export_workbook(project,output,project_file=saved)
            book = load_workbook(output,read_only=True)
            try:
                self.assertEqual((book.active["E2"].value,book.active["G2"].value),(expected,"Ручная проверка"))
            finally:
                book.close()
            app = Workbench(root)
            app.load_review(saved)
            self.assertEqual(app.selected_legend(),"appendix23")
            self.assertTrue(app.dirty)
            self.assertEqual([r["lithology"] for r in app.well["contacts"]],[expected,"Ручная проверка"])
            self.assertEqual(json.dumps(project,ensure_ascii=False),original)
            self.assertEqual(saved.read_text(encoding="utf-8"),original)
        template = load_workbook(EXPORT_TEMPLATE,read_only=True)
        try:
            self.assertEqual((template.active.max_row,template.active.max_column),(1,41))
        finally:
            template.close()

    def test_horizontal_hatch_is_not_a_contact_and_annotation_can_cover_a_contact(self):
        image = np.full((300,1000,3),255,np.uint8)
        for x in range(10,985,28):
            cv2.line(image,(x,110),(x+10,110),(30,30,30),1)
        cv2.line(image,(300,160),(690,181),(24,24,24),2)
        cv2.rectangle(image,(505,141),(529,184),(0,140,0),2)
        cv2.rectangle(image,(507,143),(527,182),(255,255,255),-1)
        well = {"mouth_px":[500,30],"bottom_px":[500,280]}
        reported = traced_floors(image,well,[110,170])
        self.assertEqual(len(reported),1)
        self.assertAlmostEqual(reported[0],171,delta=2)

    def test_previously_deleted_or_named_manual_rows_stay_as_entered(self):
        image = np.full((100,200,3),255,np.uint8)
        well = {"mouth_px":[60,5],"bottom_px":[60,95],"contact_candidates_px":[30],"contacts":[],
                "interpretation":"Исправлено вручную"}
        self.assertEqual(reclassified_contacts(image,well,"appendix9","synthetic"),([],0,0))
        manual = {"y":30,"lithology":"Ручная порода из старого проекта"}
        well["contacts"] = [manual]
        self.assertEqual(reclassified_contacts(image,well,"appendix9","synthetic"),([manual],0,0))

    def test_gui_switch_updates_all_profiles_and_export_and_rolls_back_on_error(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            image = np.full((160,520,3),255,np.uint8)
            for x in range(10,510,20):
                for y in range(12,156,18):
                    cv2.circle(image,(x,y),1,(0,0,0),-1)
            cv2.line(image,(0,80),(519,80),(22,22,22),1)
            src = folder/"лист.png"
            src.write_bytes(cv2.imencode(".png",image)[1].tobytes())
            machine = {"y":80,"lithology":"Старый ответ","source":"Модель штриховок из старого проекта"}
            manual = {"y":115,"lithology":"Проверенная порода","source":"Проверено пользователем","custom":3}
            profiles = []
            for i,contacts in enumerate(([machine,manual],[machine],[])):
                x = 170+i*100
                well = {"number":str(i+1),"elevation_m":1200,"depth_m":100,"mouth_px":[x,4],
                        "bottom_px":[x,150],"contacts":contacts,"contact_candidates_px":[80]}
                profiles.append({"name":str(i+1),"wells":[well]})
            saved = folder/"проект.json"
            saved.write_text(json.dumps({"image":src.name,"image_size_px":[520,160],
                                         "legend":"appendix9","profiles":profiles}),encoding="utf-8")
            app = Workbench(root)
            app.load_review(saved)
            root.update()

            def switch(method):
                app.method_box.set(ROCK_METHODS[method])
                app.method_box.event_generate("<<ComboboxSelected>>")
                deadline = time.monotonic()+30
                while True:
                    root.update()
                    if not app.busy:
                        break
                    self.assertLess(time.monotonic(),deadline)
                    time.sleep(.015)

            switch("synthetic")
            self.assertEqual(app.project["rock_method"],"synthetic")
            first,second,third = [p["wells"][0]["contacts"] for p in app.project["profiles"]]
            self.assertEqual(first[1],manual)
            for contact in (first[0],second[0],third[0]):
                self.assertEqual(contact["y"],80)
                self.assertEqual(contact["hatch_match"]["method"],"synthetic")
                self.assertTrue(contact["lithology"])
                self.assertNotEqual(contact["lithology"],machine["lithology"])
            self.assertIn("Пересчитано 3",app.rock_status.get())
            previous = json.dumps(app.project,ensure_ascii=False)
            with patch("section_app.reclassified_contacts",side_effect=ValueError("ошибка чтения весов")):
                switch("overlap")
            self.assertEqual(json.dumps(app.project,ensure_ascii=False),previous)
            self.assertEqual(app.selected_rock_method(),"synthetic")
            self.assertIn("ошибка чтения весов",app.rock_status.get())
            output,book_path = folder/"проверка.json",folder/"результат.xlsx"
            with patch("section_app.filedialog.asksaveasfilename",return_value=str(output)):
                app.save()
            app.load_review(output)
            with patch("section_app.filedialog.asksaveasfilename",return_value=str(book_path)):
                app.export()
            book = load_workbook(book_path,read_only=True)
            try:
                self.assertEqual(book.active["E2"].value,first[0]["lithology"])
                self.assertEqual(book["Слои"]["F3"].value,manual["lithology"])
                self.assertEqual(book["Слои"]["F5"].value,third[0]["lithology"])
            finally:
                book.close()
