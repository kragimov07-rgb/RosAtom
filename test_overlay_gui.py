import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from section_app import OverlayDialog, Workbench
from section_geology import LEGENDS
from section_overlays import overlays_for_well


class OverlayGuiTest(unittest.TestCase):
    def test_edit_twice_tracks_first_detection_and_preserves_neighbors(self):
        old = dict(kind="tectonic", name="Катаклаз", top_y_px=15., bottom_y_px=35.)
        other = dict(old, top_y_px=36., bottom_y_px=50.)
        original_color = dict(kind="geochemical",name="Жёлтый",top_y_px=50.,bottom_y_px=58.)
        next_color = dict(original_color,name="Розовый",top_y_px=58.,bottom_y_px=74.)
        point = dict(kind="tectonic",name="Шов",top_y_px=90.,bottom_y_px=90.)
        well = {"overlays":[old, original_color, {**point,"manual":True}]}
        app = SimpleNamespace(well=well,root=None,selected_legend=lambda:"appendix17",entries=Mock(),
                              list_entries=Mock(),show_entry=Mock())
        first = dict(old,name="Изменённый класс",top_y_px=2.,bottom_y_px=11.,manual=True)
        second = dict(first,name="Уточнённый класс",top_y_px=3.)
        moved_color = dict(original_color,name="Обеленные",top_y_px=56.,bottom_y_px=65.,manual=True)
        for index, result in [(0,first), (0,second), (1,moved_color)]:
            with patch("section_app.OverlayDialog",return_value=SimpleNamespace(result=dict(result))):
                Workbench.edit_overlay(app,well["overlays"][index],index)
        self.assertEqual(well["overlays"][0]["replaces_detection"],old)
        with patch("section_overlays.detect_tectonics", return_value=[old,other,dict(point,top_y_px=90.5,bottom_y_px=90.5)]), \
             patch("section_overlays.geochemical_intervals", return_value=[original_color,next_color]):
            rows = overlays_for_well(None,well,"appendix17")
            well["overlays"] = rows
            self.assertEqual(overlays_for_well(None,well,"appendix17"),rows)
        self.assertEqual([r["name"] for r in rows],["Уточнённый класс","Катаклаз","Обеленные","Розовый","Шов"])
        self.assertIn(other,rows)
        self.assertIn(next_color,rows)
        self.assertTrue(rows[-1]["manual"])

    def test_selected_archive_supplies_dialog_choices_and_legend_colors(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = Workbench(root)
        app.legend.set(LEGENDS["appendix17"])
        app.show_legend()
        win, = [w for w in root.winfo_children() if isinstance(w,tk.Toplevel)]
        notebook, = [w for w in win.winfo_children() if w.winfo_class()=="TNotebook"]
        groups = {notebook.tab(tab,"text"):tab for tab in notebook.tabs()}
        for title, expected in (("Тектоника", "брекч"), ("Геохимия", "первично-сероцветные")):
            notebook.select(groups[title])
            win.update()
            frame = notebook.nametowidget(notebook.select())
            canvas, = [w for w in frame.winfo_children() if isinstance(w,tk.Canvas)]
            labels = [canvas.itemcget(i,"text") for i in canvas.find_withtag("legend_name")]
            self.assertTrue(any(expected in name.lower() for name in labels))
            self.assertEqual(len(canvas.find_withtag("legend_sample")),len(labels))
        win.destroy()
        old = dict(kind="geochemical",name="Черновик",top_y_px=11,bottom_y_px=21,color_hex="#BBBBBB")
        def confirm():
            dialog, = [w for w in root.winfo_children() if isinstance(w,OverlayDialog)]
            dialog.name.set("Первично-сероцветные")
            dialog.ok()
        root.after(100,confirm)
        result = OverlayDialog(root,old,{"mouth_px":[10,2],"bottom_px":[10,100]},"appendix17").result
        self.assertTrue(result["manual"])
        self.assertEqual(result["legend_color_hex"],"#FFFFFF")
        self.assertNotIn("color_hex",result)

    def test_manual_name_change_removes_measured_color(self):
        source = dict(kind="geochemical", name="Жёлтый фон", top_y_px=20, bottom_y_px=40,
                      color_hex="#F5EF81", legend_color_hex="#FDEA83")
        for name, lower, measured in (("Жёлтый фон", "40", True), ("Жёлтый фон", "45", False),
                                      ("Розовый фон", "40", False)):
            dialog = SimpleNamespace(entry=source, name=Mock(), limits=(10,200), kind_key=lambda:"geochemical",
                                     positions=[Mock(),Mock()], swatches=[{"name":"Розовый фон","rgb":[242,210,210]}])
            dialog.name.get.return_value = name
            dialog.positions[0].get.return_value = "20"
            dialog.positions[1].get.return_value = lower
            self.assertTrue(OverlayDialog.validate(dialog))
            self.assertEqual("color_hex" in dialog.result, measured)
            self.assertEqual(dialog.result["source"], "Проверено пользователем")
            self.assertTrue(dialog.result["manual"])
            self.assertFalse(dialog.result["review"])
            if name=="Розовый фон":
                self.assertEqual(dialog.result["legend_color_hex"],"#F2D2D2")

    def test_pixel_point_edit_and_delete_leave_lithology_and_ore(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        app = Workbench(root)
        app.image = np.full((120,120,3),255,np.uint8)
        app.rgb = Image.fromarray(app.image)
        app.well = {"number":"12", "mouth_px":[30,10], "bottom_px":[50,100],
                    "contacts":[{"y":70, "lithology":"Песок"}],
                    "ore_intervals":[{"top_depth_m":2,"bottom_depth_m":4,"category":"<0.01"}]}
        app.profile = {"name":"А","vertical_m_per_px":1,"wells":[app.well]}
        app.project = {"profiles":[app.profile]}
        app.list_entries()
        app.tool("overlay","Укажите положение")
        event = SimpleNamespace(x=35,y=35)
        app.click(event)
        self.assertEqual(app.anchor,[35,35])
        entry = dict(kind="tectonic", name="Разлом", top_y_px=35, bottom_y_px=35, manual=True,
                     review=False,source="Проверено пользователем")
        with patch("section_app.OverlayDialog",return_value=SimpleNamespace(result=entry)) as dialog:
            app.click(event)
            self.assertEqual(dialog.call_args.args[1],dict(kind="tectonic",top_y_px=35,bottom_y_px=35))
        self.assertIsNone(app.anchor)
        self.assertEqual(app.selected_record(),("overlays",0))
        self.assertIn("Разлом",app.entries.get(2))
        self.assertTrue(app.canvas.find_withtag("overlay"))
        with patch("section_app.OverlayDialog",return_value=SimpleNamespace(result=None)):
            app.edit_entry()
        self.assertIs(app.well["overlays"][0],entry)
        edited = dict(entry, name="Дробление", bottom_y_px=40)
        with patch("section_app.OverlayDialog",return_value=SimpleNamespace(result=edited)):
            app.edit_entry()
        self.assertEqual(app.entries.get(2),"Тектоника   35–40 px   Дробление")
        app.remove_entry()
        self.assertEqual(app.well["overlays"],[])
        self.assertEqual(app.entries.size(),2)
        self.assertEqual(app.well["contacts"][0]["lithology"],"Песок")
        self.assertEqual(app.well["ore_intervals"][0]["category"],"<0.01")
