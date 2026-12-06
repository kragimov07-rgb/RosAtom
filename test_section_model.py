import json
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk

from section_model import collect_columns, connections, coordinates, show_model


class SpatialModelTests(unittest.TestCase):
    def test_inclined_ore_positions_use_shaft_geometry_and_independent_scale(self):
        ore = dict(top_depth_m=0, bottom_depth_m=50, category=None,
                   contour_category=">=0.01", review_issue="Проверить категорию")
        well = dict(number="4", mouth_px=[10,20], bottom_px=[80,120],
                    elevation_m=0, depth_m=100, ore_intervals=[ore])
        profile = {"wells":[well], "vertical_m_per_px":.4}
        c, = collect_columns(profile, .5)
        row, = c.ore
        self.assertEqual((row.top_elevation_m,row.bottom_elevation_m), (0,-20))
        self.assertEqual((c.profile_x_at(0,.5),c.profile_x_at(-20,.5)), (5,22.5))
        self.assertIsNone(row.category)
        self.assertEqual(row.review_issue, "Проверить категорию")
        del profile["vertical_m_per_px"]
        row, = collect_columns(profile,.5)[0].ore
        self.assertEqual((row.top_depth_m,row.bottom_depth_m), (0,50))
        self.assertIsNone(row.top_elevation_m)

    def test_ore_limits_on_real_multi_interval_well_and_in_plan_view(self):
        data = Path(__file__).parent/"work/final/ore/18118_p11.json"
        profile = json.loads(data.read_text(encoding="utf-8-sig"))["profiles"][0]
        profile["horizontal_m_per_px"] = .5
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        win = show_model(root,profile,selected_well="8302")
        root.update()
        def walk(parent):
            for child in parent.winfo_children():
                yield child
                yield from walk(child)
        widgets = list(walk(win))
        view, = (w for w in widgets if isinstance(w,tk.Canvas))
        ore_table, = (w for w in widgets if w.winfo_name()=="ore_intervals")
        self.assertEqual(len(ore_table.get_children()), 4)
        self.assertEqual(ore_table.item("2","values"), ("≥ 0,01 %","1092,85","1072,05"))
        ore_table.selection_set("2")
        root.update()
        self.assertEqual({view.itemcget(i,"text") for i in view.find_withtag("ore_label")},
                         {"Кровля 1092,85 м", "Подошва 1072,05 м"})
        # Кровля и подошва самого тонкого интервала остаются доступны в плане.
        plan, = (w for w in widgets if isinstance(w,ttk.Button) and w.cget("text")=="План")
        plan.invoke()
        root.update()
        self.assertEqual(len(view.find_withtag("ore_label")),2)
        for marker in ("ore_roof","ore_floor"):
            observed = {tuple(t for t in view.gettags(item) if t.startswith(("well","interval")))
                        for item in view.find_withtag(marker)}
            self.assertEqual(len(observed),10)
        thin = [i for i in view.find_withtag("ore_roof")
                if {"well2","interval1"} <= set(view.gettags(i)) and view.type(i)=="polygon"]
        self.assertTrue(thin)
        # В разрезе кликаем по метке высокой категории более мощного интервала.
        cut, = (w for w in widgets if isinstance(w,ttk.Button) and w.cget("text")=="Разрез")
        cut.invoke()
        root.update()
        roof, = [i for i in view.find_withtag("ore_roof") if "well1" in view.gettags(i)
                 and "interval0" in view.gettags(i) and view.type(i)=="polygon"]
        x1,y1,x2,y2 = view.bbox(roof)
        x,y = (x1+x2)//2,(y1+y2)//2
        for event in ("<Motion>","<ButtonPress-1>","<ButtonRelease-1>"):
            view.event_generate(event,x=x,y=y)
            root.update()
        self.assertEqual(len(ore_table.get_children()),3)
        self.assertEqual(ore_table.selection(),("0",))

    def test_inclined_length_requires_independent_vertical_scale(self):
        well = dict(number="909",mouth_px=[10,20],bottom_px=[90,120],elevation_m=120,depth_m=40)
        self.assertIsNone(collect_columns({"wells":[well]}, 1)[0].bottom)
        self.assertEqual(collect_columns({"wells":[well],"vertical_m_per_px":.3}, 1)[0].bottom, 90)

    def test_registered_points_and_gap_in_repeat_surface(self):
        wells = []
        for i,plan in enumerate(([100,200],None,[120,192])):
            well = dict(number=str(i),mouth_px=[10*i,0],bottom_px=[10*i,100],
                        elevation_m=120,depth_m=25,water_depth_m=7,
                        contacts=[{"y":20,"lithology":"Песок"},{"y":35,"lithology":"Глина"},
                                  {"y":60,"lithology":"Песок"}])
            if plan:
                well["plan_px"] = plan
            wells.append(well)
        cols = collect_columns(dict(wells=wells),.5)
        self.assertEqual(coordinates(cols,True),[(0,0),None,(10,4)])
        self.assertEqual(coordinates(cols,False),[(0,0),(5,0),(10,0)])
        self.assertEqual(connections(coordinates(cols,True)),[])
        self.assertEqual((cols[0].head,cols[0].water,cols[0].bottom),(120,113,95))
        self.assertEqual(cols[1].boundary("Песок",1),115)
        self.assertEqual(cols[1].boundary("Песок",2),105)
        self.assertIsNone(cols[1].boundary("Глина",2))
