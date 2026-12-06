"""Локальное окно проверки разрезов для Windows."""

import json
import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk
from rapidocr_onnxruntime import RapidOCR

from axcore.pdf import open_archive
from section_cv import detect_profile
from section_beds import crowded_ornament, interval_ornament, nearby_hatch_axes
from section_calibration import absolute_elevation_at, apply_profile_calibration, vertical_scale
from section_layout import profile_regions
from section_ore import ORE_COLORS, ORE_LABELS, iter_ore_intervals
from section_ore_revision import CONTOUR_LEGENDS, replace_automatic_ore, upgrade_ore_contours
from section_export import OVERLAY_TYPES, export_workbook
from section_groundwater_profile import refresh_profile_water
from section_recognition import complete_profiles, needs_catalog_recovery, recover_catalog_project, selection_note
from section_water_level import resolve_water_level
from section_geology import (LEGENDS, ROCK_METHODS, automatic_rock, classify_bottom_interval, classify_floors, match_hatch,
                             migrate_sample_project, reclassified_contacts, refresh_hatch_contacts, resolve_rock_method,
                             suggestions, upgrade_bottom_intervals, upgrade_overlays, uses_retired_catalog)
from section_overlays import overlays_for_well
from section_tectonics import clean_tectonic_patch
from section_legend_model import identify_archive, layer_patch_box, legend_swatches
from section_source import PDF_MAX_DIM, read_sheet, save_project, source_path


CHOOSE_LEGEND = "Автоподбор из общей базы легенд"


class OverlayDialog(simpledialog.Dialog):
    def __init__(self, parent, entry, well, legend):
        from section_geochemistry import color_legends
        from section_overlays import tectonic_names
        self.entry = entry
        self.limits = well["mouth_px"][1], well["bottom_px"][1]
        palette = color_legends().get(legend, {})
        self.swatches = palette.get("swatches", []) + palette.get("manual_swatches", [])
        self.choices = {"tectonic": tectonic_names(legend) if legend else [],
                        "geochemical": [s["name"] for s in self.swatches]}
        super().__init__(parent, title="Наложенное обозначение")

    def body(self, frame):
        ttk.Label(frame,text="Тип обозначения").grid(row=0,column=0,sticky="w",padx=7)
        self.kind = ttk.Combobox(frame,values=list(OVERLAY_TYPES.values()),state="readonly",width=52)
        self.kind.set(OVERLAY_TYPES[self.entry["kind"]])
        self.kind.grid(row=0,column=1,padx=7,pady=4)
        ttk.Label(frame,text="Название по легенде").grid(row=1,column=0,sticky="w",padx=7)
        self.name = ttk.Combobox(frame,width=52)
        self.name.grid(row=1,column=1,padx=7,pady=4)
        self.name.configure(values=self.choices[self.entry["kind"]])
        self.name.set(self.entry.get("name", ""))
        def change_type(_):
            self.name.configure(values=self.choices[self.kind_key()])
            self.name.set("")
        self.kind.bind("<<ComboboxSelected>>",change_type)
        self.positions = []
        for i,(label,key) in enumerate((("Кровля Y, px","top_y_px"),("Подошва Y, px","bottom_y_px")),2):
            ttk.Label(frame,text=label).grid(row=i,column=0,sticky="w",padx=7)
            field = ttk.Entry(frame,width=18)
            field.insert(0, format(self.entry[key], "g"))
            field.grid(row=i,column=1,sticky="w",padx=7,pady=4)
            self.positions.append(field)
        ttk.Label(frame,text="Для точечного пересечения укажите одинаковые координаты.").grid(
            row=4,column=0,columnspan=2,sticky="w",padx=7)
        return self.name

    def kind_key(self):
        return next(key for key,label in OVERLAY_TYPES.items() if label==self.kind.get())

    def validate(self):
        name = self.name.get().strip()
        try:
            top, bottom = [float(field.get().replace(",",".")) for field in self.positions]
            valid = self.limits[0] <= top <= bottom <= self.limits[1]
        except ValueError:
            valid = False
        if not name or not valid:
            messagebox.showwarning("Наложенное обозначение",
                f"Введите название и границы в пределах ствола ({self.limits[0]:g}–{self.limits[1]:g} px).",
                parent=self)
            return False
        kind = self.kind_key()
        fields = dict(kind=kind,name=name,top_y_px=top,bottom_y_px=bottom)
        same = all(self.entry.get(k)==value for k,value in fields.items())
        self.result = dict(self.entry) if same else {}
        self.result.update(fields,source="Проверено пользователем",manual=True,review=False)
        self.result.pop("review_reason",None)
        if kind=="geochemical":
            swatch = next((s for s in self.swatches if s["name"]==name),None)
            if swatch:
                self.result["legend_color_hex"] = "#%02X%02X%02X" % tuple(swatch["rgb"])
        return True


class Workbench:
    def __init__(self, root):
        self.root = root
        root.title("Недра · Геологические разрезы")
        root.geometry("1280x800")
        self.image = self.rgb = self.project = self.well = None
        self.profile = None
        self.bounds = self.anchor = None
        self.mode = ""
        self.zoom = 1.0
        self.origin = [0, 0]
        self.engine = None
        self.busy = False
        self.results = queue.Queue()
        self.dirty = False
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        for label, fn in [
            ("Открыть лист", self.open_image), ("Открыть JSON", self.open_review),
            ("Область профиля", lambda: self.tool("region", "Выберите два противоположных угла профиля")),
            ("Распознать", self.recognize), ("Сохранить JSON", self.save),
            ("Выгрузить Excel", self.export), ("Модель 3D", self.model),
            ("Весь лист", self.show_whole_sheet), ("Легенда", self.show_legend),
        ]:
            ttk.Button(bar, text=label, command=fn).pack(side="left", padx=2)
        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg="#e9eded", highlightthickness=0, width=790)
        body.add(self.canvas, weight=3)
        side = ttk.Frame(body, padding=10, width=360)
        body.add(side, weight=1)
        ttk.Label(side, text="Скважины", font=("Arial", 16, "bold")).pack(anchor="w")
        self.tree = ttk.Treeview(side, show="tree", height=6)
        self.tree.pack(fill="x")
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.tree.bind("<Double-Button-1>", self.focus_well)
        for label, fn in [
            ("Добавить скважину по двум точкам", lambda: self.tool("new", "Укажите устье, затем забой")),
            ("Исправить подписи", self.edit_labels),
            ("Уточнить устье и забой", lambda: self.tool("ends", "Укажите устье, затем забой")),
            ("Указать уровень воды", lambda: self.tool("water", "Щёлкните пересечение уровня воды с выбранным стволом")),
            ("Резервный масштаб профиля", self.set_scale),
            ("Положение устья на плане", lambda: self.tool("plan", "Щёлкните устье этой скважины на плане")),
            ("Измерить масштаб плана", lambda: self.tool("ruler", "Щёлкните два деления масштабной линейки")),
            ("Удалить скважину", self.remove_well),
        ]:
            ttk.Button(side, text=label, command=fn).pack(fill="x", pady=1)
        self.entries = tk.Listbox(side, height=8, exportselection=False)
        self.entries.pack(fill="both", expand=True, pady=6)
        self.entries.bind("<<ListboxSelect>>", self.show_entry)
        self.entries.bind("<Double-Button-1>", self.edit_entry)
        self.legend = tk.StringVar(value=CHOOSE_LEGEND)
        self.legend_box = ttk.Combobox(side, textvariable=self.legend, values=[CHOOSE_LEGEND, *LEGENDS.values()], state="readonly")
        self.legend_box.pack(fill="x")
        method_bar = ttk.Frame(side)
        method_bar.pack(fill="x", pady=2)
        self.rock_method = tk.StringVar(value=ROCK_METHODS["auto"])
        self.method_box = ttk.Combobox(method_bar, textvariable=self.rock_method, values=list(ROCK_METHODS.values()),
                                       state="readonly", width=25)
        self.method_box.pack(side="left", fill="x", expand=True)
        for box in (self.legend_box, self.method_box):
            box.bind("<<ComboboxSelected>>", self.reclassify)
        ttk.Button(method_bar, text="Пересчитать", command=self.reclassify).pack(side="left")
        ttk.Button(method_bar, text="Сверить слой", command=self.compare_hatch).pack(side="right")
        self.rock_status = tk.StringVar()
        ttk.Label(side, textvariable=self.rock_status, wraplength=355).pack(anchor="w")
        self.show_candidates = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text="Показать кандидаты границ", variable=self.show_candidates,
                        command=self.draw).pack(anchor="w")
        for label, fn in [
            ("Добавить подошву на чертеже", lambda: self.tool("layer", "Щёлкните по границе слоя")),
            ("Уточнить выбранную подошву", self.move_floor),
            ("Добавить интервал оруднения", self.add_ore),
            ("Добавить тектонику или геохимию", lambda: self.tool("overlay",
                "Укажите кровлю и подошву у выбранного ствола. Для точки дважды щёлкните на одной высоте.")),
            ("Предложить слои и интервалы", self.suggest),
            ("Удалить выбранную запись", self.remove_entry),
        ]:
            ttk.Button(side, text=label, command=fn).pack(fill="x", pady=1)
        self.status = tk.StringVar(value="Откройте растр или страницу PDF. Колесо меняет масштаб, правая кнопка перемещает лист.")
        status_bar = ttk.Label(root, textvariable=self.status, padding=6, wraplength=800)
        status_bar.pack(fill="x")
        status_bar.bind("<Configure>", lambda event: status_bar.configure(wraplength=max(100,event.width-12)))
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Button-3>", lambda e: setattr(self, "pan", (e.x, e.y, *self.origin)))
        self.canvas.bind("<B3-Motion>", self.drag)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def discard(self):
        return not self.dirty or messagebox.askyesno("Разметка", "Закрыть текущие изменения без сохранения?")

    def close(self):
        if self.discard():
            self.root.destroy()

    def open_image(self):
        if self.busy:
            return
        file = filedialog.askopenfilename(filetypes=[("Листы и архивы", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.pdf")])
        if file and self.discard():
            if Path(file).suffix.lower() == ".pdf":
                archive = open_archive(file)
                if not len(archive):
                    raise ValueError("В архиве не найдены страницы с листами.")
                page = simpledialog.askinteger("Архив разрезов", f"Страница (1–{len(archive)})",
                                               parent=self.root, initialvalue=1, minvalue=1, maxvalue=len(archive))
                if page is not None:
                    self.load(file, page=page, archive=archive)
            else:
                self.load(file)

    def load(self, file, project=None, page=None, archive=None):
        if project is not None:
            page = project.get("pdf_page")
        max_dim = (project or {}).get("pdf_max_dim", PDF_MAX_DIM)
        data = read_sheet(file, page, max_dim, archive)
        h, w = data.shape[:2]
        if project is not None and project["image_size_px"] != [w, h]:
            raise ValueError("Размер растра отличается от размера сохранённой разметки.")
        self.image = data
        self.rgb = Image.fromarray(cv2.cvtColor(data, cv2.COLOR_BGR2RGB))
        self.project = project if project is not None else {"profiles": [], "image_size_px": [w, h]}
        self.project["image"] = str(Path(file).resolve())
        migrated = uses_retired_catalog(self.project)
        if migrated:
            changed = migrate_sample_project(self.project, data)
        default = "model" if project and project.get("profiles") else "auto"
        self.rock_method.set(ROCK_METHODS.get(self.project.get("rock_method"), ROCK_METHODS[default]))
        recovered = False
        if needs_catalog_recovery(self.project):
            if self.engine is None:
                self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
            recover_catalog_project(self.project, data, self.engine)
            recovered = True
        key = self.project.get("legend")
        if key is None and self.project.get("legend_mode") != "none":
            key = identify_archive(file, archive)
        self.legend.set(LEGENDS.get(key, CHOOSE_LEGEND))
        if key in LEGENDS:
            self.project["legend"] = key
        for profile in self.project["profiles"]:
            nearby_hatch_axes(w, profile["wells"])
        overlays_added = upgrade_overlays(self.project,data)
        tails_added = upgrade_bottom_intervals(self.project,data)
        ore_updated = upgrade_ore_contours(self.project, data)
        if page is not None:
            self.project.update(pdf_page=page, pdf_max_dim=max_dim)
        self.profile = next((p for p in self.project["profiles"] if p["wells"]), None)
        self.well = self.profile["wells"][0] if self.profile else None
        self.rock_status.set("Загружены сохранённые названия пород" if self.profile else "")
        if self.project.get("legend_selection"):
            self.rock_status.set(selection_note(self.project["legend_selection"]))
        if migrated:
            self.rock_status.set(f"Применена легенда приложения 23 · изменено названий {changed}")
        self.bounds = self.anchor = None
        self.mode = ""
        self.dirty = migrated or overlays_added or tails_added or ore_updated or recovered
        self.refresh()
        self.fit()
        self.status.set(f"{Path(file).name}" + (f" · страница {page}" if page else "") + f" · {w} × {h} px")

    def open_review(self):
        if self.busy:
            return
        file = filedialog.askopenfilename(filetypes=[("Разметка", "*.json")])
        if not file or not self.discard():
            return
        self.load_review(file)

    def load_review(self, file):
        project = json.loads(Path(file).read_text(encoding="utf-8-sig"))
        image = source_path(file, project)
        if not image.is_file():
            image = filedialog.askopenfilename(title="Выберите исходный файл разреза")
        if image:
            self.load(image, project)

    def show_whole_sheet(self):
        self.bounds = self.anchor = None
        self.mode = ""
        self.fit()

    def fit(self):
        if self.rgb:
            self.zoom = min(self.canvas.winfo_width()/self.rgb.width, self.canvas.winfo_height()/self.rgb.height)
            self.origin = [0, 0]
            self.draw()

    def wheel(self, e):
        if self.rgb:
            old = self.zoom
            self.zoom = min(8, max(.02, old * (1.3 if e.delta > 0 else 1/1.3)))
            self.origin = [p - (p-o)*self.zoom/old for p,o in zip((e.x,e.y),self.origin)]
            self.draw()

    def drag(self, e):
        x,y,a,b = self.pan
        self.origin = [a+e.x-x, b+e.y-y]
        self.draw()

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        if not self.rgb:
            return
        z = self.zoom
        ox,oy = self.origin
        size = (max(1,canvas.winfo_width()), max(1,canvas.winfo_height()))
        tile = self.rgb.transform(size, Image.Transform.AFFINE, (1/z,0,-ox/z,0,1/z,-oy/z),
                                  Image.Resampling.BILINEAR, fillcolor="#e9eded")
        self.photo = ImageTk.PhotoImage(tile)
        canvas.create_image(0,0,image=self.photo,anchor="nw")
        if self.bounds:
            a,b,c,d = self.bounds
            canvas.create_rectangle(a*z+ox,b*z+oy,c*z+ox,d*z+oy,outline="#8b50ac",width=2)
        for profile in self.project["profiles"]:
            for well in profile["wells"]:
                x,y = well["mouth_px"]
                u,v = well["bottom_px"]
                active = well is self.well
                color = "#d07620" if active else "#008580"
                canvas.create_line(x*z+ox,y*z+oy,u*z+ox,v*z+oy,fill=color,width=3)
                level = resolve_water_level(well, profile.get("vertical_m_per_px"))
                if level.point_px:
                    wx, wy = level.point_px
                    canvas.create_oval(wx*z+ox-4,wy*z+oy-4,wx*z+ox+4,wy*z+oy+4,
                                       fill="#147aa7",outline="white",tags="groundwater")
                if well.get("geometry_reviewed") or well.get("bottom_tick_px")==well["bottom_px"]:
                    canvas.create_line(u*z+ox-5,v*z+oy,u*z+ox+5,v*z+oy,fill=color,width=2)
                if active:
                    sel = self.entries.curselection()
                    def on_trunk(cy):
                        return (x + (u-x)*(cy-y)/(v-y))*z+ox, cy*z+oy
                    contacts = well.get("contacts", [])
                    tail = well.get("bottom_interval")
                    if tail and self.selected_record()[0] == "bottom_interval":
                        canvas.create_line(*on_trunk(tail["top_y_px"]), *on_trunk(tail["bottom_y_px"]),
                                           fill="#a94164", width=5, tags="bottom_interval")
                    for cy in well.get("contact_candidates_px", []) if self.show_candidates.get() else ():
                        if y < cy <= v and all(abs(cy-c["y"]) > 2 for c in contacts):
                            px, py = on_trunk(cy)
                            canvas.create_line(px-6, py, px+6, py, fill="#7e54bf", width=2)
                    for i,contact in enumerate(contacts):
                        cy = contact["y"]
                        px, py = on_trunk(cy)
                        canvas.create_oval(px-5,py-5,px+5,py+5,
                                           fill="#d53030" if sel == (i,) else "#f9ae38")
                    for i, ore in enumerate(iter_ore_intervals(well, profile.get("vertical_m_per_px")), len(contacts)):
                        if ore.top_y_px is None or ore.bottom_y_px is None:
                            continue
                        ax, ay = on_trunk(ore.top_y_px)
                        bx, by = on_trunk(ore.bottom_y_px)
                        color = ORE_COLORS[ore.category]
                        canvas.create_line(ax+9, ay, bx+9, by, fill=color,
                                           width=7 if sel==(i,) else 4, tags="ore_interval")
                        for px, py in ((ax, ay), (bx, by)):
                            canvas.create_line(px+4, py, px+14, py, fill=color, width=2, tags="ore_boundary")
                    start = len(contacts) + len(well.get("ore_intervals", []))
                    for i, entry in enumerate(well.get("overlays", []),start):
                        ax, ay = on_trunk(entry["top_y_px"])
                        bx, by = on_trunk(entry["bottom_y_px"])
                        chemical = entry["kind"] == "geochemical"
                        lane = -19 if chemical else -9
                        color = (entry.get("color_hex") or entry.get("legend_color_hex") or "#55a59a") if chemical else "#74548f"
                        width = 8 if sel==(i,) else 4
                        ax, bx = ax+lane, bx+lane
                        if ay==by:
                            canvas.create_polygon(ax-width,ay,ax,ay-width,ax+width,ay,ax,ay+width,
                                                  fill=color,outline="#33454b",tags="overlay")
                        else:
                            canvas.create_line(ax,ay,bx,by,fill="#33454b",width=width+2,tags="overlay")
                            canvas.create_line(ax,ay,bx,by,fill=color,width=width,tags="overlay")
                        if sel==(i,):
                            for a,b,c,d in entry.get("borders_px",[]):
                                canvas.create_line(a*z+ox,b*z+oy,c*z+ox,d*z+oy,
                                                   fill="#74548f",dash=(4,5),tags="overlay")
                            for cx,cy in ((ax,ay),(bx,by)):
                                canvas.create_line(cx-8,cy,cx+8,cy,fill="#1b3544",width=2,tags="overlay")
                    if well.get("plan_px"):
                        px, py = well["plan_px"]
                        canvas.create_oval(px*z+ox-5, py*z+oy-5, px*z+ox+5, py*z+oy+5, outline="#7051b4", width=2)
        if self.anchor:
            x,y = self.anchor
            canvas.create_oval(x*z+ox-4,y*z+oy-4,x*z+ox+4,y*z+oy+4,fill="#8752af")

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for pi, profile in enumerate(self.project["profiles"]):
            apply_profile_calibration(profile["wells"])
            if refresh_profile_water(self.image, profile["wells"], profile.get("bounds_px"),
                                     self.selected_legend(), self.engine):
                self.dirty = True
            pid = str(pi)
            self.tree.insert("", "end", iid=pid, text=profile["name"], open=True)
            for wi,well in enumerate(profile["wells"]):
                iid = f"{pi}/{wi}"
                level = resolve_water_level(well, profile.get("vertical_m_per_px"))
                water_note = "уровень воды не определён" if level.elevation_m is None else f"вода {level.elevation_m:.2f} м абс."
                review = any(well.get(field) is None for field in ("elevation_m","depth_m"))
                suffix = any(c.isalpha() for c in str(well["number"])) and well.get("ocr_text") and not well.get("labels_reviewed")
                self.tree.insert(pid,"end",iid=iid,text=f"Скважина {well['number']} · {water_note}" + (" · сверить подписи" if review or suffix else ""))
                if well is self.well:
                    self.tree.selection_set(iid)
        self.list_entries()

    def select(self, event=None):
        sel = self.tree.selection()
        if sel:
            previous_well = self.well
            ids = list(map(int,sel[0].split("/")))
            self.profile = self.project["profiles"][ids[0]]
            self.well = self.profile["wells"][ids[1]] if len(ids)>1 else None
            if self.mode in ("move_floor","overlay","water") and self.well is not previous_well:
                self.mode,self.anchor = "",None
            if self.well and not self.busy and not self.mode:
                def value(key):
                    number = self.well.get(key)
                    return "?" if number is None else f"{number:g} м"
                scale = vertical_scale(self.well, self.profile.get("vertical_m_per_px"))
                level = resolve_water_level(self.well, self.profile.get("vertical_m_per_px"))
                water_text = "не определена" if level.elevation_m is None else f"{level.elevation_m:.2f} м абс."
                scale_label = f" · {scale:.5g} м/пикс." if scale is not None else ""
                checked = self.well.get("geometry_reviewed") or self.well.get("bottom_tick_px")==self.well["bottom_px"]
                tip = "" if checked else " · положение забоя требует сверки"
                water_note = level.status if level.source == "Нет измерения" else f"Вода {water_text} · {level.source} · {level.status}"
                self.status.set(f"Скв. {self.well['number']} · устье {value('elevation_m')} · забой {value('depth_m')} от устья"
                                f" · {water_note}{scale_label}{tip}")
            self.list_entries()
            self.draw()

    def list_entries(self):
        self.entries.delete(0,"end")
        if self.well:
            refresh_hatch_contacts(self.image, self.well, self.well.get("contacts", []))
            tail = self.well.get("bottom_interval")
            bottom = self.well["bottom_px"][1]
            top = max((c["y"] for c in self.well.get("contacts", [])), default=self.well["mouth_px"][1])
            if "bottom_interval" in self.well and (
                    (tail is None and top < bottom) or
                    (tail is not None and (tail["top_y_px"], tail["bottom_y_px"]) != (top, bottom))):
                if self.selected_legend():
                    self.well["bottom_interval"] = classify_bottom_interval(
                        self.image, self.well, self.selected_legend(), self.selected_rock_method())
            scale = self.profile.get("vertical_m_per_px") if self.profile else None
            for c in self.well.get("contacts",[]):
                height = absolute_elevation_at(self.well, c["y"], scale)
                position = f"{height:.2f} м абс." if height is not None else f"{c['y']:g} px · нет абс. отметки"
                self.entries.insert("end", f"{position}   {c.get('lithology') or 'Порода требует сверки'}")
            for ore in iter_ore_intervals(self.well, scale):
                self.entries.insert("end", f"Руда   {ore.top_depth_m:g}–{ore.bottom_depth_m:g} м от устья   {ORE_LABELS[ore.category]}")
            for entry in self.well.get("overlays",[]):
                top, bottom = entry["top_y_px"],entry["bottom_y_px"]
                upper = absolute_elevation_at(self.well, top, scale)
                lower = absolute_elevation_at(self.well, bottom, scale)
                if upper is None or lower is None:
                    extent = (f"{top:g}" if top==bottom else f"{top:g}–{bottom:g}") + " px"
                else:
                    extent = (f"{upper:.2f}" if top==bottom else f"{upper:.2f}–{lower:.2f}") + " м абс."
                group = "Тектоника" if entry["kind"]=="tectonic" else "Геохимия"
                self.entries.insert("end",f"{group}   {extent}   {entry['name']}")
            tail = self.well.get("bottom_interval")
            if tail:
                upper, lower = (absolute_elevation_at(self.well, tail[k], scale)
                                for k in ("top_y_px", "bottom_y_px"))
                extent = (f"{upper:.2f}–{lower:.2f} м абс." if upper is not None and lower is not None
                          else f"{tail['top_y_px']:g}–{tail['bottom_y_px']:g} px")
                self.entries.insert("end", f"До забоя   {extent}   {tail.get('lithology') or 'Порода требует сверки'}")

    def selected_record(self):
        selected = self.entries.curselection()
        if selected and self.well:
            index = selected[0]
            for field in ("contacts", "ore_intervals", "overlays"):
                size = len(self.well.get(field, []))
                if index < size:
                    return field, index
                index -= size
            if index == 0 and self.well.get("bottom_interval"):
                return "bottom_interval", 0
        return None, None

    def show_entry(self, event=None):
        field, index = self.selected_record()
        if field == "bottom_interval":
            tail = self.well[field]
            reason = tail.get("review_reason") or tail.get("hatch_match",{}).get("review_reason")
            self.status.set(" · ".join(filter(None, (tail.get("source") or "Интервал до забоя", reason))))
        if field=="overlays":
            entry = self.well[field][index]
            self.status.set(" · ".join(filter(None,(entry["name"],entry.get("source"),
                            "Требуется сверка" if entry.get("review") else None))))
        if field == "ore_intervals":
            ore = list(iter_ore_intervals(self.well, self.profile.get("vertical_m_per_px")))[index]
            heights = (f"Кровля {ore.top_elevation_m:g} м абс. · подошва {ore.bottom_elevation_m:g} м абс."
                       if ore.top_elevation_m is not None and ore.bottom_elevation_m is not None
                       else "Абсолютные отметки требуют высотной привязки")
            grade = ore.entry.get("grade_percent")
            mean_grade = f"Среднее содержание {str(grade).replace('.', ',')} %" if grade is not None else ""
            self.status.set(" · ".join(filter(None, (heights, ORE_LABELS[ore.category], mean_grade,
                                                    ore.source, ore.entry.get("grade_note"), ore.review_issue))))
        self.draw()

    def focus_well(self, event=None):
        if event is not None:
            row = self.tree.identify_row(event.y)
            if not row:
                return
            self.tree.selection_set(row)
            self.select()
        if self.well:
            x1, y1 = self.well["mouth_px"]
            x2, y2 = self.well["bottom_px"]
            width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.zoom = min(4, .75 * height / max(1, y2-y1), .75 * width / max(1, abs(x2-x1)))
            self.origin = [(width-(x1+x2)*self.zoom)/2, (height-(y1+y2)*self.zoom)/2]
            self.draw()
            return "break"

    def selected_legend(self):
        return next((key for key, name in LEGENDS.items() if name == self.legend.get()), None)

    def selected_rock_method(self):
        return next(key for key, title in ROCK_METHODS.items() if title == self.rock_method.get())

    def set_busy(self, busy):
        self.busy = busy
        for box in (self.legend_box, self.method_box):
            box.configure(state="disabled" if busy else "readonly")

    def reclassify(self, event=None):
        if self.busy or self.project is None:
            return
        legend, method = self.selected_legend(), self.selected_rock_method()
        previous_legend = self.project.get("legend")
        previous_method = self.project.get("rock_method", "model")
        previous_selection = self.project.get("legend_selection")
        explicit = legend is not None and (legend != previous_legend or getattr(event, "widget", None) is self.legend_box)
        if legend is None:
            self.rock_status.set("При распознавании всего листа программа подберёт легенду из общей базы")
            return
        if not self.project["profiles"]:
            self.project.update(legend=legend, rock_method=method)
            self.rock_status.set("Выбранный классификатор будет применён при распознавании")
            return
        self.set_busy(True)
        self.rock_status.set("Идёт пересчёт пород по всем скважинам листа…")
        result = queue.Queue()

        def worker():
            try:
                updates = []
                for profile in self.project["profiles"]:
                    for well in profile["wells"]:
                        overlays = overlays_for_well(self.image,well,legend)
                        draft = well | {"overlays":overlays,"overlay_legend":legend}
                        contacts, count, changed = reclassified_contacts(self.image, draft, legend, method,
                                                                          profile.get("vertical_m_per_px"))
                        tail = classify_bottom_interval(self.image, draft | {"contacts":contacts}, legend, method)
                        ore_update = None
                        if explicit and previous_selection:
                            from section_intervals import interval_labels, reconcile_intervals
                            from section_ore_contours import ore_contours
                            if self.engine is None:
                                self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                            bounds = profile.get("bounds_px")
                            scale = profile.get("vertical_m_per_px")
                            labels = interval_labels(self.image, self.engine, well, bounds)
                            contours = ore_contours(self.image, well, scale, legend)
                            ore_update = reconcile_intervals(labels, contours, vertical_scale(well, scale),
                                                             use_printed_grade=legend == "appendix9", legend=legend)
                        updates.append((well, overlays, contacts, count, changed, tail, ore_update))
                result.put(updates)
            except Exception as exc:
                result.put(exc)

        def finish():
            if result.empty():
                self.root.after(70, finish)
                return
            updates = result.get()
            self.set_busy(False)
            if isinstance(updates, Exception):
                self.legend.set(LEGENDS.get(previous_legend, CHOOSE_LEGEND))
                self.rock_method.set(ROCK_METHODS[previous_method])
                self.rock_status.set(f"Пересчёт не выполнен. {updates}")
                return
            selected = self.entries.curselection()
            total = checked = changed = bottom_checked = 0
            for well, overlays, contacts, n, different, tail, ore_update in updates:
                bottom_checked += bool(tail and not tail.get("rock_reviewed"))
                well.update(contacts=contacts,overlays=overlays,overlay_legend=legend,bottom_interval=tail)
                if ore_update is not None:
                    replace_automatic_ore(well, ore_update)
                    for field in ("layer_search", "ore_search", "ore_candidates_px"):
                        well.pop(field, None)
                if n:
                    well["interpretation"] = f"{ROCK_METHODS[method]} · {LEGENDS[legend]}"
                total += len(contacts)
                checked += n
                changed += different
            self.project.update(legend=legend, rock_method=method)
            if explicit:
                self.project.pop("legend_selection", None)
                self.project.pop("legend_mode", None)
                for profile in self.project["profiles"]:
                    profile.pop("legend_selection", None)
            self.dirty = True
            self.refresh()
            if selected:
                self.entries.selection_set(selected[0])
            self.draw()
            self.rock_status.set(f"Пересчитано {checked} · названия изменились у {changed} · сохранено ручных {total-checked}"
                                 f" · проверено интервалов до забоя {bottom_checked}")

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(70, finish)

    def compare_hatch(self):
        floor = self.selected_floor()
        terminal = self.selected_record()[0] == "bottom_interval"
        if terminal:
            floor = self.well["bottom_interval"]
        legend = self.selected_legend()
        if self.busy or floor is None or legend is None:
            self.status.set("Выберите скважину, слой и легенду для сравнения.")
            return
        method = resolve_rock_method(legend, self.selected_rock_method())
        key = legend
        end = floor["bottom_y_px"] if terminal else floor["y"]
        previous = max((c["y"] for c in self.well["contacts"] if c["y"] < end),
                       default=self.well["mouth_px"][1])
        if terminal:
            evidence = floor.get("hatch_match",{})
            flanks = evidence.get("flanks",[])
            boxes = [f["region_px"] for f in flanks]
            mx, my = self.well["mouth_px"]
            bx, by = self.well["bottom_px"]
            left = min((b[0] for b in boxes), default=max(0,min(mx,bx)-65))
            right = max((b[2] for b in boxes), default=max(mx,bx)+66)
            top = min((b[1] for b in boxes), default=previous)
            patch = self.image[round(top):round(end)+1, round(left):round(right)]
            names = dict.fromkeys([floor.get("lithology"), *(f.get("candidate") for f in flanks)])
            ranked = [(name,None) for name in names if name][:2]
            verdict = evidence.get("review_reason") or floor.get("review_reason") or floor["source"]
        else:
            if method == "synthetic":
                local = crowded_ornament(self.image,self.well,previous,end)
                patch, box = local if local is not None else interval_ornament(self.image,self.well,previous,end)
            else:
                box = layer_patch_box(self.image, self.well, previous, end)
                l,t,r,b = box
                patch = self.image[t:b,l:r]
            patch = clean_tectonic_patch(patch,box,self.well.get("overlays",()))
        if not terminal and method == "model":
            contacts = classify_floors(self.image,self.well,[c["y"] for c in self.well["contacts"]],
                                       legend,method,self.profile.get("vertical_m_per_px"))
            name = next((c["lithology"] for c in contacts if c["y"] == floor["y"]), None)
            ranked = [(name,None)]
            verdict = "Предсказание штатного классификатора" if name else "Недостаточно данных для определения породы"
        elif not terminal:
            match = match_hatch(patch,key,method)
            ranked = [(match.name,match.score),(match.runner_up,match.runner_up_score)]
            if not match.name:
                verdict = "На фрагменте недостаточно читаемых штрихов"
            elif method == "synthetic":
                verdict = "Образцы упорядочены по средним голосам модели на фрагментах слоя"
                if match.legend_checks:
                    verdict = ("В легенде совпали " + ", ".join(match.legend_checks)
                               + f". Первым по голосам был вариант «{match.original_vote[0]}» ({match.original_vote[1]:.0%}).")
                reason = floor.get("hatch_match",{}).get("review_reason") or match.review_reason
                if reason:
                    verdict += "\nТребуется сверка — " + reason
            else:
                verdict = "Первый образец прошёл порог сходства" if match.accepted else "Требуется ручная сверка"
        win = tk.Toplevel(self.root)
        win.title(f"Скважина {self.well['number']} · приложение {key.removeprefix('appendix')}")
        win.transient(self.root)
        win.grab_set()
        ttk.Label(win, text=f"{ROCK_METHODS[method]} · {previous:g}–{end:g} px",
                  font=("Arial",13,"bold")).grid(row=0,column=0,columnspan=3,pady=8)
        names, swatches = legend_swatches(key)
        win.images = []
        def display(col, title, array, caption):
            ttk.Label(win,text=title).grid(row=1,column=col,padx=10,pady=5)
            if array is not None and array.size:
                thumb = Image.fromarray(cv2.cvtColor(array,cv2.COLOR_BGR2RGB))
                scale = min(3.,245/thumb.width,145/thumb.height)
                thumb = thumb.resize((max(1,round(scale*thumb.width)),max(1,round(scale*thumb.height))),
                                     Image.Resampling.NEAREST)
                photo = ImageTk.PhotoImage(thumb,master=win)
                win.images.append(photo)
                ttk.Label(win,image=photo).grid(row=2,column=col,padx=10)
            ttk.Label(win,text=caption,wraplength=235).grid(row=3,column=col,padx=12,pady=8,sticky="n")
        patch_title = "Штриховка между границами" if method == "synthetic" else "Фрагмент слоя"
        if terminal:
            patch_title = "Исходный рисунок у забоя"
        display(0,patch_title,patch,"В проекте — "+(floor.get("lithology") or "порода не указана"))
        def choose(name):
            floor.update(lithology=name,source="Проверено пользователем",rock_reviewed=True)
            floor.pop("hatch_match",None)
            self.dirty = True
            self.list_entries()
            self.draw()
            win.destroy()
        for col,(name,score) in enumerate(ranked,1):
            if name is not None:
                score_label = "голоса модели" if method == "synthetic" else "сходство"
                title = (f"Образец {col} · {score_label} {score:.1%}" if score is not None else "Предложенная порода")
                display(col,title,swatches[names.index(name)] if name in names else None,name)
                ttk.Button(win,text="Подтвердить эту породу",command=lambda n=name:choose(n)).grid(row=4,column=col,pady=6)
        ttk.Label(win,text=verdict).grid(row=5,column=0,columnspan=3,pady=8)

    def tool(self, mode, text):
        if self.busy or self.image is None or (mode not in ("new","region","ruler") and not self.well):
            return
        if mode=="ruler" and self.profile is None:
            self.status.set("Выберите профиль в списке.")
            return
        self.mode,self.anchor = mode,None
        self.status.set(text)

    def selected_floor(self):
        selected = self.entries.curselection()
        contacts = self.well.get("contacts", []) if self.well else []
        return contacts[selected[0]] if selected and selected[0] < len(contacts) else None

    def move_floor(self):
        if self.busy or self.image is None or self.well is None:
            return
        floor = self.selected_floor()
        if floor is None:
            self.status.set("Выделите подошву в списке слоёв.")
            return
        x1, y1 = self.well["mouth_px"]
        x2, y2 = self.well["bottom_px"]
        y = floor["y"]
        x = x1 + (x2-x1)*(y-y1)/(y2-y1)
        self.zoom = min(4, max(2, self.zoom))
        self.origin = [self.canvas.winfo_width()/2-x*self.zoom, self.canvas.winfo_height()/2-y*self.zoom]
        self.tool("move_floor", "Щёлкните по верному положению подошвы на разрезе.")
        self.draw()

    def floor_available(self, y, current=None):
        if not self.well["mouth_px"][1] < y <= self.well["bottom_px"][1]:
            self.status.set("Выберите подошву между устьем и забоем.")
            return False
        if any(c is not current and c["y"] == y for c in self.well.get("contacts", [])):
            self.status.set("На этой высоте уже есть подошва.")
            return False
        return True

    def click(self,e):
        if self.busy or self.rgb is None:
            return
        x,y = [round((p-o)/self.zoom) for p,o in zip((e.x,e.y),self.origin)]
        if not (0 <= x < self.rgb.width and 0 <= y < self.rgb.height):
            return
        if self.mode in ("ends","plan","layer","move_floor","overlay","water") and self.well is None:
            self.status.set("Выберите скважину в списке.")
            return
        if self.mode in ("region","ends","new","ruler"):
            if self.anchor is None:
                self.anchor = [x,y]
                self.draw()
                return
            a,b = self.anchor
            if self.mode=="region":
                if x==a or y==b:
                    return
                self.bounds = [min(x,a),min(y,b),max(x,a)+1,max(y,b)+1]
                self.status.set("Область выделена. Нажмите «Распознать».")
            elif self.mode=="ruler":
                distance = math.hypot(x-a,y-b)
                if distance < 1:
                    return
                metres = simpledialog.askfloat("Масштаб плана", "Расстояние между делениями, м",
                                               parent=self.root, minvalue=.000001)
                if metres is None:
                    self.mode,self.anchor="",None
                    self.draw()
                    return
                self.profile.update(horizontal_m_per_px=metres/distance, plan_ruler={"points":[[a,b],[x,y]], "metres":metres})
                self.dirty = True
            elif y>b:
                if self.mode=="ends" and any(o.get("manual") and (o["top_y_px"]<b or o["bottom_y_px"]>y)
                                             for o in self.well.get("overlays",())):
                    self.status.set("За пределами нового ствола остаётся ручной интервал. Сначала уточните его границы.")
                    self.anchor = None
                    return
                if self.mode=="new":
                    number = simpledialog.askstring("Скважина","Номер скважины")
                    if not number:
                        return
                    if self.profile is None:
                        self.profile = {"name":f"Профиль {len(self.project['profiles'])+1}","wells":[],"bounds_px":self.bounds}
                        self.project["profiles"].append(self.profile)
                    self.well = dict(number=number,elevation_m=None,depth_m=None,water_depth_m=None,contacts=[],ore_intervals=[])
                    self.profile["wells"].append(self.well)
                self.well.update(mouth_px=[a,b],bottom_px=[x,y],geometry_reviewed=True)
                nearby_hatch_axes(self.image.shape[1], self.profile["wells"])
                self.well.pop("bottom_tick_px", None)
                self.well.pop("surface_marker_px", None)
                self.well.pop("height_references", None)
                self.well.pop("prefer_signed_scale", None)
                if self.mode=="ends" and self.selected_legend():
                    self.well["overlays"] = overlays_for_well(self.image,self.well,self.selected_legend())
                    self.well["overlay_legend"] = self.selected_legend()
                    for row in self.well.get("contacts",[]):
                        evidence = row.get("hatch_match",{})
                        evidence.pop("region_px",None)
                        evidence.pop("geometry_px",None)
                if self.selected_legend():
                    self.well["bottom_interval"] = classify_bottom_interval(
                        self.image, self.well, self.selected_legend(), self.selected_rock_method())
                self.dirty = True
            else:
                self.status.set("Выберите забой ниже устья.")
                return
        elif self.mode == "water":
            mx, my = self.well["mouth_px"]
            bx, by = self.well["bottom_px"]
            if by <= my or not my <= y <= by:
                self.status.set("Укажите уровень в пределах выбранного ствола.")
                return
            axis = mx + (bx-mx)*(y-my)/(by-my)
            if abs(x-axis)*self.zoom > 12:
                self.status.set("Щёлкните на оси выбранной скважины.")
                return
            self.well["groundwater"] = dict(status="manual", point_px=[round(axis,2),y],
                                            geometry_px=[mx,my,bx,by])
            self.well["water_depth_reviewed"] = False
            self.dirty = True
        elif self.mode=="overlay":
            if not self.well["mouth_px"][1] <= y <= self.well["bottom_px"][1]:
                self.status.set("Выберите положение между устьем и забоем выбранной скважины.")
                return
            if self.anchor is None:
                self.anchor = [x,y]
                self.draw()
                return
            top, bottom = sorted((self.anchor[1],y))
            self.mode,self.anchor = "",None
            draft = dict(kind="tectonic",top_y_px=top,bottom_y_px=bottom)
            self.edit_overlay(draft)
            self.draw()
            return
        elif self.mode=="plan":
            self.well["plan_px"]=[x,y]
            self.dirty=True
        elif self.mode=="layer":
            if not self.floor_available(y):
                return
            rock=simpledialog.askstring("Литология","Описание слоя по легенде")
            if rock is None:
                return
            self.well.setdefault("contacts",[]).append({"y":y,"lithology":rock, "source":"Проверено пользователем"})
            self.well["contacts"].sort(key=lambda c:c["y"])
            self.dirty=True
        elif self.mode == "move_floor":
            floor = self.selected_floor()
            if floor is None:
                self.status.set("Выделите подошву в списке слоёв.")
                return
            if not self.floor_available(y, floor):
                return
            floor["rock_reviewed"] = not automatic_rock(floor)
            floor["y"] = y
            if "hatch_match" not in floor:
                floor["source"] = "Проверено пользователем"
            contacts = self.well["contacts"]
            contacts.sort(key=lambda c: c["y"])
            self.dirty = True
            self.mode, self.anchor = "", None
            self.list_entries()
            self.entries.selection_set(contacts.index(floor))
            self.status.set(f"Подошва уточнена · Y = {y} px")
            self.draw()
            return
        else:
            for pi,p in enumerate(self.project["profiles"]):
                for wi,w in enumerate(p["wells"]):
                    a,b=w["mouth_px"]
                    c,d=w["bottom_px"]
                    if b<=y<=d and abs(x-a-(c-a)*(y-b)/(d-b))*self.zoom<12:
                        self.tree.selection_set(f"{pi}/{wi}")
                        return
            return
        self.mode,self.anchor="",None
        self.refresh()
        self.draw()

    def edit_labels(self):
        if self.busy or not self.well:
            return
        change={}
        for key,label in [("number","Номер"),("elevation_m","Отметка устья, м"),("depth_m","Глубина забоя, м"),
                          ("water_depth_m","Глубина до воды, м")]:
            val=self.well.get(key)
            text=simpledialog.askstring("Подписи",label,initialvalue="" if val is None else str(val))
            if text is None:
                return
            if key == "number":
                if not text.strip():
                    raise ValueError("Укажите номер скважины.")
                change[key] = text.strip()
            else:
                number = float(text.replace(",",".")) if text.strip() else None
                if number is not None and (not math.isfinite(number) or key=="depth_m" and number<=0
                                           or key=="water_depth_m" and number<0):
                    raise ValueError(f"Проверьте поле «{label}».")
                change[key] = number
        observation = self.well.get("groundwater") or {}
        changed_depth = change["water_depth_m"] != self.well.get("water_depth_m")
        # Подтверждение других подписей не отменяет графически выбранный уровень.
        self.well["water_depth_reviewed"] = bool(change["water_depth_m"] is not None and
            (changed_depth or self.well.get("water_depth_reviewed", self.well.get("labels_reviewed", False))
             or not observation.get("point_px")))
        if changed_depth and change["water_depth_m"] is not None and observation.get("status") == "manual":
            self.well.pop("groundwater")
        self.well.update(change)
        self.well["labels_reviewed"] = True
        self.dirty=True
        self.refresh()

    def set_scale(self):
        if self.profile is None or self.busy:
            return
        scale=simpledialog.askfloat("Масштаб","Метров на пиксель для скважин без собственного масштаба",
                                    initialvalue=self.profile.get("vertical_m_per_px"),minvalue=0.000001)
        if scale is not None:
            self.profile["vertical_m_per_px"]=scale
            self.dirty=True
            self.refresh()
            self.draw()

    def add_ore(self):
        if self.busy or not self.well:
            return
        upper=simpledialog.askfloat("Оруднение","Глубина кровли, м",minvalue=0)
        if upper is None:
            return
        lower=simpledialog.askfloat("Оруднение","Глубина подошвы, м",minvalue=upper)
        if lower is None or lower<=upper:
            return
        high=messagebox.askyesnocancel("Категория","Бортовое содержание ≥ 0,01 %?")
        if high is not None:
            self.well.setdefault("ore_intervals",[]).append(dict(category=">=0.01" if high else "<0.01",
                top_depth_m=upper,bottom_depth_m=lower,source="Проверено пользователем"))
            self.dirty=True
            self.list_entries()
            self.draw()

    def suggest(self):
        if self.busy or not self.well:
            return
        selected = self.selected_legend()
        if selected is None:
            self.status.set("Выберите легенду этого разреза для определения пород.")
            return
        if self.engine is None:
            self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        overlays = overlays_for_well(self.image,self.well,selected)
        draft = self.well | {"overlays":overlays,"overlay_legend":selected}
        markers,ore=suggestions(self.image, draft, self.profile.get("vertical_m_per_px"),
                                self.engine, self.profile.get("bounds_px"), legend=selected, rock_method=self.selected_rock_method())
        ore_action = "обновить автоматические интервалы руды" if selected in CONTOUR_LEGENDS else "добавить интервалы руды"
        if messagebox.askyesno(self.legend.get(), f"Добавить слои ({len(markers)}), {ore_action} ({len(ore)}) и обновить наложенные интервалы ({len(overlays)})?"):
            self.well.update(overlays=overlays,overlay_legend=selected)
            self.project["legend"] = selected
            self.project["rock_method"] = self.selected_rock_method()
            self.well["interpretation"]=f"Подсказки · {self.legend.get()}"
            contacts=self.well.setdefault("contacts",[])
            contacts.extend(c for c in markers if all(abs(c["y"]-v["y"])>1 for v in contacts))
            contacts.sort(key=lambda c:c["y"])
            self.well["bottom_interval"] = classify_bottom_interval(
                self.image,self.well,selected,self.selected_rock_method())
            if selected in CONTOUR_LEGENDS:
                replace_automatic_ore(self.well, ore, keep_unmatched=True)
            else:
                intervals=self.well.setdefault("ore_intervals",[])
                intervals.extend(o for o in ore if not any(abs(o["top_depth_m"]-v["top_depth_m"])<.001 and
                                 abs(o["bottom_depth_m"]-v["bottom_depth_m"])<.001 for v in intervals))
            self.dirty=True
            self.list_entries()
            self.draw()

    def remove_entry(self):
        field, i = self.selected_record()
        if not self.busy and field:
            if field == "bottom_interval":
                self.well[field].update(lithology=None, source="Проверено пользователем · порода не определена", rock_reviewed=True)
                self.well[field].pop("hatch_match", None)
            else:
                self.well[field].pop(i)
            self.dirty=True
            self.list_entries()
            self.draw()

    def edit_overlay(self, entry, index=None):
        edited = OverlayDialog(self.root,entry,self.well,self.selected_legend()).result
        if edited is None:
            return
        overlays = self.well.setdefault("overlays",[])
        if index is None:
            overlays.append(edited)
        else:
            original = entry.get("replaces_detection")
            if original is None and not entry.get("manual"):
                original = {key:entry[key] for key in ("kind","name","top_y_px","bottom_y_px")}
            if original is not None:
                edited["replaces_detection"] = original
            overlays[index] = edited
        self.dirty = True
        self.list_entries()
        selected = len(self.well.get("contacts",[]))+len(self.well.get("ore_intervals",[]))
        selected += len(overlays)-1 if index is None else index
        self.entries.selection_set(selected)
        self.entries.see(selected)
        self.show_entry()

    def edit_entry(self, event=None):
        field, i = self.selected_record()
        if self.busy or field is None:
            return
        if field=="overlays":
            self.edit_overlay(self.well[field][i],i)
            return
        if field == "bottom_interval":
            entry = self.well[field]
            name = simpledialog.askstring("Слой до забоя", "Литология", initialvalue=entry.get("lithology") or "")
            if name is not None:
                entry.update(lithology=name or None, source="Проверено пользователем", rock_reviewed=True)
                entry.pop("hatch_match", None)
                self.dirty = True
                self.list_entries()
            return
        contacts=self.well.get("contacts",[])
        if field=="contacts":
            entry=contacts[i]
            name=simpledialog.askstring("Слой","Литология",initialvalue=entry.get("lithology",""))
            if name is None:
                return
            y=simpledialog.askfloat("Слой","Положение подошвы по Y, px",initialvalue=entry["y"],
                                    minvalue=self.well["mouth_px"][1]+.01,maxvalue=self.well["bottom_px"][1])
            if y is None or not self.floor_available(y, entry):
                return
            entry.update(y=y,lithology=name,source="Проверено пользователем",rock_reviewed=True)
            entry.pop("hatch_match",None)
            contacts.sort(key=lambda c:c["y"])
        else:
            entry=self.well["ore_intervals"][i]
            vertical = entry.get("depth_reference") == "vertical" or (entry.get("source") or "").startswith("Цветной контур")
            reference = "по вертикали" if vertical else "по стволу"
            upper=simpledialog.askfloat("Интервал",f"Глубина кровли {reference}, м",initialvalue=entry["top_depth_m"],minvalue=0)
            if upper is None:
                return
            lower=simpledialog.askfloat("Интервал",f"Глубина подошвы {reference}, м",initialvalue=entry["bottom_depth_m"],minvalue=upper+.0001)
            if lower is None:
                return
            high=messagebox.askyesnocancel("Категория","Бортовое содержание ≥ 0,01 %?")
            if high is None:
                return
            if vertical:
                entry["depth_reference"] = "vertical"
            if entry.get("review_issue"):
                entry["original_review_issue"] = entry.pop("review_issue")
            entry.update(category=">=0.01" if high else "<0.01",top_depth_m=upper,bottom_depth_m=lower,source="Проверено пользователем")
        self.dirty=True
        self.list_entries()
        self.draw()

    def remove_well(self):
        if not self.busy and self.well and messagebox.askyesno("Удалить",f"Удалить скважину {self.well['number']} из разметки?"):
            self.profile["wells"].remove(self.well)
            nearby_hatch_axes(self.image.shape[1], self.profile["wells"])
            self.well=None
            self.dirty=True
            self.refresh()
            self.draw()

    def recognize(self):
        if self.image is None or self.busy:
            return
        bounds=self.bounds
        existing = self.project["profiles"]
        previous = next((p for p in existing if p.get("bounds_px")==bounds), None)
        if (bounds is None and existing) or previous:
            question = ("Заново распознать весь лист и заменить разметку всех его профилей?"
                        if bounds is None else "Заменить разметку выбранной области результатом OCR?")
            if not messagebox.askyesno("Повторное распознавание", question):
                return
        self.set_busy(True)
        key = self.selected_legend()
        prior_selection = self.project.get("legend_selection")
        selected_by_catalog = prior_selection and key == prior_selection.get("legend")
        # A partial rerun belongs to the same sheet as previously processed profiles.
        keep_sheet_legend = bounds is not None and existing and self.project.get("legend") and key is None
        if keep_sheet_legend:
            key = self.project["legend"]
            selected_by_catalog = bool(prior_selection)
        rock_method = self.selected_rock_method()
        self.status.set("Идёт локальное распознавание…")
        def worker():
            try:
                if self.engine is None:
                    self.engine=RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                profiles = []
                areas = [bounds] if bounds is not None else profile_regions(self.image)
                for index, area in enumerate(areas, 1):
                    prior = next((p for p in existing if p.get("bounds_px")==area), {})
                    wells = detect_profile(self.image, self.engine, area)
                    number = index if bounds is None else len(existing)+1
                    profiles.append({"name":f"Профиль {number}", **prior, "bounds_px":area, "wells":wells})
                legend, selection = complete_profiles(self.image, profiles, self.engine,
                    None if selected_by_catalog else key, rock_method,
                    selection=prior_selection if selected_by_catalog and bounds is not None else None)
                self.results.put((profiles, legend, selection))
            except Exception as exc:
                self.results.put(exc)
        threading.Thread(target=worker,daemon=True).start()
        def finish():
            if self.results.empty():
                self.root.after(150,finish)
                return
            result=self.results.get()
            self.set_busy(False)
            if isinstance(result,Exception):
                self.status.set(str(result))
                return
            result, legend, selection = result
            if bounds is None:
                self.project["profiles"] = result
            elif previous is None:
                existing.extend(result)
            else:
                existing[existing.index(previous)] = result[0]
            self.project.update(legend=legend, rock_method=rock_method)
            self.project.pop("legend_mode", None)
            self.legend.set(LEGENDS[legend])
            if selection:
                self.project["legend_selection"] = selection
            else:
                self.project.pop("legend_selection", None)
            self.profile = next((p for p in result if p["wells"]),result[0])
            self.well = next(iter(self.profile["wells"]), None)
            found = [w for p in result for w in p["wells"]]
            self.dirty=True
            layer_count = sum(len(w.get("contacts",[])) + bool(w.get("bottom_interval")) for w in found)
            label = selection_note(selection) if selection else ROCK_METHODS[rock_method]
            self.rock_status.set(f"{label} · слоёв {layer_count}")
            self.refresh()
            self.draw()
            message = "Сверьте названия по исходному чертежу." if selection else "Сверьте подписи и контакты."
            self.status.set(f"Профилей {len(result)}, найдено скважин {len(found)}. {message}")
        self.root.after(150,finish)

    def save(self):
        if self.busy:
            self.status.set("Дождитесь окончания расчёта перед сохранением проекта.")
            return
        if self.project and not self.busy:
            out=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("Разметка","*.json")])
            if out:
                save_project(self.project, out)
                self.dirty=False

    def export(self):
        if self.busy:
            self.status.set("Дождитесь окончания расчёта перед выгрузкой в Excel.")
            return
        if self.project and not self.busy:
            out=filedialog.asksaveasfilename(defaultextension=".xlsx",filetypes=[("Excel","*.xlsx")])
            if out:
                n=export_workbook(self.project,out)
                self.status.set(f"Сохранено {n} скважин · {out}")

    def model(self):
        if not self.profile:
            return
        from section_model import show_model
        profile = self.profile
        def locate(well):
            pi = self.project["profiles"].index(profile)
            wi = profile["wells"].index(well)
            self.tree.selection_set(f"{pi}/{wi}")
            self.tree.see(f"{pi}/{wi}")
        show_model(self.root,profile,on_select=locate,selected_well=self.well["number"] if self.well else None)

    def show_legend(self):
        from section_legend_view import show_legend_window
        key = self.selected_legend()
        if key is None:
            self.status.set("Выберите легенду разреза в списке над кнопкой предложения слоёв.")
            return
        return show_legend_window(self.root, key)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Окно проверки геологических разрезов")
    parser.add_argument("project", nargs="?", type=Path, help="Открыть сохранённую разметку JSON")
    args = parser.parse_args()
    root=tk.Tk()
    root.report_callback_exception=lambda t,v,tb: messagebox.showerror("Недра", str(v))
    cv2.setNumThreads(2)
    workbench=Workbench(root)
    if args.project:
        root.after(80, lambda: workbench.load_review(args.project))
    root.mainloop()
