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
from section_calibration import apply_profile_calibration, vertical_scale
from section_export import export_workbook
from section_geology import LEGEND, LEGENDS, interpret_profile, sample_catalog, suggestions
from section_legend_model import SOURCES, identify_archive
from section_source import PDF_MAX_DIM, read_sheet, save_project, source_path


CHOOSE_LEGEND = "Выберите легенду разреза"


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
            ("Весь лист", self.fit), ("Легенда", self.show_legend),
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
            ("Вертикальный масштаб профиля", self.set_scale),
            ("Положение устья на плане", lambda: self.tool("plan", "Щёлкните устье этой скважины на плане")),
            ("Измерить масштаб плана", lambda: self.tool("ruler", "Щёлкните два деления масштабной линейки")),
            ("Удалить скважину", self.remove_well),
        ]:
            ttk.Button(side, text=label, command=fn).pack(fill="x", pady=1)
        self.entries = tk.Listbox(side, height=8, exportselection=False)
        self.entries.pack(fill="both", expand=True, pady=6)
        self.entries.bind("<<ListboxSelect>>", lambda _: self.draw())
        self.entries.bind("<Double-Button-1>", self.edit_entry)
        self.legend = tk.StringVar(value=CHOOSE_LEGEND)
        ttk.Combobox(side, textvariable=self.legend, values=[CHOOSE_LEGEND, *LEGENDS.values()], state="readonly").pack(fill="x")
        for label, fn in [
            ("Добавить подошву на чертеже", lambda: self.tool("layer", "Щёлкните по границе слоя")),
            ("Уточнить выбранную подошву", self.move_floor),
            ("Добавить интервал оруднения", self.add_ore),
            ("Предложить слои и интервалы", self.suggest),
            ("Удалить выбранную запись", self.remove_entry),
        ]:
            ttk.Button(side, text=label, command=fn).pack(fill="x", pady=1)
        self.status = tk.StringVar(value="Откройте растр или страницу PDF. Колесо меняет масштаб, правая кнопка перемещает лист.")
        ttk.Label(root, textvariable=self.status, padding=6).pack(fill="x")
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
        key = self.project.get("legend") or identify_archive(file, archive)
        self.legend.set(LEGENDS.get(key, CHOOSE_LEGEND))
        if key in LEGENDS:
            self.project["legend"] = key
        if page is not None:
            self.project.update(pdf_page=page, pdf_max_dim=max_dim)
        self.profile = next((p for p in self.project["profiles"] if p["wells"]), None)
        self.well = self.profile["wells"][0] if self.profile else None
        self.bounds = self.anchor = None
        self.mode = ""
        self.dirty = False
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
                canvas.create_line(x*z+ox,y*z+oy,u*z+ox,v*z+oy,fill="#d07620" if active else "#008580",width=3)
                if active:
                    sel = self.entries.curselection()
                    def on_trunk(cy):
                        return (x + (u-x)*(cy-y)/(v-y))*z+ox, cy*z+oy
                    contacts = well.get("contacts", [])
                    for cy in well.get("contact_candidates_px", []):
                        if y < cy <= v and all(abs(cy-c["y"]) > 2 for c in contacts):
                            px, py = on_trunk(cy)
                            canvas.create_line(px-6, py, px+6, py, fill="#7e54bf", width=2)
                    for i,contact in enumerate(contacts):
                        cy = contact["y"]
                        px, py = on_trunk(cy)
                        canvas.create_oval(px-5,py-5,px+5,py+5,
                                           fill="#d53030" if sel == (i,) else "#f9ae38")
                    scale = vertical_scale(well, profile.get("vertical_m_per_px"))
                    if scale is not None and scale > 0:
                        for i, interval in enumerate(well.get("ore_intervals", []), len(contacts)):
                            ax, ay = on_trunk(y + interval["top_depth_m"]/scale)
                            bx, by = on_trunk(y + interval["bottom_depth_m"]/scale)
                            color = {">=0.01": "#b92940", "<0.01": "#208553"}.get(interval.get("category"), "#777777")
                            canvas.create_line(ax+9, ay, bx+9, by, fill=color, width=7 if sel==(i,) else 4)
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
            pid = str(pi)
            self.tree.insert("", "end", iid=pid, text=profile["name"], open=True)
            for wi,well in enumerate(profile["wells"]):
                iid = f"{pi}/{wi}"
                review = any(well.get(field) is None for field in ("elevation_m","depth_m","water_depth_m"))
                suffix = any(c.isalpha() for c in str(well["number"])) and well.get("ocr_text") and not well.get("labels_reviewed")
                self.tree.insert(pid,"end",iid=iid,text=f"Скважина {well['number']}" + (" · сверить подписи" if review or suffix else ""))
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
            if self.mode == "move_floor" and self.well is not previous_well:
                self.mode = ""
            if self.well and not self.busy and not self.mode:
                def value(key):
                    number = self.well.get(key)
                    return "?" if number is None else f"{number:g} м"
                self.status.set(f"Скв. {self.well['number']} · устье {value('elevation_m')} · забой {value('depth_m')} от устья"
                                f" · до воды {value('water_depth_m')} · фиолетовая риска — кандидат подошвы")
            self.list_entries()
            self.draw()

    def list_entries(self):
        self.entries.delete(0,"end")
        if self.well:
            for c in self.well.get("contacts",[]):
                self.entries.insert("end", f"{c['y']:g} px   {c.get('lithology') or 'Слой'}")
            for o in self.well.get("ore_intervals",[]):
                category = o.get("category") or "категория требует проверки"
                self.entries.insert("end", f"Руда   {o['top_depth_m']:g}–{o['bottom_depth_m']:g} м   {category}")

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
        if self.mode in ("ends","plan","layer","move_floor") and self.well is None:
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
                if self.mode=="new":
                    number = simpledialog.askstring("Скважина","Номер скважины")
                    if not number:
                        return
                    if self.profile is None:
                        self.profile = {"name":f"Профиль {len(self.project['profiles'])+1}","wells":[],"bounds_px":self.bounds}
                        self.project["profiles"].append(self.profile)
                    self.well = dict(number=number,elevation_m=None,depth_m=None,water_depth_m=None,contacts=[],ore_intervals=[])
                    self.profile["wells"].append(self.well)
                self.well.update(mouth_px=[a,b],bottom_px=[x,y])
                self.dirty = True
            else:
                self.status.set("Выберите забой ниже устья.")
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
            floor.update(y=y, source="Проверено пользователем")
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
        self.well.update(change)
        self.well["labels_reviewed"] = True
        self.dirty=True
        self.refresh()

    def set_scale(self):
        if self.profile is None or self.busy:
            return
        scale=simpledialog.askfloat("Масштаб","Вертикальный масштаб, м/px",
                                    initialvalue=self.profile.get("vertical_m_per_px"),minvalue=0.000001)
        if scale is not None:
            self.profile["vertical_m_per_px"]=scale
            self.dirty=True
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
        markers,ore=suggestions(self.image, self.well, self.profile.get("vertical_m_per_px"),
                                self.engine, self.profile.get("bounds_px"), legend=selected)
        if messagebox.askyesno(self.legend.get(), f"Добавить предварительные слои ({len(markers)}) и интервалы ({len(ore)})? Сверьте результат с легендой листа."):
            self.project["legend"] = selected
            self.well["interpretation"]=f"Подсказки · {self.legend.get()}"
            contacts=self.well.setdefault("contacts",[])
            contacts.extend(c for c in markers if all(abs(c["y"]-v["y"])>1 for v in contacts))
            contacts.sort(key=lambda c:c["y"])
            intervals=self.well.setdefault("ore_intervals",[])
            intervals.extend(o for o in ore if not any(abs(o["top_depth_m"]-v["top_depth_m"])<.001 and
                             abs(o["bottom_depth_m"]-v["bottom_depth_m"])<.001 for v in intervals))
            self.dirty=True
            self.list_entries()
            self.draw()

    def remove_entry(self):
        selected=self.entries.curselection()
        if not self.busy and selected and self.well:
            i=selected[0]
            n=len(self.well["contacts"])
            if i<n:
                self.well["contacts"].pop(i)
            else:
                self.well["ore_intervals"].pop(i-n)
            self.dirty=True
            self.list_entries()
            self.draw()

    def edit_entry(self, event=None):
        selected=self.entries.curselection()
        if self.busy or not selected or not self.well:
            return
        i=selected[0]
        contacts=self.well.get("contacts",[])
        if i<len(contacts):
            entry=contacts[i]
            name=simpledialog.askstring("Слой","Литология",initialvalue=entry.get("lithology",""))
            if name is None:
                return
            y=simpledialog.askfloat("Слой","Положение подошвы по Y, px",initialvalue=entry["y"],
                                    minvalue=self.well["mouth_px"][1]+.01,maxvalue=self.well["bottom_px"][1])
            if y is None or not self.floor_available(y, entry):
                return
            entry.update(y=y,lithology=name,source="Проверено пользователем")
            contacts.sort(key=lambda c:c["y"])
        else:
            entry=self.well["ore_intervals"][i-len(contacts)]
            upper=simpledialog.askfloat("Интервал","Глубина кровли, м",initialvalue=entry["top_depth_m"],minvalue=0)
            if upper is None:
                return
            lower=simpledialog.askfloat("Интервал","Глубина подошвы, м",initialvalue=entry["bottom_depth_m"],minvalue=upper+.0001)
            if lower is None:
                return
            high=messagebox.askyesnocancel("Категория","Бортовое содержание ≥ 0,01 %?")
            if high is None:
                return
            entry.update(category=">=0.01" if high else "<0.01",top_depth_m=upper,bottom_depth_m=lower,source="Проверено пользователем")
        self.dirty=True
        self.list_entries()
        self.draw()

    def remove_well(self):
        if not self.busy and self.well and messagebox.askyesno("Удалить",f"Удалить скважину {self.well['number']} из разметки?"):
            self.profile["wells"].remove(self.well)
            self.well=None
            self.dirty=True
            self.refresh()
            self.draw()

    def recognize(self):
        if self.image is None or self.busy:
            return
        bounds=self.bounds
        previous=next((p for p in self.project["profiles"] if p.get("bounds_px")==bounds),None)
        if previous and not messagebox.askyesno("Повторное распознавание","Заменить разметку выбранной области результатом OCR?"):
            return
        self.busy=True
        key = self.selected_legend()
        scale = (previous or {}).get("vertical_m_per_px")
        self.status.set("Идёт локальное распознавание…")
        def worker():
            try:
                if self.engine is None:
                    self.engine=RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                wells=detect_profile(self.image,self.engine,bounds)
                apply_profile_calibration(wells, self.image, self.engine, bounds, read_horizons=key in SOURCES or key == "sample_xlsx")
                if key is not None:
                    interpret_profile(self.image,wells,self.engine,bounds,key,scale)
                self.results.put(wells)
            except Exception as exc:
                self.results.put(exc)
        threading.Thread(target=worker,daemon=True).start()
        def finish():
            if self.results.empty():
                self.root.after(150,finish)
                return
            result=self.results.get()
            self.busy=False
            if isinstance(result,Exception):
                self.status.set(str(result))
                return
            if previous is None:
                previous_profile={"name":f"Профиль {len(self.project['profiles'])+1}","bounds_px":bounds}
                self.project["profiles"].append(previous_profile)
            else:
                previous_profile=previous
            previous_profile["wells"]=result
            if key is not None:
                self.project["legend"]=key
            self.profile,self.well=previous_profile,result[0] if result else None
            self.dirty=True
            self.refresh()
            self.draw()
            message = "Сверьте подписи и контакты." if key else "Для определения пород выберите легенду разреза."
            self.status.set(f"Найдено скважин {len(result)}. {message}")
        self.root.after(150,finish)

    def save(self):
        if self.project and not self.busy:
            out=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("Разметка","*.json")])
            if out:
                save_project(self.project, out)
                self.dirty=False

    def export(self):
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
        key = self.selected_legend()
        if key is None:
            self.status.set("Выберите легенду разреза в списке над кнопкой предложения слоёв.")
            return
        win = tk.Toplevel(self.root)
        win.title("Условные обозначения · "+self.legend.get())
        win.geometry("710x610")
        ttk.Style(win).configure("Rock.Treeview", rowheight=44)
        entries = ttk.Treeview(win, show="tree", style="Rock.Treeview", selectmode="none")
        scroll = ttk.Scrollbar(win, command=entries.yview)
        entries.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        entries.pack(fill="both", expand=True)
        if key=="sample_xlsx":
            for name in sorted(set(sample_catalog()[0])):
                entries.insert("", "end",text=str(name))
            return
        if key in SOURCES:
            import numpy as np
            with np.load(LEGEND.with_name("new_geology.npz"),allow_pickle=False) as data:
                match=data["sources"]==SOURCES[key]
                names=data["names"][match]
                pictures=[Image.fromarray(row[:,:,::-1]).resize((90,41)) for row in data["bgr"][match]]
        else:
            names = LEGEND.read_text(encoding="utf-8").splitlines()
            with Image.open(LEGEND.with_suffix(".png")) as atlas:
                row = atlas.height//len(names)
                pictures = [atlas.crop((0,i*row,atlas.width,(i+1)*row)) for i in range(len(names))]
        win.swatches = []
        for name,picture in zip(names,pictures):
            icon = ImageTk.PhotoImage(picture,master=win)
            win.swatches.append(icon)
            entries.insert("", "end",image=icon,text="   "+str(name))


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
