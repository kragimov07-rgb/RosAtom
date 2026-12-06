"""Просмотр условных обозначений конкретного приложения."""

import json
import tkinter as tk
from functools import lru_cache
from pathlib import Path
from tkinter import ttk

import numpy as np
from PIL import Image, ImageOps, ImageTk

from section_geochemistry import color_legends
from section_legend_model import legend_swatches


_LEGEND = Path(__file__).with_name("legend")
_PAPER, _INK, _FRAME = "#f1f4f1", "#173c3d", "#bccbc6"


@lru_cache(maxsize=7)
def legend_sections(key):
    """Вернуть исходный лист и подписанные образцы в порядке печатной легенды."""
    spec = json.loads((_LEGEND / "section_symbols.json").read_text(encoding="utf-8"))[key]
    names, bgr = legend_swatches(key)
    rocks = [(name, Image.fromarray(patch[:, :, ::-1])) for name, patch in zip(names, bgr, strict=True)]
    with np.load(_LEGEND / "section_symbols.npz", allow_pickle=False) as data:
        def symbols(group):
            return [(name, Image.fromarray(patch)) for (_, name), patch in
                    zip(spec[group], data[f"{key}_{group}"], strict=True)]

        groups = {"Породы": rocks, "Оруднение": symbols("ore"), "Тектоника": symbols("tectonics")}
    palette = color_legends().get(key, {})
    chemistry = []
    for field in ("swatches", "manual_swatches"):
        for sample in palette.get(field, []):
            name = sample["name"]
            if field == "manual_swatches":
                name += " (ручная сверка)"
            chemistry.append((name, Image.new("RGB", (132, 58), tuple(sample["rgb"]))))
    if chemistry:
        groups["Геохимия"] = chemistry
    return spec["file"], spec["page"], groups


def show_legend_window(root, key):
    filename, page, groups = legend_sections(key)
    window = tk.Toplevel(root)
    window.title(f"Условные обозначения · приложение {key.removeprefix('appendix')}")
    width = min(920, root.winfo_screenwidth() - 40)
    height = min(660, root.winfo_screenheight() - 90)
    window.geometry(f"{width}x{height}")
    window.minsize(min(width, 420), min(height, 350))

    header = tk.Frame(window, bg=_INK, padx=18, pady=10)
    header.pack(fill="x")
    tk.Label(header, text="Условные обозначения", font=("Segoe UI", 16, "bold"),
             bg=_INK, fg="white").pack(anchor="w")
    tk.Label(header, text=f"Приложение {key.removeprefix('appendix')}   ·   {filename}   ·   стр. {page}",
             bg=_INK, fg="#cde3da").pack(anchor="w")
    searchbar = ttk.Frame(window, padding=(14, 8))
    searchbar.pack(fill="x")
    ttk.Label(searchbar, text="Найти в разделе").pack(side="left", padx=(0, 8))
    query = tk.StringVar(master=window)
    entry = ttk.Entry(searchbar, textvariable=query)
    entry.pack(side="left", fill="x", expand=True)
    ttk.Button(searchbar, text="Сбросить", command=lambda: query.set("")).pack(side="left", padx=(6, 0))
    window.bind("<Control-f>", lambda _: entry.focus_set())
    notebook = ttk.Notebook(window)
    notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))
    notebook.enable_traversal()
    panels = {}
    for title, records in groups.items():
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=title, padding=0)
        if title == "Оруднение":
            ttk.Label(frame, text="Кровля — верхняя граница рудного интервала, подошва — нижняя.",
                      wraplength=max(250, min(600, width - 55)), padding=(12, 6)).pack(anchor="w")
        canvas = tk.Canvas(frame, background=_PAPER, highlightthickness=0, takefocus=True)
        scroll = ttk.Scrollbar(frame, command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set, yscrollincrement=18)
        scroll.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)
        # ImageTk хранит объекты изображений вне canvas, ссылки нужны до закрытия окна.
        canvas.samples = [(name, ImageTk.PhotoImage(ImageOps.contain(im, (124, 66)), master=window))
                          for name, im in records]
        panels[str(frame)] = canvas
        canvas.bind("<Configure>", lambda e: _draw(e.widget, query.get()))
        canvas.bind("<MouseWheel>", lambda e: e.widget.yview_scroll(-int(e.delta / 120) or
                    (1 if e.delta < 0 else -1), "units"))
        canvas.bind("<Button-4>", lambda e: e.widget.yview_scroll(-3, "units"))
        canvas.bind("<Button-5>", lambda e: e.widget.yview_scroll(3, "units"))
        canvas.bind("<Prior>", lambda e: e.widget.yview_scroll(-1, "pages"))
        canvas.bind("<Next>", lambda e: e.widget.yview_scroll(1, "pages"))

    def filter_active(*_):
        canvas = panels.get(notebook.select())
        if canvas:
            _draw(canvas, query.get())
            canvas.yview_moveto(0)

    query.trace_add("write", filter_active)
    notebook.bind("<<NotebookTabChanged>>", filter_active)
    return window


def _draw(canvas, query):
    width = canvas.winfo_width()
    if width < 2:
        return
    canvas.delete("all")
    match = query.strip().casefold().replace("ё", "е")
    samples = [(name, photo) for name, photo in canvas.samples if match in name.casefold().replace("ё", "е")]
    columns = 2 if width >= 820 else 1
    gap = 10
    card_width = (width - gap * (columns + 1)) // columns
    y = gap
    for start in range(0, len(samples), columns):
        height = 88
        row = samples[start:start + columns]
        labels = []
        for col, (name, _) in enumerate(row):
            x = gap + col * (card_width + gap)
            label = canvas.create_text(x + 156, y + 16, text=name, width=max(70, card_width - 169),
                                       anchor="nw", font=("Segoe UI", 10), fill=_INK, tags="legend_name")
            labels.append(label)
            height = max(height, canvas.bbox(label)[3] - y + 16)
        for col, (_, image) in enumerate(row):
            x = gap + col * (card_width + gap)
            bg = canvas.create_rectangle(x, y, x + card_width, y + height, fill="white",
                                         outline=_FRAME, tags="legend_card")
            canvas.tag_lower(bg)
            mid = y + height / 2
            _, top, _, bottom = canvas.bbox(labels[col])
            canvas.move(labels[col], 0, round(mid - (top + bottom) / 2))
            canvas.create_rectangle(x + 10, mid - 34, x + 140, mid + 34,
                                    outline="#b6c4bd", fill="white")
            canvas.create_image(x + 75, mid, image=image, tags="legend_sample")
        y += height + gap
    if not samples:
        canvas.create_text(gap + 5, gap + 6, anchor="nw", text="Совпадений в этом разделе нет.",
                           font=("Segoe UI", 10), fill=_INK)
        y += 45
    canvas.configure(scrollregion=(0, 0, width - 1, y))
