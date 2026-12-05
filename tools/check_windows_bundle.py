r"""Проверка из распакованной сборки: runtime\python.exe <путь к этому скрипту>."""

import json
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime
from openpyxl import load_workbook

from section_app import Workbench
from section_geology import LEGENDS, ROCK_METHODS, catalog
from section_synthetic_model import synthetic_model
from section_legend_model import SOURCES, model, predict
from section_source import source_path


def main():
    bundle = Path(sys.executable).resolve().parent.parent
    assert sys.flags.isolated and Path(onnxruntime.__file__).is_relative_to(bundle)
    assert Path(cv2.__file__).is_relative_to(bundle)
    project_file = bundle/"demo/review.json"
    project = json.loads(project_file.read_text(encoding="utf-8"))
    assert source_path(project_file, project).is_relative_to(bundle)
    numeric = load_workbook(bundle/"demo/result.xlsx", read_only=True)
    assert numeric.active.max_row == 11
    numeric.close()
    root = tk.Tk()
    root.withdraw()
    app = Workbench(root)
    try:
        sample = bundle/"sample/review.json"
        app.load_review(sample)
        w = next(w for w in app.profile["wells"] if w["number"]=="7351")
        assert app.selected_legend()=="appendix23" and w["contacts"][0]["lithology"].startswith("Базальты массивные")
        assert (bundle/"open_sample.cmd").is_file()
        app.load_review(project_file)
        root.update()
        assert len(app.project["profiles"]) == 3 and app.well
        assert len(catalog()[0]) == 30 and len(synthetic_model()["appendix23_names"]) == 30
        assert "sample_xlsx" not in LEGENDS and not (bundle/"legend/sample_xlsx.npz").exists()
        weights = model()
        with np.load(bundle/"legend/new_geology.npz",allow_pickle=False) as atlas:
            for key,source in SOURCES.items():
                i = np.flatnonzero(atlas["sources"]==source)[0]
                assert predict(atlas["bgr"][i],key,weights) in weights[key+"_names"]
        app.method_box.set(ROCK_METHODS["model"])
        app.method_box.event_generate("<<ComboboxSelected>>")
        wait_for_work(app,root)
        assert app.project["rock_method"]=="model" and "Пересчитано" in app.rock_status.get()
        app.legend.set(LEGENDS["appendix23"])
        app.show_legend()
        with patch("section_model.simpledialog.askfloat", return_value=app.profile["horizontal_m_per_px"]):
            app.model()
        root.update()
        assert sum(isinstance(c,tk.Toplevel) for c in root.winfo_children()) == 2
        # Уточнение подошвы с чертежа сохраняет породу и отклоняет повтор высоты.
        first_floor, second_floor = app.well["contacts"][:2]
        old_y, rock = first_floor["y"], first_floor["lithology"]
        second_floor["y"] = round(second_floor["y"])
        app.entries.selection_set(0)
        app.move_floor()
        def click_floor(y):
            app.click(SimpleNamespace(x=app.canvas.winfo_width()/2, y=app.origin[1] + y*app.zoom))
        click_floor(second_floor["y"])
        assert first_floor["y"] == old_y and app.mode == "move_floor"
        y = round(old_y) + 1
        click_floor(y)
        assert first_floor["y"] == y and first_floor["lithology"] == rock
        with tempfile.TemporaryDirectory() as temp:
            revised = Path(temp)/"подошва.json"
            revised_book = Path(temp)/"подошва.xlsx"
            with patch("section_app.filedialog.asksaveasfilename", return_value=str(revised)):
                app.save()
            app.load_review(revised)
            with patch("section_app.filedialog.asksaveasfilename", return_value=str(revised_book)):
                app.export()
            book = load_workbook(revised_book, read_only=True)
            assert book["Слои"]["H2"].value == y and book["Слои"]["F2"].value == rock
            assert book["Слои"]["I2"].value == "Проверено пользователем"
            book.close()
        bounds = app.profile["bounds_px"]
        # Распознаём чистый растр без сохранённого проекта и без легенды.
        with patch("section_app.filedialog.askopenfilename", return_value=str(source_path(project_file, project))):
            app.open_image()
        assert not app.project["profiles"] and app.selected_legend() is None
        app.bounds = bounds
        app.recognize()
        wait_for_work(app, root)
        assert not app.busy and app.well, app.status.get()
        wells = app.profile["wells"]
        assert [w["number"] for w in wells] == ["8677","8676","8678"]
        assert [w["water_depth_m"] for w in wells] == [4.0,8.5,7.0]
        app.tree.selection_set("0/1")
        app.select()
        app.focus_well()
        assert app.well["number"] == "8676"
        values = [app.well["number"], str(app.well["elevation_m"]), str(app.well["depth_m"]), "5,5"]
        with patch("section_app.simpledialog.askstring", side_effect=values):
            app.edit_labels()
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp)/"проверка.json"
            with patch("section_app.filedialog.asksaveasfilename", return_value=str(review)):
                app.save()
            with patch("section_app.filedialog.askopenfilename", return_value=str(review)):
                app.open_review()
            checked = app.project["profiles"][0]["wells"][1]
            assert checked["labels_reviewed"] and checked["water_depth_m"] == 5.5
            output = Path(temp)/"проверка.xlsx"
            with patch("section_app.filedialog.asksaveasfilename", return_value=str(output)):
                app.export()
            book = load_workbook(output, read_only=True)
            assert abs(book.active["C3"].value-(checked["elevation_m"]-5.5)) < 1e-6
            book.close()
        print("OK: portable runtime, GUI, legend, 3D, clean raster, local OCR, locate, edit, reopen JSON, XLSX")
    finally:
        root.destroy()


def wait_for_work(app,root):
    deadline = time.monotonic()+300
    root.update()
    while app.busy and time.monotonic()<deadline:
        root.update()
        time.sleep(.025)
    assert not app.busy


if __name__ == "__main__":
    with patch("socket.socket.connect", side_effect=AssertionError("Сетевое соединение при автономной проверке")), \
         patch("socket.getaddrinfo", side_effect=AssertionError("Сетевой DNS при автономной проверке")):
        main()
