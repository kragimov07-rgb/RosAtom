r"""Проверка из распакованной сборки: runtime\python.exe <путь к этому скрипту>."""

import json
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime
from openpyxl import load_workbook

from section_app import Workbench
from section_geology import LEGENDS, catalog, sample_catalog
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
        app.load_review(project_file)
        root.update()
        assert len(app.project["profiles"]) == 3 and app.well
        assert len(catalog()[0]) == 30 and len(set(sample_catalog()[0])) == 10
        weights = model()
        with np.load(bundle/"legend/new_geology.npz",allow_pickle=False) as atlas:
            for key,source in SOURCES.items():
                i = np.flatnonzero(atlas["sources"]==source)[0]
                assert predict(atlas["bgr"][i],key,weights) in weights[key+"_names"]
        app.legend.set(LEGENDS["appendix23"])
        app.show_legend()
        with patch("section_model.simpledialog.askfloat", return_value=app.profile["horizontal_m_per_px"]):
            app.model()
        root.update()
        assert sum(isinstance(c,tk.Toplevel) for c in root.winfo_children()) == 2
        bounds = app.profile["bounds_px"]
        # Распознаём чистый растр без сохранённого проекта и без легенды.
        with patch("section_app.filedialog.askopenfilename", return_value=str(source_path(project_file, project))):
            app.open_image()
        assert not app.project["profiles"] and app.selected_legend() is None
        app.bounds = bounds
        app.recognize()
        deadline = time.monotonic() + 300
        while app.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(.025)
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


if __name__ == "__main__":
    with patch("socket.socket.connect", side_effect=AssertionError("Сетевое соединение при автономной проверке")), \
         patch("socket.getaddrinfo", side_effect=AssertionError("Сетевой DNS при автономной проверке")):
        main()
