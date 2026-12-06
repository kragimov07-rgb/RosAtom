import tkinter as tk
import unittest
from tkinter import ttk

from section_geology import LEGENDS
from section_legend_model import legend_swatches
from section_legend_view import legend_sections, show_legend_window


class LegendViewTest(unittest.TestCase):
    def test_gallery_matches_each_archive_and_retains_native_ore_thresholds(self):
        for key in LEGENDS:
            with self.subTest(key=key):
                _, page, groups = legend_sections(key)
                self.assertGreaterEqual(page, 1)
                self.assertEqual(list(groups), ["Породы", "Оруднение", "Тектоника", "Геохимия"])
                self.assertEqual([name for name, _ in groups["Породы"]], legend_swatches(key)[0])
                for group in ("Оруднение", "Тектоника"):
                    for _, patch in groups[group]:
                        self.assertLess(min(low for low, high in patch.getextrema()), 230)
        self.assertIn("0,005 %", legend_sections("appendix13")[2]["Оруднение"][0][0])
        self.assertIn("непроницаемых", legend_sections("appendix17")[2]["Оруднение"][1][0])

    def test_tabs_filters_and_long_names_at_two_window_widths(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        window = show_legend_window(root, "appendix23")
        window.update()
        notebook = next(widget for widget in window.winfo_children() if isinstance(widget, ttk.Notebook))
        notebook.select(1)
        window.update()
        ore = notebook.nametowidget(notebook.select())
        canvas = next(widget for widget in ore.winfo_children() if isinstance(widget, tk.Canvas))
        searchbar = next(widget for widget in window.winfo_children() if isinstance(widget, ttk.Frame))
        search = next(widget for widget in searchbar.winfo_children() if isinstance(widget, ttk.Entry))
        for width in (960, 450):
            window.geometry(f"{width}x480")
            window.update()
            self.assertEqual(len(canvas.find_withtag("legend_card")), 2)
            for label in canvas.find_withtag("legend_name"):
                left, top, right, bottom = canvas.bbox(label)
                self.assertLess(right, canvas.winfo_width())
                covered = [card for card in canvas.find_overlapping(left, top, right, bottom)
                           if "legend_card" in canvas.gettags(card)]
                self.assertEqual(len(covered), 1)
        search.insert(0, "менее")
        window.update()
        self.assertEqual(len(canvas.find_withtag("legend_card")), 1)
        search.delete(0, "end")
        window.update()
        self.assertEqual(len(canvas.find_withtag("legend_sample")), 2)


if __name__ == "__main__":
    unittest.main()
