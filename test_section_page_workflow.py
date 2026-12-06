import queue
import unittest
from unittest.mock import Mock, patch

import numpy as np

from section_app import Workbench
from section_cv import NumericReading, align_to_tick


class PageWorkflowTest(unittest.TestCase):
    def test_depth_belongs_to_label_under_the_confirmed_bar(self):
        image = np.full((300, 180, 3), 255, np.uint8)
        for reading in (NumericReading("71,8", "OCR"), None):
            well = dict(mouth_px=[85,20], bottom_px=[100,185], depth_m=18.0, ocr_text={"depth_m":"18.0"})
            with patch("section_cv.read_tick_depth", return_value=reading) as local:
                align_to_tick(image, None, well, (89,210))
            local.assert_called_once_with(image, None, (89,210),190)
            self.assertEqual(well["bottom_px"], well["bottom_tick_px"])
            self.assertEqual(well["depth_m"],float(reading) if reading else None)
            self.assertEqual(well["ocr_text"]["depth_m"],reading)

    def test_list_uses_absolute_metres_and_keeps_pixels_when_elevation_is_missing(self):
        app = Mock()
        app.well = dict(mouth_px=[20, 10], bottom_px=[26, 210], depth_m=50, elevation_m=120,
                        contacts=[{"y": 110, "lithology": "Песок"}])
        app.profile = {"vertical_m_per_px": 1.0}
        Workbench.list_entries(app)
        self.assertIn("95.00 м абс.", app.entries.insert.call_args.args[1])
        app.well["elevation_m"] = None
        Workbench.list_entries(app)
        self.assertIn("110 px", app.entries.insert.call_args.args[1])

    def test_whole_sheet_recognition_calibrates_and_stores_each_area_once(self):
        areas = [[0, 0, 100, 50], [0, 50, 100, 100]]
        old = {"bounds_px":areas[0], "name":"Верхний", "vertical_m_per_px":.2, "wells":[]}
        app = Mock()
        app.image = np.full((100, 100, 3), 255, np.uint8)
        app.project = {"profiles":[old]}
        app.bounds, app.busy = None, False
        app.results = queue.Queue()
        app.root.after.side_effect = lambda delay, callback: callback()
        app.selected_legend.return_value = None
        app.selected_rock_method.return_value = "auto"
        def direct_thread(target, daemon):
            return Mock(start=target)
        with patch("section_app.threading.Thread", side_effect=direct_thread), \
                patch("section_app.messagebox.askyesno", return_value=True), \
                patch("section_app.profile_regions", return_value=areas), \
                patch("section_app.detect_profile", side_effect=[[{"number":"1"}], [{"number":"2"}]]), \
                patch("section_recognition.apply_profile_calibration") as calibrate, \
                patch("section_recognition.select_fallback_legend",
                      return_value={"method":"hatch_catalog","legend":"appendix22","basis":"hatches"}), \
                patch("section_recognition.interpret_fallback_profile") as interpret:
            Workbench.recognize(app)
        self.assertEqual([call.args[3] for call in calibrate.call_args_list], areas)
        self.assertEqual([p["bounds_px"] for p in app.project["profiles"]], areas)
        self.assertEqual(app.project["profiles"][0]["vertical_m_per_px"],.2)
        self.assertEqual(app.well["number"],"1")
        self.assertEqual(app.project["legend"], "appendix22")
        self.assertEqual(app.project["legend_selection"]["basis"], "hatches")
        self.assertEqual(interpret.call_count, 2)
