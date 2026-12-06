import unittest
from unittest.mock import patch

import numpy as np

from section_recognition import complete_profiles, needs_catalog_recovery, recover_catalog_project


class RecognitionCatalogTest(unittest.TestCase):
    def test_explicit_legend_and_disabled_interpretation_skip_fallback(self):
        image = np.full((30, 50, 3), 255, np.uint8)
        profile = {"bounds_px": [0, 0, 50, 30], "wells": []}
        with patch("section_recognition.select_fallback_legend") as choose, \
                patch("section_recognition.interpret_profile") as interpret:
            for key in ("appendix23", "none"):
                self.assertEqual(complete_profiles(image, [profile], None, key), (key, None))
        choose.assert_not_called()
        interpret.assert_called_once()
        self.assertEqual(interpret.call_args.args[4], "appendix23")

    def test_recover_pre_catalog_geometry_once_preserving_explicit_opt_out(self):
        project = {"profiles": [{"wells": [{"contact_candidates_px": []}]}]}
        self.assertTrue(needs_catalog_recovery(project))
        self.assertFalse(needs_catalog_recovery(dict(project, legend_mode="none")))
        selection = {"legend": "appendix22", "method": "hatch_catalog", "basis": "hatches"}
        with patch("section_recognition.select_fallback_legend", return_value=selection), \
                patch("section_recognition.interpret_fallback_profile") as interpret:
            recover_catalog_project(project, None, None)
            self.assertEqual(project["legend_selection"], selection)
            self.assertFalse(needs_catalog_recovery(project))
            interpret.assert_called_once()
