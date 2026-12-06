import unittest
from pathlib import Path

from rapidocr_onnxruntime import RapidOCR

from axcore.water_label import read_marker_depth
from section_source import read_sheet


class WaterLabelTest(unittest.TestCase):
    def test_signed_depths_on_original_scans_including_zero_and_displaced_collar(self):
        samples = {
            ("17363.pdf", 18): [(511, 535, 293, 7.), (2625, 2650, 472, 7.),
                               (3305, 3330, 563, 5.)],
            ("полная 1 папка .pdf", 1): [(410, 442, 219, 4.), (1602, 1636, 288, 8.5),
                                       (2763, 2796, 324, 7.), (3888, 3953, 1143, 0.)],
        }
        engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        # Устье скважины 7787 в старой разметке выше видимого на чертеже.
        well = {"mouth_px": [3291, 528], "bottom_px": [3293, 870], "depth_m": 81.}
        for (file, page), cases in samples.items():
            image = read_sheet(Path(__file__).with_name(file), page)
            for left, right, y, depth in cases:
                marker = {"kind": "marker", "leader_px": [[left, y], [right, y]]}
                with self.subTest(file=file, x=left, y=y):
                    result = read_marker_depth(image, well, marker, engine)
                    self.assertIsNotNone(result)
                    self.assertEqual(result["depth_m"], depth)
                    self.assertEqual(float(result["raw_text"].replace(",", ".")), depth)
                    self.assertLess(result["label_y"], y)
                    self.assertEqual(result["method"], "Подпись у стрелки уровня воды")
            if file == "17363.pdf":
                # У № 7787 напечатано 5,0 м. При подписанном забое 4,9 м
                # значение противоречило бы полной глубине скважины.
                marker = {"kind": "marker", "leader_px": [[3305, 563], [3330, 563]]}
                for drilled, expected in ((4.9, None), (5., 5.), (None, 5.)):
                    with self.subTest(full_depth=drilled):
                        result = read_marker_depth(image, well | {"depth_m": drilled}, marker, engine)
                        self.assertEqual(result and result["depth_m"], expected)

    def test_profile_curve_without_label_does_not_trigger_ocr(self):
        self.assertIsNone(read_marker_depth(None, {}, {"kind": "curve", "point_px": [10, 10]}, object()))


if __name__ == "__main__":
    unittest.main()
