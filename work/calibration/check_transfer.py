"""Проверка резервной привязки на других листах при скрытой глубине остальных скважин."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
from rapidocr_onnxruntime import RapidOCR
from section_calibration import apply_profile_calibration, vertical_scale
from section_source import read_sheet, source_path


def main():
    cv2.setNumThreads(2)
    engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    with (ROOT / "validation/numeric_labels.csv").open(encoding="utf-8", newline="") as stream:
        truth = {(r["sheet"], r["number"]): float(r["depth_m"]) for r in csv.DictReader(stream) if r["depth_m"]}
    results = []
    for stem in ("part1_p01", "part2_p03", "part2_p07"):
        filename = ROOT / "deliverables/validation" / (stem + ".json")
        project = json.loads(filename.read_text(encoding="utf-8"))
        image = read_sheet(source_path(filename, project), project["pdf_page"], project["pdf_max_dim"])
        for profile in project["profiles"]:
            wells = profile["wells"]
            for well in wells[1:]:
                well["depth_m"] = None
                well["ocr_text"]["depth_m"] = None
            apply_profile_calibration(wells, image, engine, profile["bounds_px"])
            for well in wells[1:]:
                number = well["number"]
                depth = truth.get((stem, number))
                scale = vertical_scale(well)
                estimate = scale * (well["bottom_px"][1]-well["mouth_px"][1]) if scale else None
                results.append({
                    "sheet":stem, "number":number, "reference_well":wells[0]["number"], "reference_depth_m":depth,
                    "absolute_bottom_elevation_expected_m":well["elevation_m"]-depth if depth is not None else None,
                    "absolute_bottom_elevation_calculated_m":round(well["elevation_m"]-estimate,4) if estimate else None,
                    "absolute_error_m":round(abs(depth-estimate),4) if depth is not None and estimate else None,
                    "scale":well.get("scale_calibration"),
                })
    errors = [r["absolute_error_m"] for r in results if r["absolute_error_m"] is not None]
    report = {
        "method":"По одному распознанному забою оставлено на профиль. Остальные подписи глубины скрыты после исходного поиска геометрии. Эталон глубины из независимой ручной транскрипции. Оценивается высота забоя в сохранённой геометрии.",
        "masked":len(results), "returned":sum(r["scale"] is not None for r in results),
        "numeric_matched_id":sum(r["reference_depth_m"] is not None for r in results),
        "scored":len(errors), "within_0_25_m":sum(e<=0.25 for e in errors), "rows":results,
    }
    Path(__file__).with_name("transfer.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in report.items() if k not in ("rows","method")})
    print([(r["sheet"],r["number"],r["absolute_error_m"]) for r in results])


if __name__ == "__main__":
    main()
