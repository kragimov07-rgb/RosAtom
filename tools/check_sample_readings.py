"""Проверить два способа чтения породы на одних и тех же стволах и подошвах."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_export import TEMPLATE, measure_well
from section_geology import (SAMPLE_CATALOG, predict_sample_features, sample_features, sample_fold,
                             sample_model, suggest_sample)
from section_score import ordered_floor_pairs
from section_source import read_sheet, source_path


def check(project_path, output):
    project = json.loads(project_path.read_text(encoding="utf-8-sig"))
    raster = source_path(project_path, project)
    image = read_sheet(raster)
    wells = {str(w["number"]): (w, p.get("vertical_m_per_px"))
             for p in project["profiles"] for w in p["wells"]}
    model = sample_model()
    data = {}
    first_intervals = []
    book = load_workbook(TEMPLATE, read_only=True, data_only=True)
    try:
        for row_idx, row in enumerate(book.active.iter_rows(min_row=2, values_only=True), 2):
            number = str(row[0])
            well, scale = wells[number]
            reference = [row[i:i+2] for i in range(3, 39, 2) if row[i] is not None]
            predicted = suggest_sample(image, well, scale)
            layers = measure_well(well | {"contacts": predicted}, scale)[-1]
            pairs = ordered_floor_pairs([floor for floor, _ in reference],
                                        [layer[0] for layer in layers], .25)
            start = well["mouth_px"][1]
            center = []
            for contact in predicted:
                center.append(sample_features(image, well, start, contact["y"], scale))
                start = contact["y"]
            old = predict_sample_features(center, number, model) if center else []
            held = model["numbers"] == number
            known = model["names"][held]
            old_known = predict_sample_features(model["vectors"][held], number, model)
            new_known = predict_sample_features(model["reference_readings"][held], number, model)
            data[number] = {
                "radius_px": int(model["radius_px"][sample_fold(number, model)]),
                "reference": len(reference), "predicted": len(predicted), "matched": len(pairs),
                "joint_before": sum(int(old[j] == reference[i][1]) for i, j in pairs),
                "joint_after": sum(int(predicted[j]["lithology"] == reference[i][1]) for i, j in pairs),
                "known_before": int((old_known == known).sum()), "known_after": int((new_known == known).sum()),
            }
            if number in {"7320", "7351", "7321", "7350", "7322"}:
                first_intervals.append({"well": number, "xlsx": f"{book.active.title}!D{row_idx}:E{row_idx}",
                                        "floor_m": row[3], "rock": row[4]})
    finally:
        book.close()
    output.mkdir(parents=True, exist_ok=True)
    # Не ретушировать фон. Красными скобками отмечены подошвы первых интервалов XLSX.
    annotated = image.copy()
    for interval in first_intervals:
        w, _ = wells[interval["well"]]
        x1, top = w["mouth_px"]
        x2, bottom = w["bottom_px"]
        y = round(top + (w["elevation_m"] - interval["floor_m"])*394/50)
        x = round(x1 + (x2-x1)*(y-top)/(bottom-top))
        for direction in (-1, 1):
            cv2.line(annotated, (x+direction*14, y), (x+direction*24, y), (35, 40, 215), 3)
    crop = annotated[275:830, 475:2440]
    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Не удалось сохранить фрагмент JPG.")
    (output/"upper_horizon.jpg").write_bytes(encoded.tobytes())
    report = {
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (project_path, raster, TEMPLATE, SAMPLE_CATALOG)},
        "tolerance_m": .25, "wells": data,
        "totals": {field: sum(result[field] for result in data.values()) for field in
                   ("reference", "predicted", "matched", "joint_before", "joint_after", "known_before", "known_after")},
        "first_intervals": first_intervals,
    }
    (output/"scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.sample_project, args.output)
