"""Проверка четырёх вручную размеченных подошв по результату обычной выгрузки XLSX."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
SHEET = "17905_p11"
AREA = [35, 45, 3835, 1100]
TOLERANCE_M = 0.25


def marked_elevation(ref, y):
    head_y = int(ref["mouth_y_px"])
    head_m = float(ref["mouth_m"])
    delta_m = float(ref["reference_m"]) - head_m
    span_px = int(ref["reference_y_px"]) - head_y
    return head_m + (y - head_y) * delta_m / span_px


def read_export(path):
    book = load_workbook(path, read_only=True, data_only=True)
    wells = {}
    try:
        rows = book["Слои"].values
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            number = str(row["Скважина"])
            wells.setdefault(number, []).append({
                "row": row["Слой"], "y_px": row["Y, px"],
                "elevation_m": row["Подошва, м"], "lithology": row["Литология"],
            })
    finally:
        book.close()
    return wells


def nearest(ref, predicted, used, manual_scale):
    target_m = marked_elevation(ref, int(ref["floor_y_px"]))
    options = []
    for candidate in predicted:
        if candidate["row"] in used:
            continue
        elevation = marked_elevation(ref, candidate["y_px"]) if manual_scale else candidate["elevation_m"]
        if elevation is not None:
            options.append((abs(elevation-target_m), candidate["row"], elevation, candidate))
    if not options:
        return {"matched_floor": False, "matched_floor_and_rock": False, "closest": None}
    error, _, elevation, candidate = min(options, key=lambda x: (x[0], x[1]))
    matched = error <= TOLERANCE_M
    if matched:
        used.add(candidate["row"])
    return {
        "matched_floor": matched,
        "matched_floor_and_rock": matched and candidate["lithology"] == ref["lithology"],
        "closest": {
            "layer": candidate["row"], "y_px": candidate["y_px"], "elevation_m": round(elevation, 4),
            "absolute_error_m": round(error, 4), "lithology": candidate["lithology"],
        },
    }


def check(project, exported):
    truth = ROOT / "validation/new_geology_well_contacts.csv"
    with truth.open(encoding="utf-8", newline="") as stream:
        references = list(csv.DictReader(stream))
    expected_size = [int(references[0][field]) for field in ("native_width", "native_height")]
    if project["image_size_px"] != expected_size or project["pdf_page"] != 11:
        raise ValueError("Разметка требует страницу 11 и исходный размер скана")
    numbers = {row["number"] for row in references}
    wells = {str(w["number"]): w for profile in project["profiles"] for w in profile["wells"]}
    profile_scale = {str(w["number"]): profile.get("vertical_m_per_px")
                     for profile in project["profiles"] for w in profile["wells"]}
    predictions = read_export(exported)
    used = {method: {n: set() for n in numbers} for method in ("automatic", "manual_vertical_reference")}
    details = []
    for ref in references:
        number = ref["number"]
        target_y = int(ref["floor_y_px"])
        predicted = predictions.get(number, [])
        row = {
            "number": number, "reference_y_px": target_y,
            "reference_elevation_m": round(marked_elevation(ref, target_y), 4),
            "reference_lithology": ref["lithology"],
            "recognized_depth_m": wells.get(number, {}).get("depth_m"),
            "scale_calibration": wells.get(number, {}).get("scale_calibration"),
        }
        for method in used:
            manual_scale = method == "manual_vertical_reference"
            calibrated = row["recognized_depth_m"] is not None or row["scale_calibration"] or profile_scale.get(number)
            available_rows = predicted if manual_scale or calibrated else []
            row[method] = nearest(ref, available_rows, used[method][number], manual_scale)
        details.append(row)
    report = {
        "sheet": "17905.pdf", "page": 11, "legend": "appendix30", "profile_bounds_px": AREA,
        "tolerance_m": TOLERANCE_M, "reference_contacts": len(references), "reference_wells": len(numbers),
        "found_reference_wells": len(numbers & wells.keys()), "workbook_layers": sum(map(len, predictions.values())),
        "wells_missing_depth": [n for n in sorted(numbers & wells.keys()) if wells[n].get("depth_m") is None],
        "scope": "Первые две подошвы в каждой из двух скважин. Остальная часть разреза в этом замере не размечена.",
        "manual_vertical_reference_note": "При расчёте используются указанное вручную устье и высотная опора 1150 м.",
    }
    for method in used:
        hits = sum(item[method]["matched_floor_and_rock"] for item in details)
        report[method] = {
            "matched_floors": sum(item[method]["matched_floor"] for item in details),
            "contacts_with_elevation": sum(item[method]["closest"] is not None for item in details),
            "matched_floor_and_rock": hits, "fraction": hits / len(details),
        }
    report["contacts"] = details
    return report


def main(output, score_only):
    output.mkdir(parents=True, exist_ok=True)
    project_file = output / (SHEET + ".json")
    workbook = output / (SHEET + ".xlsx")
    if not score_only:
        subprocess.run([
            sys.executable, str(ROOT / "section_cli.py"), "detect", str(ROOT / "17905.pdf"), str(project_file),
            "--page", "11", "--max-dim", "3909", "--profile", *map(str, AREA),
            "--legend", "appendix30", "--xlsx", str(workbook),
        ], check=True)
    report = check(json.loads(project_file.read_text(encoding="utf-8")), workbook)
    (output / "new_well_accuracy.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key in ("automatic", "manual_vertical_reference"):
        print(key, report[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "deliverables/validation")
    parser.add_argument("--score-only", action="store_true", help="Сверить уже выгруженные JSON и XLSX")
    args = parser.parse_args()
    main(args.output.resolve(), args.score_only)
