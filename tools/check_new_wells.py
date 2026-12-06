"""Проверка четырёх вручную размеченных подошв по результату обычной выгрузки XLSX."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_score import ordered_floor_pairs

SHEET = "17905_p11"
AREA = [35, 45, 3835, 1100]
TOLERANCE_M = 0.25


def marked_elevation(ref, y):
    head_y = float(ref["mouth_y_px"])
    head_m = float(ref["mouth_m"])
    delta_m = float(ref["reference_m"]) - head_m
    span_px = float(ref["reference_y_px"]) - head_y
    return head_m + (y - head_y) * delta_m / span_px


def read_export(path):
    book = load_workbook(path, read_only=True, data_only=True)
    wells = {}
    try:
        rows = book["Слои"].values
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            if row.get("Тип нижней границы") == "Забой · подошва не вскрыта":
                continue
            number = str(row["Скважина"])
            wells.setdefault(number, []).append({
                "row": row["Слой"], "y_px": row["Y, px"],
                "elevation_m": row["Подошва, м"], "lithology": row["Литология"],
            })
    finally:
        book.close()
    return wells


def match_well(refs, predicted, manual_scale):
    targets = [marked_elevation(ref, float(ref["floor_y_px"])) for ref in refs]
    heights = [marked_elevation(refs[0], p["y_px"]) if manual_scale else p["elevation_m"] for p in predicted]
    pairs = dict(ordered_floor_pairs(targets, heights, TOLERANCE_M))
    available = [i for i, z in enumerate(heights) if z is not None]
    results = {}
    for i, (ref, z) in enumerate(zip(refs, targets)):
        matched = i in pairs
        closest = None
        if available:
            j = pairs[i] if matched else min(available, key=lambda k: abs(heights[k]-z))
            candidate = predicted[j]
            closest = {"layer":candidate["row"], "y_px":candidate["y_px"], "elevation_m":round(heights[j],4),
                       "absolute_error_m":round(abs(heights[j]-z),4), "lithology":candidate["lithology"]}
        results[ref["number"],ref["floor_y_px"]] = {
            "matched_floor":matched, "matched_floor_and_rock":matched and closest["lithology"] == ref["lithology"],
            "closest":closest,
        }
    return results


def score_contacts(project, exported, references):
    numbers = {row["number"] for row in references}
    wells = {str(w["number"]): w for profile in project["profiles"] for w in profile["wells"]}
    predictions = read_export(exported)
    matches = {"automatic":{}, "manual_vertical_reference":{}}
    for number in numbers:
        refs = sorted((r for r in references if r["number"] == number), key=lambda r:float(r["floor_y_px"]))
        for method in matches:
            matches[method].update(match_well(refs, predictions.get(number, []), method == "manual_vertical_reference"))
    details = []
    for ref in references:
        number = ref["number"]
        target_y = float(ref["floor_y_px"])
        row = {
            "number": number, "reference_y_px": target_y,
            "reference_elevation_m": round(marked_elevation(ref, target_y), 4),
            "reference_lithology": ref["lithology"],
            "recognized_depth_m": wells.get(number, {}).get("depth_m"),
            "scale_calibration": wells.get(number, {}).get("scale_calibration"),
        }
        for method, results in matches.items():
            row[method] = results[number,ref["floor_y_px"]]
        details.append(row)
    report = {
        "tolerance_m": TOLERANCE_M, "reference_contacts": len(references), "reference_wells": len(numbers),
        "found_reference_wells": len(numbers & wells.keys()), "workbook_layers": sum(map(len, predictions.values())),
        "wells_missing_depth": [n for n in sorted(numbers & wells.keys()) if wells[n].get("depth_m") is None],
    }
    for method in matches:
        hits = sum(item[method]["matched_floor_and_rock"] for item in details)
        report[method] = {
            "matched_floors": sum(item[method]["matched_floor"] for item in details),
            "contacts_with_elevation": sum(item[method]["closest"] is not None for item in details),
            "matched_floor_and_rock": hits, "fraction": hits / len(details),
        }
    report["contacts"] = details
    return report


def check(project, exported):
    with (ROOT / "validation/new_geology_well_contacts.csv").open(encoding="utf-8", newline="") as stream:
        references = list(csv.DictReader(stream))
    expected_size = [int(references[0][field]) for field in ("native_width", "native_height")]
    if project["image_size_px"] != expected_size or project["pdf_page"] != 11:
        raise ValueError("Разметка требует страницу 11 и исходный размер скана")
    return {
        "sheet": "17905.pdf", "page": 11, "legend": "appendix30", "profile_bounds_px": AREA,
        "scope": "Первые две подошвы в каждой из двух скважин. Остальная часть разреза в этом замере не размечена.",
        "manual_vertical_reference_note": "При расчёте используются указанное вручную устье и высотная опора 1150 м.",
        **score_contacts(project, exported, references),
    }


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
