"""Сравнить готовые штатные выгрузки с XLSX и ручной разметкой двух PDF."""

import json
import sys
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from check_lithology_holdout import report as page14
from check_new_wells import check as page11, read_export
from check_numeric_labels import report as numeric
from section_export import TEMPLATE
from section_geology import without_horizon_candidates
from section_score import ordered_floor_pairs


def project(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_sample(path):
    book = load_workbook(TEMPLATE, read_only=True, data_only=True)
    observed = read_export(path.with_suffix(".xlsx"))
    wells = []
    try:
        for row in book.active.iter_rows(min_row=2, values_only=True):
            number = str(row[0])
            truth = [(row[i], row[i+1]) for i in range(3, 39, 2) if row[i] is not None]
            actual = observed.get(number, [])
            pairs = ordered_floor_pairs([z for z, _ in truth], [r["elevation_m"] for r in actual], .25)
            wells.append({
                "number": number, "reference": len(truth), "exported": len(actual),
                "matched": len(pairs), "missed": len(truth)-len(pairs), "extra": len(actual)-len(pairs),
                "joint": sum(truth[i][1] == actual[j]["lithology"] for i, j in pairs),
                "sum_absolute_error_m": sum(abs(truth[i][0]-actual[j]["elevation_m"]) for i, j in pairs),
            })
    finally:
        book.close()
    totals = {k: sum(w[k] for w in wells) for k in ("reference", "exported", "matched", "missed", "extra", "joint")}
    totals["mean_absolute_error_of_matched_m"] = round(sum(w["sum_absolute_error_m"] for w in wells)/totals["matched"], 4)
    data = project(path)
    return {**totals, "wells": wells, "ocr": numeric("sample", data)}


def check_archive(name, path):
    if name == "17905_p11":
        result = page11(project(path), path.with_suffix(".xlsx"))
    else:
        result = page14(path, path.with_suffix(".xlsx"))
    auto = result["automatic"]
    exported = read_export(path.with_suffix(".xlsx"))
    pixel_matches = 0
    for number in {row["number"] for row in result["contacts"]}:
        targets = sorted(row["reference_y_px"] for row in result["contacts"] if row["number"] == number)
        detected = [c["y_px"] for c in exported.get(number, [])]
        pixel_matches += len(ordered_floor_pairs(targets, detected, 2.0))
    return {
        "reference": result["reference_contacts"], "exported": result["workbook_layers"],
        "matched": auto["matched_floors"], "missed": result["reference_contacts"]-auto["matched_floors"],
        "joint": auto["matched_floor_and_rock"], "pixel_matches_at_2px": pixel_matches,
        "contacts": result["contacts"],
    }


def wells(data):
    return {w["number"]: w for profile in data["profiles"] for w in profile["wells"]}


def compare(name):
    baseline = ROOT / ("work/validation_after" if name == "sample" else "work/lithology/revision") / (name+".json")
    current = HERE / (name+".json")
    old, new = wells(project(baseline)), wells(project(current))
    fields = ("mouth_px", "bottom_px", "elevation_m", "depth_m", "water_depth_m", "ocr_text", "scale_calibration")
    changes = {n: [key for key in fields if old[n].get(key) != new[n].get(key)] for n in old.keys() & new.keys()}
    score = check_sample if name == "sample" else lambda path: check_archive(name, path)
    return {
        "baseline_project": str(baseline.relative_to(ROOT).as_posix()), "baseline": score(baseline),
        "current": score(current), "added_wells": sorted(new.keys()-old.keys()), "lost_wells": sorted(old.keys()-new.keys()),
        "changed_geometry_ocr_and_scale_fields": {n: keys for n, keys in changes.items() if keys},
        "candidates_on_signed_horizons": {
            n: len(w["contact_candidates_px"])-len(without_horizon_candidates(w)) for n, w in new.items()
        },
    }


if __name__ == "__main__":
    results = {name: compare(name) for name in ("sample", "17905_p11", "18118_p14")}
    (HERE/"comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for name, run in results.items():
        print(name, {stage: [(k, run[stage][k]) for k in ("matched", "missed", "joint")] for stage in ("baseline", "current")})
