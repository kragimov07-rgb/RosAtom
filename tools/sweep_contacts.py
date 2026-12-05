"""Подбор порога contact_candidates по правильной таблице Разрез_1_ред.xlsx."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from section_cv import contact_candidates
from section_source import read_sheet, source_path
from tools.improve_sample import parse_correct_table

TOL = 0.25


def match_accuracy(true_marks, predicted_marks, tol):
    used = set()
    matched = 0
    for t in true_marks:
        best = min((abs(p - t), i) for i, p in enumerate(predicted_marks) if i not in used)
        if best[0] <= tol:
            matched += 1
            used.add(best[1])
    return matched, len(predicted_marks) - matched


def main():
    proj = json.loads(Path("_tools/candy/review2.json").read_text(encoding="utf-8"))
    image = read_sheet(source_path("_tools/candy/review2.json", proj))
    wells = {w["number"]: w for p in proj["profiles"] for w in p["wells"]}
    correct = parse_correct_table("Разрез_1_ред.xlsx")

    per_well = {}
    for number, (elevation, floors) in correct.items():
        well = wells[number]
        mouth, bottom = well["mouth_px"], well["bottom_px"]
        scale = well["depth_m"] / (bottom[1] - mouth[1])
        per_well[number] = (well, elevation, [f for f, _ in floors], scale)

    print(f"{'порог':>6} | {'подошвы':>12} | {'лишние':>8} | {'точность':>8}")
    print("-" * 46)
    for thr in (0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.35):
        total_m, total_t, total_e = 0, 0, 0
        for number, (well, elevation, true_marks, scale) in per_well.items():
            mouth, bottom = well["mouth_px"], well["bottom_px"]
            cands = contact_candidates(image, (*mouth, *bottom), thr)
            cands = [c for c in cands if mouth[1] < c <= bottom[1]]
            pred_marks = [elevation - (c - mouth[1]) * scale for c in cands]
            m, e = match_accuracy(true_marks, pred_marks, TOL)
            total_m += m; total_t += len(true_marks); total_e += e
        print(f"{thr:6.2f} | {total_m:3d}/{total_t:<9d} | {total_e:6d} | {total_m/total_t*100:6.1f}%")


if __name__ == "__main__":
    main()
