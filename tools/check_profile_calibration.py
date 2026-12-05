"""Проверка резервного вертикального масштаба при поочерёдно скрытой глубине."""

import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_calibration import ELEVATION_TOLERANCE_M, apply_profile_calibration


def main():
    output = ROOT / "deliverables/validation"
    project = json.loads((output / "part1_p01.json").read_text(encoding="utf-8"))
    with (ROOT / "validation/numeric_labels.csv").open(encoding="utf-8", newline="") as stream:
        truth = {row["number"]: float(row["depth_m"]) for row in csv.DictReader(stream)
                 if row["sheet"] == "part1_p01"}
    rows = []
    for profile in project["profiles"]:
        for index, original in enumerate(profile["wells"]):
            number = str(original["number"])
            if number not in truth:
                continue
            wells = deepcopy(profile["wells"])
            probe = wells[index]
            probe["depth_m"] = None
            apply_profile_calibration(wells)
            calibration = probe.get("scale_calibration")
            row = {"profile": profile["name"], "number": number, "reference_depth_m": truth[number]}
            if calibration:
                height = probe["bottom_px"][1] - probe["mouth_px"][1]
                estimate = calibration["m_per_px"] * height
                row.update(reference_wells=calibration["reference_wells"], estimated_depth_m=round(estimate, 4),
                           absolute_error_m=round(abs(estimate - truth[number]), 4))
            rows.append(row)
    errors = [row["absolute_error_m"] for row in rows if "absolute_error_m" in row]
    report = {
        "sheet": "part1_p01", "scene": "Первая папка, страница 1, три профиля",
        "method": "В каждом опыте из проекта скрывается одна глубина, затем высота ствола умножается на масштаб соседей.",
        "reference_wells": len(rows), "estimated": len(errors),
        "within_0_25_m": sum(error <= ELEVATION_TOLERANCE_M for error in errors),
        "median_absolute_error_m": median(errors) if errors else None,
        "max_absolute_error_m": max(errors, default=None), "wells": rows,
    }
    (output / "profile_calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in report.items() if key not in ("scene", "method", "wells")})


if __name__ == "__main__":
    main()
