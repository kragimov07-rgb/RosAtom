"""Сравнить штатный Excel с предварительной ручной оцифровкой всего профиля 18108/24."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from check_new_wells import ROOT, read_export
from section_score import ordered_floor_pairs
from section_source import source_path


def report(project_file, workbook):
    source = "18108"
    project = json.loads(project_file.read_text(encoding="utf-8"))
    sources = json.loads((ROOT / "validation/new_geology_sources.json").read_text(encoding="utf-8"))
    with source_path(project_file, project).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (digest != sources[source]["sha256"] or project.get("pdf_page") != 24
            or project["image_size_px"] != [4030, 1744] or project["legend"] != "appendix13"):
        raise ValueError("Разметка относится к растру 4030 × 1744 страницы 24 архива 18108.")
    with (ROOT / "validation/lithology_18108_p24_review.csv").open(encoding="utf-8", newline="") as f:
        refs = list(csv.DictReader(f))
    with (ROOT / "validation/new_geology_swatch_boxes.csv").open(encoding="utf-8-sig", newline="") as f:
        names = [row["lithology"] for row in csv.DictReader(f) if row["source"] == source]
    predictions = read_export(workbook)
    wells = {}
    for well in dict.fromkeys(r["well"] for r in refs):
        marked = [r for r in refs if r["well"] == well]
        reference = []
        for r in marked:
            collar, datum = float(r["collar_elevation_m"]), float(r["horizon_elevation_m"])
            px = float(r["base_y_px"]) - float(r["collar_y_px"])
            span = float(r["horizon_y_px"]) - float(r["collar_y_px"])
            reference.append(collar-float(r["total_depth_m"]) if r["base_type"] == "забой" else collar+px*(datum-collar)/span)
        automatic = predictions.get(well, [])
        pairs = dict(ordered_floor_pairs(reference, [p["elevation_m"] for p in automatic], .25))
        compared = []
        for i, r in enumerate(marked):
            name = names[int(r["legend_index"])] if r["legend_index"] else None
            prediction = automatic[pairs[i]] if i in pairs else None
            compared.append({"type":r["base_type"], "y_px":float(r["base_y_px"]), "elevation_m":round(reference[i], 4),
                             "draft_lithology":name, "matched":prediction,
                             "height_and_rock":bool(prediction and prediction["lithology"] == name) if name else None})
        wells[well] = {"candidate_rows":len(automatic), "matched":len(pairs), "rows":compared,
                      "unmatched_candidates":[p for j,p in enumerate(automatic) if j not in pairs.values()]}
    return {"source_sha256":digest, "page":24, "expert_review":"pending", "tolerance_m":.25, "wells":wells,
            "unexpected_wells":sorted(set(predictions)-set(wells))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.project,args.workbook),ensure_ascii=False,indent=2),encoding="utf-8")
