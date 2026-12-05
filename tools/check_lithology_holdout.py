"""Оценить ранее не размеченную страницу 14 архива 18118 по готовой выгрузке."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from check_new_wells import ROOT, marked_elevation, read_export, score_contacts
from section_score import ordered_floor_pairs
from section_source import source_path


PAGE = 14
SIZE = [4200, 2150]
AREA = [35, 315, 3600, 1035]
LEGEND = "appendix9"
SOURCE_SHA256 = "b10cd5309a792416fb2514988096b01c013d00df5b66981d20f84165cc3a9e32"
REFERENCES = ROOT / "validation/lithology_18118_p14.csv"


def report(project_file, workbook):
    with REFERENCES.open(encoding="utf-8", newline="") as stream:
        references = list(csv.DictReader(stream))
    project = json.loads(project_file.read_text(encoding="utf-8"))
    if (project["pdf_page"], project["image_size_px"], project["legend"]) != (PAGE, SIZE, LEGEND):
        raise ValueError("Разметка относится к 18118, странице 14, растру 4200 × 2150 и приложению 9.")
    if [p["bounds_px"] for p in project["profiles"]] != [AREA]:
        raise ValueError("Изменилась контрольная область профиля.")
    with source_path(project_file, project).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Хеш исходного PDF отличается от размеченного разреза.")

    metrics = score_contacts(project, workbook, references)
    predicted = read_export(workbook)
    geometry = []
    for number in dict.fromkeys(ref["number"] for ref in references):
        refs = [ref for ref in references if ref["number"] == number]
        floors = [row for row in predicted.get(number, []) if row["y_px"] is not None]
        observed = [int(ref["floor_y_px"]) for ref in refs]
        recognised = [floor["y_px"] for floor in floors]
        pairs = dict(ordered_floor_pairs(observed, recognised, 2.0))
        for i, ref in enumerate(refs):
            floor = floors[pairs[i]] if i in pairs else None
            geometry.append({
                "number": number, "reference_y_px": observed[i],
                "reference_elevation_m": round(marked_elevation(ref, observed[i]), 4),
                "reference_lithology": ref["lithology"], "matched": floor,
                "pixel_error": round(abs(floor["y_px"] - observed[i]), 2) if floor else None,
            })
    return {
        "source": "18118.pdf", "source_sha256": SOURCE_SHA256, "page": PAGE, "size_px": SIZE,
        "area_px": AREA, "legend": LEGEND,
        "scope": "Выборочный контроль восьми читаемых подошв трёх скважин.",
        "reference_uncertainty": "Центр штриха отмечен с точностью около 1–2 пикселей. "
        "Отметки получены от устья и напечатанной горизонтали 1100 м.",
        "pixel_matches": sum(row["matched"] is not None for row in geometry),
        "pixel_tolerance": 2.0, "pixel_matches_detail": geometry,
        **metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("xlsx", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = report(args.project, args.xlsx)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["automatic"])
