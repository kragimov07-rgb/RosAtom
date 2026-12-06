"""Сверить готовые JSON/XLSX с видимыми засечками, глубинами и ручными подошвами."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from check_new_wells import ROOT, score_contacts
from check_visual_layers import CASES
from section_calibration import absolute_elevation_at


RASTER_SIZES = {"sample": [4859, 2167], "17905_p11": [3909, 2833], "17905_p12": [4500, 2152],
                "17905_p14": [4500, 2499], "18118_p14": [4200, 2150]}


def read_rows(name):
    with (ROOT / "validation" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def run_detection(folder):
    """Повторить условия растрирования и выбора профилей исходной проверки."""
    folder.mkdir(exist_ok=True, parents=True)
    for key, (source, page, legend, _, _) in CASES.items():
        old = ROOT / "work" / "inference_review" / "after" / (key + ".json")
        previous = json.loads(old.read_text(encoding="utf-8-sig"))
        args = [sys.executable, str(ROOT / "section_cli.py"), "detect", str(ROOT / source),
                str(folder / (key + ".json")), "--xlsx", str(folder / (key + ".xlsx")), "--legend", legend]
        if page:
            args.extend(["--page", str(page), "--max-dim", str(previous["pdf_max_dim"])])
        for profile in previous["profiles"]:
            if profile.get("bounds_px"):
                args.extend(["--profile", *map(str, profile["bounds_px"])])
        subprocess.run(args, check=True)


def evaluate(folder):
    ticks = read_rows("well_terminal_ticks.csv")
    results = {}
    for key, (source, page, legend, floor_file, _) in CASES.items():
        path = folder / (key + ".json")
        project = json.loads(path.read_text(encoding="utf-8-sig"))
        if project.get("pdf_page") != page or project.get("legend") != legend or Path(project["image"]).name != source:
            raise ValueError(f"{key}: проверьте исходный лист и легенду")
        if project["image_size_px"] != RASTER_SIZES[key]:
            raise ValueError(f"{key}: координаты разметки заданы для растра {RASTER_SIZES[key]}")
        profiles = project["profiles"]
        refs = {r["number"]: r for r in ticks if r["sheet"] == key}
        floors = read_rows(floor_file)
        heads = {r["number"]: float(r["mouth_m"]) for r in floors}
        if set(heads) != set(refs):
            raise ValueError(f"{key}: списки размеченных скважин не совпали")
        wells = []
        for number, ref in refs.items():
            hits = [(w, p.get("vertical_m_per_px")) for p in profiles for w in p["wells"]
                    if str(w["number"]) == number]
            well, scale = hits[0] if len(hits) == 1 else ({}, None)
            bottom = well.get("bottom_px")
            y_ref, depth = float(ref["tick_y_px"]), float(ref["depth_m"])
            wells.append(dict(number=number, reference_y_px=y_ref, reference_depth_m=depth,
                              bottom_px=bottom, mouth_px=well.get("mouth_px"), depth_m=well.get("depth_m"),
                              collar_elevation_m=well.get("elevation_m"), reference_collar_m=heads[number],
                              matching_numbers=len(hits), tick_within_2px=bool(bottom and abs(bottom[1]-y_ref)<=2),
                              depth_matches=well.get("depth_m")==depth, collar_matches=well.get("elevation_m")==heads[number],
                              bottom_elevation_m=absolute_elevation_at(well, bottom[1], scale) if bottom else None))
        endpoint_refs = [dict(r, reference_y_px=refs[r["number"]]["tick_y_px"],
                              reference_m=heads[r["number"]]-float(refs[r["number"]]["depth_m"])) for r in floors]
        book = path.with_suffix(".xlsx")
        results[key] = dict(
            source=source, page=page, raster_size=project["image_size_px"],
            profile_bounds=[p.get("bounds_px") for p in profiles], reference_floor_file=floor_file,
            expected_floors=len(floors), wells=wells,
            floor_scores_from_printed_horizon=score_contacts(project, book, floors)["automatic"],
            floor_scores_from_printed_depth=score_contacts(project, book, endpoint_refs)["automatic"],
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", type=Path, help="Каталог с JSON и XLSX после section_cli.py detect для пяти листов")
    parser.add_argument("output", type=Path, help="Сохранить построчные результаты в JSON")
    parser.add_argument("--detect", action="store_true", help="Заново распознать исходники в каталоге projects")
    args = parser.parse_args()
    if args.detect:
        run_detection(args.projects)
    scores = evaluate(args.projects)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for sheet, s in scores.items():
        print(sheet, sum(w["tick_within_2px"] for w in s["wells"]), "/", len(s["wells"]),
              "ticks;", s["floor_scores_from_printed_depth"]["matched_floor_and_rock"], "/", s["expected_floors"],
              "floor + rock", flush=True)
