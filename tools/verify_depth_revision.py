"""Сравнить штатные прогоны девяти листов и сохранить разрез с пересмотренной глубиной."""

import argparse
import json
import shutil
from itertools import zip_longest
from pathlib import Path

from openpyxl.utils import get_column_letter

from compare_benchmarks import cells, read, summarize
from section_source import save_project, source_path


TARGET = "part3_p07"


def wells(project):
    rows = {}
    for profile in project["profiles"]:
        for well in profile["wells"]:
            key = (profile["name"], well["number"])
            if key in rows:
                raise ValueError(f"Повтор номера {key}")
            rows[key] = well
    return rows


def compare_wells(before, after):
    first, second = wells(before), wells(after)
    changes = []
    for profile, number in sorted(first.keys() & second.keys()):
        key = (profile, number)
        old, new = first[key], second[key]
        fields = {}
        for name in ("mouth_px", "bottom_px", "ocr_text", "depth_m", "elevation_m", "water_depth_m", "water_label_y"):
            if old.get(name) != new.get(name):
                fields[name] = {"before":old.get(name), "after":new.get(name)}
        for name in ("contacts", "contact_candidates_px", "ore_intervals"):
            a, b = old.get(name, []), new.get(name, [])
            if a != b:
                fields[name] = {"before_count":len(a), "after_count":len(b)}
        if old.get("scale_calibration") != new.get("scale_calibration"):
            fields["scale_calibration"] = {"before":old.get("scale_calibration"), "after":new.get("scale_calibration")}
        old_evidence, new_evidence = old.get("ocr_evidence", {}), new.get("ocr_evidence", {})
        for field in sorted(old_evidence.keys() | new_evidence.keys()):
            if old_evidence.get(field) != new_evidence.get(field):
                fields.setdefault("ocr_evidence", {})[field] = {
                    "before":old_evidence.get(field), "after":new_evidence.get(field)}
        if fields:
            changes.append({"profile":profile, "number":number, "fields":fields})
    return {"found_before":len(first), "found_after":len(second), "removed":sorted(first.keys()-second.keys()),
            "added":sorted(second.keys()-first.keys()), "changed":changes}


def workbook_changes(before, after):
    changes = {}
    for name in sorted(before.keys() | after.keys()):
        count, examples = 0, []
        for i, (a, b) in enumerate(zip_longest(before.get(name, []), after.get(name, []), fillvalue=()), 1):
            for j, (old, new) in enumerate(zip_longest(a,b), 1):
                if old != new:
                    count += 1
                    if len(examples) < 5:
                        examples.append({"cell":f"{get_column_letter(j)}{i}", "before":old, "after":new})
        if count:
            changes[name] = {"count":count, "first_differences":examples}
    return changes


def target_layers(workbook):
    """Строки фактического экспорта скважины 85, включая исходные пиксели и отметки."""
    layer_rows = workbook["Слои"]
    result = []
    for row in layer_rows[1:]:
        values = dict(zip(layer_rows[0], row))
        if str(values["Скважина"]) == "85":
            result.append({k:values[k] for k in ("Слой", "Y, px", "Подошва, м", "Литология")})
    return result


def verify(before_folder, after_folder, output):
    old, new = summarize(before_folder, False), summarize(after_folder, True)
    pages = {}
    for name, run in new["runs"].items():
        old_run = old["runs"][name]
        for field in ("file", "source_sha256", "page", "bounds_px", "image_size_px", "legend", "manual_edits", "calibration"):
            if run[field] != old_run[field]:
                raise ValueError(f"{name}: различается условие {field}")
        old_project = read(before_folder/(name+".json"))
        new_project = read(after_folder/(name+".json"))
        old_book = cells(before_folder/(name+".xlsx"))
        new_book = cells(after_folder/(name+".xlsx"))
        pages[name] = {
            "conditions":run,
            "baseline_wall_seconds":old_run["wall_seconds"],
            "current_wall_seconds":run["wall_seconds"],
            "same_project_except_relative_source":(old_project | {"image":None}) == (new_project | {"image":None}),
            "wells":compare_wells(old_project, new_project),
            "workbook_changed_cells":workbook_changes(old_book, new_book),
        }
        if name == TARGET:
            pages[name]["xlsx_well_85_layers"] = {"before":target_layers(old_book), "after":target_layers(new_book)}
        if name in new["ocr_by_sheet"]:
            pages[name]["numeric"] = {"before":old["ocr_by_sheet"][name], "after":new["ocr_by_sheet"][name]}
    result = {
        "baseline_code_sha256":read(before_folder/"implementation.json")["sha256"],
        "tested_code":read(after_folder/"implementation.json"),
        "ocr_report":"tools/check_numeric_labels.py",
        "historical_seven":{"before":old["historical_seven"], "after":new["historical_seven"]},
        "full_sample_layers":{"before":old["sample_layers"], "after":new["sample_layers"]},
        "partial_17905_p11":{"before":old["partial_layers"], "after":new["partial_layers"]},
        "repeat_exports_verified":new["repeat_exports_verified"], "pages":pages,
    }
    output.mkdir(parents=True, exist_ok=True)
    source = after_folder/(TARGET+".json")
    project = read(source)
    original = source_path(source, project).resolve(strict=True)
    save_project(project | {"image":str(original)}, output/source.name)
    for name in (TARGET+".xlsx", TARGET+"_overlay.png"):
        shutil.copyfile(after_folder/name, output/name)
    (output/"comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify(args.baseline.resolve(), args.current.resolve(), args.output.resolve())
    print(result["historical_seven"])
