"""Reproduce the external-table interpretation of two sheets, independently of automatic inference."""

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from openpyxl import load_workbook

from section_calibration import absolute_elevation_at, vertical_scale
from section_export import export_workbook
from section_geology import classify_bottom_interval, reclassified_contacts
from section_source import read_sheet, save_project, source_path


REFERENCE = ROOT / "validation/layers_17435_p02_p03.csv"
CONFLICT = {
    1: "Линия на PDF проходит примерно на 993,3 м.",
    2: "Линия на PDF проходит примерно на 981,5 м.",
    3: "Линия на PDF проходит примерно на 965,4 м.",
}


def reference_rows():
    groups = {}
    with REFERENCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["page"]), row["number"])
            groups.setdefault(key, []).append(row)
    for rows in groups.values():
        rows.sort(key=lambda r: int(r["order"]))
        assert [int(r["order"]) for r in rows] == list(range(1, len(rows) + 1))
        assert [r["lower_kind"] for r in rows] == ["contact"] * (len(rows)-1) + ["bottom_of_well"]
    return groups


def project_rows(well, rows, profile_scale):
    head_y = well["mouth_px"][1]
    toe_y = well["bottom_px"][1]
    scale = vertical_scale(well, profile_scale)
    if not scale:
        raise ValueError(f'Нет высотной привязки для {well["number"]}')
    contacts = []
    previous_y = head_y
    for row in rows:
        order = int(row["order"])
        z = float(row["lower_m"])
        rock = row["base_rock"]
        if row["additional"]:
            rock += " + " + row["additional"]
        original_number = row["lower_m"].replace(".", ",")
        source = f'Внешняя таблица, {row["source_photo"]}, строка {order} скважины. На фото {original_number} м.'
        reading = {
            "lithology": rock, "rock_reviewed": True,
            "external_reference": {
                "photo": row["source_photo"], "row_in_well": order, "base_rock": row["base_rock"],
                "additional": row["additional"] or None, "lower_m": z, "lower_kind": row["lower_kind"],
            },
        }
        if row["lower_kind"] == "contact":
            y = round(head_y + (well["elevation_m"] - z) / scale, 6)
            assert previous_y < y < toe_y
            assert absolute_elevation_at(well, y, profile_scale) == z
            source += " Положение на стволе рассчитано по отметке таблицы."
            if well["number"] == "8002":
                source += " " + CONFLICT[order]
            contacts.append(dict(reading, y=y, source=source))
            previous_y = y
        else:
            toe_z = absolute_elevation_at(well, toe_y, profile_scale)
            if abs(toe_z - z) > 0.005:
                raise ValueError(f'Забой {toe_z} м расходится с внешней таблицей {z} м')
            source += " Нижний интервал заканчивается на забое."
            well["bottom_interval"] = dict(reading, top_y_px=previous_y, bottom_y_px=toe_y, source=source)
    well["contacts"] = contacts
    note = "Слои перенесены вручную из таблицы на фотографии. Устье, забой и масштаб взяты из разреза."
    if well["number"] == "8002":
        note += " На PDF первые две границы видны примерно на 993,3 и 981,5 м. В таблице указаны 984,4338 и 976,0496 м."
    well["interpretation"] = note


def check_output(book, original, saved, groups):
    with_source = json.loads(saved.read_text(encoding="utf-8"))
    assert source_path(saved, with_source).resolve() == (ROOT / "17435.pdf").resolve()
    image = read_sheet(source_path(saved, with_source), with_source["pdf_page"], with_source["pdf_max_dim"])
    assert list(image.shape[1::-1]) == with_source["image_size_px"]
    wb = load_workbook(book, read_only=True, data_only=True)
    try:
        it = wb["Слои"].values
        cols = list(next(it))
        records = [dict(zip(cols, r)) for r in it]
    finally:
        wb.close()
    checked = 0
    for old_profile, profile in zip(original["profiles"], with_source["profiles"], strict=True):
        scale = profile.get("vertical_m_per_px")
        for old, well in zip(old_profile["wells"], profile["wells"], strict=True):
            key = (with_source["pdf_page"], well["number"])
            if key not in groups:
                assert old == well
                continue
            for name in set(old) | set(well):
                if name not in ("contacts", "bottom_interval", "interpretation"):
                    assert old.get(name) == well.get(name)
            retained, automatic, changes = reclassified_contacts(image, well, with_source["legend"], "auto", scale)
            assert (retained, automatic, changes) == (well["contacts"], 0, 0)
            assert classify_bottom_interval(image, well, with_source["legend"]) == well["bottom_interval"]
            matching = [r for r in records if str(r["Скважина"]) == key[1]]
            for exported, ref in zip(matching, groups[key], strict=True):
                terminal = ref["lower_kind"] == "bottom_of_well"
                z = float(ref["lower_m"])
                expected = ref["base_rock"] + (" + " + ref["additional"] if ref["additional"] else "")
                assert exported["Литология"] == expected
                assert ref["source_photo"] in exported["Источник"]
                assert exported["Тип нижней границы"] == ("Забой · подошва не вскрыта" if terminal else "Подошва")
                if terminal:
                    assert exported["Подошва, м"] is None
                    assert abs(exported["Отметка низа вскрытого интервала, м"] - z) <= 0.005
                else:
                    assert exported["Подошва, м"] == z
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("auto_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.auto_dir.resolve() == args.output_dir.resolve():
        parser.error("Храните результаты ручной сверки отдельно от автоматической выдачи.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    groups = reference_rows()
    visited = set()
    for page in sorted({p for p, _ in groups}):
        name = f"p{page}.json"
        file = args.auto_dir / name
        original = json.loads(file.read_text(encoding="utf-8-sig"))
        assert original["pdf_page"] == page
        project = deepcopy(original)
        project["image"] = str(source_path(file, original).resolve())
        assert Path(project["image"]).samefile(ROOT / "17435.pdf")
        for profile in project["profiles"]:
            for well in profile["wells"]:
                key = (page, well["number"])
                if key in groups:
                    assert key not in visited
                    project_rows(well, groups[key], profile.get("vertical_m_per_px"))
                    visited.add(key)
        output = args.output_dir / name
        book = output.with_suffix(".xlsx")
        save_project(project, output)
        export_workbook(project, book, project_file=output)
        print(f'{name}: {check_output(book, original, output, groups)} rows verified')
    assert visited == set(groups)


if __name__ == "__main__":
    main()
