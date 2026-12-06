"""Reopen the three regular CLI exports. Compare measured boundaries and numbers against the 10 printed rows."""

import csv
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from section_score import ordered_floor_pairs
from section_source import read_sheet
from section_legend_catalog import _sample_boxes
from tools.check_17435_layers import base_matches


def records(sheet):
    rows = iter(sheet.values)
    headers = next(rows)
    return [dict(zip(headers, row)) for row in rows]


def check_inputs():
    for case, pdf, page in (("case-a", "17435.pdf", 2), ("case-b", "18118.pdf", 11)):
        isolated = read_sheet(HERE / (case + ".png"))
        assert np.array_equal(isolated, read_sheet(ROOT / pdf, page))
    isolated = read_sheet(HERE / "case-a.png")
    without_reference = read_sheet(HERE / "case-a-no-ref.png")
    assert np.count_nonzero(np.any(isolated != without_reference, axis=2)) == 6600
    for left, top, right, bottom in ((3240,1451,3587,1488), (3693,1295,3843,1330)):
        isolated[top:bottom,left:right] = 255
    assert np.array_equal(isolated, without_reference)


def compare_rocks(real_layers):
    refs = {}
    with (ROOT / "validation/layers_17435_p02_p03.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["page"] == "2":
                refs.setdefault(row["number"], []).append(row)
    base_hits = matched_floors = n_contacts = 0
    for well, expected in refs.items():
        found = [r for r in real_layers if str(r["Скважина"]) == well]
        top = float(expected[0]["pdf_collar_m"])
        for ref in expected:
            floor = float(ref["lower_m"])
            midpoint = (floor + top) / 2
            rock = next((r["Литология"] for r in found if r["Отметка кровли, м"] is not None
                         and r["Отметка низа вскрытого интервала, м"] is not None
                         and r["Отметка кровли, м"] >= midpoint > r["Отметка низа вскрытого интервала, м"]), None)
            base_hits += base_matches(rock or "", ref["base_rock"])
            top = floor
        expected_floors = [float(r["lower_m"]) for r in expected if r["lower_kind"] == "contact"]
        found_floors = [r["Подошва, м"] for r in found if r.get("Тип нижней границы") == "Подошва"]
        n_contacts += len(expected_floors)
        matched_floors += len(ordered_floor_pairs(expected_floors, found_floors, 1.0))
    return {"reference_layers":sum(map(len, refs.values())), "base_at_midpoint":base_hits,
            "reference_contacts":n_contacts, "contacts_within_1m":matched_floors}


def check_case(name):
    project = json.loads((HERE / f"{name}.json").read_text(encoding="utf-8-sig"))
    assert (HERE / project["image"]).resolve() == (HERE / f"{name}.png").resolve()
    image = read_sheet(HERE / f"{name}.png")
    geometry = [{"bounds_px": p.get("bounds_px"), "wells": [
        {k:w.get(k) for k in ("mouth_px", "bottom_px", "contact_candidates_px")} for w in p["wells"]
    ]} for p in project["profiles"]]
    original_boxes = list(_sample_boxes(image, project["profiles"]))
    assert original_boxes and original_boxes == list(_sample_boxes(image, geometry))
    workbook = load_workbook(HERE / f"{name}.xlsx", read_only=True, data_only=True)
    try:
        main_rows = list(workbook.active.values)[1:]
        wells = [str(row[0]) for row in main_rows]
        layers = records(workbook["Слои"])
        ore = records(workbook["Оруднение"])
    finally:
        workbook.close()
    assert set(wells) == {str(w["number"]) for p in project["profiles"] for w in p["wells"]}
    assert set(wells) == {str(row["Скважина"]) for row in ore} == {str(row["Скважина"]) for row in layers}
    measured = [row for row in ore if row["Тип записи"] == "Рудный интервал"]
    real_layers = [row for row in layers if row["Тип записи"] == "Слой"]
    notes = [row for row in ore if row["Тип записи"] == "Статус проверки"]
    assert len(notes) + len(measured) == len(ore)
    assert all(r["Глубина кровли, м"] is None and r["Глубина подошвы, м"] is None for r in notes)
    assert all(row[43] == sum(str(r["Скважина"]) == str(row[0]) for r in measured) for row in main_rows)
    selection = project["legend_selection"]
    assert len({s["legend"] for s in selection["scores"]}) == 7
    confidence = {"low": "Низкая", "medium": "Средняя", "high": "Высокая"}[selection["confidence"]]
    color_used = bool((selection.get("color_evidence") or {}).get("used"))
    assert all(r["Подобранная легенда"] and r["Уверенность выбора легенды"] == confidence
               and r["Основание выбора легенды"] and ("цвету фона" in r["Основание выбора легенды"]) == color_used
               for r in layers + ore)
    alternative_rows = [
        {"well":w["number"], "y_px":row["y"], **alternative}
        for profile in project["profiles"] for w in profile["wells"]
        for row in w["contacts"]
        if (alternative := (row.get("hatch_match") or {}).get("alternative_catalog"))
    ]
    result = {
        "selection": selection,
        "geometry_only_boxes_verified":len(original_boxes),
        "notes_offering_another_catalog": alternative_rows,
        "wells": wells,
        "interval_rows": len(real_layers),
        "layers_with_name": sum(bool(r["Литология"]) for r in real_layers),
        "ore_intervals": len(measured),
        "layer_status_rows": len(layers) - len(real_layers),
        "ore_status_rows": len(notes),
        "ore_status_by_well": {r["Скважина"]: r["Результат проверки"] for r in notes},
    }
    if name == "case-b":
        with (ROOT / "validation/ore_18118_p11.csv").open(encoding="utf-8-sig", newline="") as stream:
            expected = Counter((r["well"], Decimal(r["top_depth_m"]), Decimal(r["bottom_depth_m"]))
                               for r in csv.DictReader(stream))
        observed = Counter((str(r["Скважина"]), Decimal(str(r["Глубина кровли, м"])),
                            Decimal(str(r["Глубина подошвы, м"]))) for r in measured)
        result.update(reference_pairs=expected.total(), exact_pairs=(observed & expected).total(),
                      extra_pairs=list((observed - expected).elements()), missing_pairs=list((expected - observed).elements()),
                      exact_by_well=Counter(well for well, top, bottom in (observed & expected).elements()))
    else:
        result.update(compare_rocks(real_layers))
    return result


if __name__ == "__main__":
    check_inputs()
    result = {name: check_case(name) for name in ("case-a", "case-b", "case-a-no-ref")}
    text = json.dumps(result, indent=2, ensure_ascii=False, default=str)
    (HERE / "results.json").write_text(text + "\n", encoding="utf-8")
    for name, row in result.items():
        s = row["selection"]
        print(name, s["legend"], s["basis"], s["confidence"], row["interval_rows"],
              row["layers_with_name"], row["ore_intervals"], row["ore_status_rows"], row.get("exact_pairs"))
