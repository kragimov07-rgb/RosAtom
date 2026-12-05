"""Compare ore interval depths and grade classes against manually transcribed PDF labels."""

import argparse
import csv
import json
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]


def score(page, workbook):
    with (ROOT / f"validation/ore_18118_p{page}.csv").open(encoding="utf-8", newline="") as stream:
        references = list(csv.DictReader(stream))
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        values = book["Оруднение"].values
        headings = next(values)
        actual = [dict(zip(headings, row)) for row in values]
        found_wells = [str(row[0]) for row in list(book["Sheet1"].values)[1:]]
    finally:
        book.close()
    unused = list(range(len(actual)))
    rows = []
    for ref in references:
        top, bottom = float(ref["top_depth_m"]), float(ref["bottom_depth_m"])
        category = ">=0.01" if float(ref["grade_percent"]) >= .01 else "<0.01"
        match = next((i for i in unused if str(actual[i]["Скважина"]) == ref["well"]
                      and (actual[i]["Глубина кровли, м"], actual[i]["Глубина подошвы, м"]) == (top, bottom)), None)
        row = actual[match] if match is not None else None
        if row is not None:
            unused.remove(match)
        rows.append({
            "well": ref["well"], "top_depth_m": top, "bottom_depth_m": bottom,
            "reference_grade_percent": float(ref["grade_percent"]), "reference_category": category,
            "depths_match": row is not None, "category_match": row is not None and row["Категория"] == category,
            "numeric_fields_match": {name: row is not None and row[column] == float(ref[name])
                                     for name, column in (("thickness_m", "Мощность по подписи, м"),
                                                          ("grade_percent", "Содержание, %"),
                                                          ("metal_thickness", "Метропроцент, м·%"))},
            "xlsx_row": match + 2 if match is not None else None, "observed": row,
        })
    return {
        "page": page, "found_wells": found_wells, "reference_intervals": len(rows),
        "matched_depth_pairs": sum(r["depths_match"] for r in rows),
        "matched_depths_and_category": sum(r["category_match"] for r in rows),
        "matched_numeric_fields": {name: sum(r["numeric_fields_match"][name] for r in rows)
                                   for name in ("thickness_m", "grade_percent", "metal_thickness")},
        "by_category": {c: {"total": sum(r["reference_category"] == c for r in rows),
                            "correct": sum(r["reference_category"] == c and r["category_match"] for r in rows)}
                        for c in ("<0.01", ">=0.01")},
        "extra_intervals": [actual[i] for i in unused], "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=int, choices=(11, 16, 17))
    parser.add_argument("xlsx", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = score(args.page, args.xlsx)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["matched_depth_pairs"], result["matched_depths_and_category"], result["reference_intervals"])
