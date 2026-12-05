"""Проследить через JSON и лист «Слои» одну и ту же реальную границу в обеих выгрузках."""

import csv
import json
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def trace(folder, refs):
    p = json.loads((folder/"17905_p11.json").read_text(encoding="utf-8"))
    ws = {str(w["number"]): w for profile in p["profiles"] for w in profile["wells"]}
    book = load_workbook(folder/"17905_p11.xlsx", data_only=True)
    sheet = book["Слои"]
    hs = tuple(c.value for c in sheet[1])
    layers = [dict(zip(hs, row)) for row in sheet.values if row[0] != hs[0]]
    out = []
    for r in refs:
        number = r["number"]
        well = ws[number]
        y = int(r["floor_y_px"])
        row = min((row for row in layers if str(row["Скважина"]) == number),
                  key=lambda row: abs(row["Y, px"]-y))
        y1 = float(r["mouth_y_px"])
        y2 = float(r["reference_y_px"])
        z1 = float(r["mouth_m"])
        expected = z1+(y-y1)*(float(r["reference_m"])-z1)/(y2-y1)
        i = row["Слой"]
        cell = None if i > 18 else f"{get_column_letter(2*i+2)}{row['Строка XLSX']}"
        value = row["Подошва, м"]
        if cell:
            assert book.active[cell].value == value
        out.append({
            "number":number,"reference_y_px":y,"detected_y_px":row["Y, px"],
            "mouth_px":well["mouth_px"],"depth_m":well["depth_m"],
            "calibration":well.get("scale_calibration"), "cell":cell, "absolute_elevation_m":value,
            "reference_elevation_m":round(expected,4),"absolute_error_m":round(abs(value-expected),4) if value is not None else None,
            "expected_rock":r["lithology"],"rock":row["Литология"],
        })
    book.close()
    return out


with (ROOT/"validation/new_geology_well_contacts.csv").open(encoding="utf-8",newline="") as stream:
    refs = list(csv.DictReader(stream))
after = Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"after"
before = Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/"deliverables/validation"
result = {
    "matching":"Ближайшая по пикселю к ручной границе строка. Позволяет отследить один физический контакт до и после.",
    "before":trace(before,refs),"after":trace(after,refs),
}
(OUT/"trace.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print([(r["number"],r["cell"],r["absolute_elevation_m"],r["absolute_error_m"]) for r in result["after"]])
