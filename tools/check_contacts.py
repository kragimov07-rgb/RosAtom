"""Проверка пересечений у ствола с подошвами из Разрез_1.xlsx в метрах."""

import argparse
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from section_cv import contact_candidates
from section_export import TEMPLATE
from section_score import compare_layers
from section_source import read_sheet, source_path


def evaluate(project_path, tolerance):
    project = json.loads(project_path.read_text(encoding="utf-8-sig"))
    image = read_sheet(source_path(project_path,project))
    wells = {str(w["number"]):(w,p.get("vertical_m_per_px")) for p in project["profiles"] for w in p["wells"]}
    # Скважины выбраны через одну в порядке на профиле до подбора порога контраста.
    development = {"7320", "7321", "7322"}
    results = []
    book = load_workbook(TEMPLATE,read_only=True,data_only=True)
    try:
        for row in book.active.iter_rows(min_row=2,values_only=True):
            number = str(row[0])
            well,scale = wells[number]
            head = well["elevation_m"]
            points = (*well["mouth_px"],*well["bottom_px"])
            scale = scale or well["depth_m"]/(points[3]-points[1])
            reference = [row[i:i+2] for i in range(3,39,2) if row[i] is not None]
            ys = contact_candidates(image,points)
            predicted = [(head-(y-points[1])*scale,None) for y in ys]
            matched,_,extra = compare_layers(reference,predicted,tolerance)
            results.append({"well":number, "split":"development" if number in development else "reserved",
                            "reference":len(reference), "matched":matched, "extra":extra})
    finally:
        book.close()
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("--tolerance",type=float,default=.25)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project,args.tolerance), indent=2))
