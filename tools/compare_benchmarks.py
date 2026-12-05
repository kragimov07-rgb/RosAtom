"""Сверить замеры по листам, эталонный XLSX и повторную выгрузку из JSON."""

import argparse
import json
import tempfile
from pathlib import Path

from openpyxl import load_workbook

from run_validation import ROOT, validation_cases
from check_new_wells import check
from check_numeric_labels import report
from section_score import ordered_floor_pairs
from section_export import TEMPLATE, export_workbook


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cells(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return {ws.title:list(ws.values) for ws in book}
    finally:
        book.close()


def sample_layers(path):
    actual = cells(path)["Слои"]
    expected = cells(TEMPLATE)["Sheet1"]
    by_well = {}
    for row in actual[1:]:
        by_well.setdefault(str(row[2]), []).append((row[4],row[5]))
    count = matched = correct = extra = 0
    errors = []
    for row in expected[1:]:
        reference = [(row[i],row[i+1]) for i in range(3,39,2) if row[i] is not None]
        predicted = by_well.pop(str(row[0]), [])
        pairs = ordered_floor_pairs([z for z,_ in reference], [z for z,_ in predicted], .25)
        count += len(reference)
        matched += len(pairs)
        extra += len(predicted)-len(pairs)
        for i,j in pairs:
            errors.append(abs(reference[i][0] - predicted[j][0]))
            correct += reference[i][1] == predicted[j][1]
    return {"reference":count, "matched":matched, "missed":count-matched,
            "extra":extra+sum(map(len,by_well.values())), "joint":correct,
            "matched_mean_absolute_error_m":round(sum(errors)/len(errors),4) if errors else None}


def summarize(folder, verify_export):
    legacy = [name for name, *_ in validation_cases()]
    names = [*legacy, "18118_p12", "17905_p11"]
    ocr, runs = {}, {}
    version = read(folder/"implementation.json")["sha256"]
    with tempfile.TemporaryDirectory() as temp:
        for name in names:
            project = read(folder/(name+".json"))
            book = folder/(name+".xlsx")
            runs[name] = read(folder/(name+"_run.json"))
            if runs[name]["implementation_sha256"] != version:
                raise ValueError(f"{name}: замер сделан другой версией приложения")
            if name != "17905_p11":
                ocr[name] = report(name, project)
            if verify_export:
                repeated = Path(temp)/(name+".xlsx")
                export_workbook(project, repeated)
                if cells(book) != cells(repeated):
                    raise ValueError(f"{name}: исходная выгрузка и повторный экспорт имеют разные ячейки")
    keys = ("reference_wells","missed_wells","extra_wells","fields","exact","symbols","edits")
    total = {k:sum(ocr[name][k] for name in legacy) for k in keys}
    total["accuracy"] = max(0,1-total["edits"]/total["symbols"])
    return {"historical_seven":total, "ocr_by_sheet":ocr, "runs":runs,
            "sample_layers":sample_layers(folder/"sample.xlsx"),
            "partial_layers":check(read(folder/"17905_p11.json"),folder/"17905_p11.xlsx"),
            "repeat_exports_verified":len(names) if verify_export else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before, after = summarize(args.before, False), summarize(args.after, True)
    for key in before["runs"]:
        for field in ("source_sha256","page","bounds_px","image_size_px"):
            if before["runs"][key][field] != after["runs"][key][field]:
                raise ValueError(f"{key}: изменился вход {field}")
    args.output.write_text(json.dumps({"before":before,"after":after},ensure_ascii=False,indent=2),encoding="utf-8")
    for result in (before,after):
        print(result["historical_seven"],result["ocr_by_sheet"]["18118_p12"],result["sample_layers"])
