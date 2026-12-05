"""Compare OCR transcription against independently read labels in profile order."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from section_score import edits


FIELDS = ("number", "elevation_m", "depth_m", "water_depth_m")
SHEETS = {
    "sample":"development", "part1_p01":"development", "part2_p03":"development",
    "part2_p07":"historical_check", "part3_p30":"diagnostic",
    "part3_p07":"development", "part3_p27":"diagnostic", "18118_p12":"held_out_sheet",
}


def align(expected, actual):
    """Минимум посимвольных правок при сохранении порядка скважин слева направо."""
    blank = ("",)*len(FIELDS)
    m, n = len(expected), len(actual)
    cost = [[0]*(n+1) for _ in range(m+1)]
    action = {}
    for i in range(m+1):
        for j in range(n+1):
            options = []
            if i and j:
                change = sum(edits(a,b) for a,b in zip(expected[i-1], actual[j-1]))
                options.append((cost[i-1][j-1]+change, 0, (i-1,j-1)))
            if i:
                options.append((cost[i-1][j]+sum(map(len,expected[i-1])), 1, (i-1,j)))
            if j:
                options.append((cost[i][j-1]+sum(map(len,actual[j-1])), 2, (i,j-1)))
            if options:
                cost[i][j], _, action[i,j] = min(options)
    i,j = m,n
    while i or j:
        prev_i,prev_j = action[i,j]
        yield (expected[i-1] if i>prev_i else blank, actual[j-1] if j>prev_j else blank)
        i,j = prev_i,prev_j


def report(sheet, project, exclude_wells=()):
    with (ROOT/"validation/numeric_labels.csv").open(encoding="utf-8",newline="") as stream:
        rows=[r for r in csv.DictReader(stream) if r["sheet"]==sheet]
    reference_count = sum(r["number"] not in exclude_wells for r in rows)
    if not reference_count:
        raise ValueError(f"Для выбранных скважин {sheet} нет ручной разметки.")
    symbols=errors=exact=missed=extra=0
    profile_count=max(len(project["profiles"]), max(int(r["profile"]) for r in rows))
    for i in range(1,profile_count+1):
        wells = project["profiles"][i-1]["wells"] if i<=len(project["profiles"]) else []
        found = [tuple(w["ocr_text"].get(key) or "" for key in FIELDS) for w in sorted(wells,key=lambda w:w["mouth_px"][0])]
        expected = [tuple(r[key] for key in FIELDS) for r in rows if r["profile"]==str(i)]
        for reference, observed in align(expected,found):
            if reference[0] in exclude_wells:
                continue
            missed += not any(observed)
            extra += not any(reference)
            for truth,detected in zip(reference,observed):
                errors+=edits(truth,detected)
                symbols+=len(truth)
                exact+=bool(truth) and truth==detected
    return {"sheet":sheet,"split":SHEETS[sheet],"reference_wells":reference_count,"missed_wells":missed,"extra_wells":extra,
            "fields":reference_count*len(FIELDS),"exact":exact,"symbols":symbols,"edits":errors,
            "accuracy":max(0,1-errors/symbols)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet",choices=SHEETS)
    parser.add_argument("result",type=Path)
    parser.add_argument("--exclude-well",action="append",default=[],help="Исключить скважину из расчёта после сопоставления")
    args=parser.parse_args()
    print(json.dumps(report(args.sheet,json.loads(args.result.read_text(encoding="utf-8-sig")),args.exclude_well),indent=2))
