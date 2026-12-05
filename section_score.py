"""Оценка выгрузки относительно независимо проверенного JSON того же листа."""

import argparse
import json
from pathlib import Path

from section_export import measure_well


def edits(first, second):
    row=list(range(len(second)+1))
    for i,a in enumerate(first,1):
        next_row=[i]
        for j,b in enumerate(second,1):
            next_row.append(min(row[j]+1,next_row[-1]+1,row[j-1]+(a!=b)))
        row=next_row
    return row[-1]


def by_well(project):
    rows={}
    for profile in project["profiles"]:
        for well in profile["wells"]:
            key=(profile["name"],str(well["number"]))
            if key in rows:
                raise ValueError(f"Повтор номера в профиле: {key}")
            *_,layers=measure_well(well,profile.get("vertical_m_per_px"))
            rows[key]=(well,layers)
    return rows


def numeric_text(value):
    if value is None:
        return ""
    return format(value,".12g") if isinstance(value,(int,float)) else str(value)


def compare_layers(layers, predicted, tolerance):
    """Сопоставить последовательности подошв сверху вниз без повторного использования."""
    extra = sum(layer[0] is None for layer in predicted)
    layers = [layer for layer in layers if layer[0] is not None]
    predicted = [layer for layer in predicted if layer[0] is not None]
    i = j = matched = correct = 0
    while i<len(layers) and j<len(predicted):
        delta=predicted[j][0]-layers[i][0]
        if delta>tolerance:
            j+=1
            extra+=1
        elif delta < -tolerance:
            i+=1
        else:
            correct += bool(layers[i][1]) and layers[i][1]==predicted[j][1]
            matched+=1
            i+=1
            j+=1
    return matched, correct, extra+len(predicted)-j


def score(reference, actual, tolerance):
    if tolerance<0:
        raise ValueError("Допуск должен быть неотрицательным.")
    expected, found=by_well(reference),by_well(actual)
    symbols=errors=class_hits=extra_layers=total_layers=matched_layers=0
    for key in expected.keys() | found.keys():
        truth, layers=expected.get(key,({},[]))
        observed, predicted=found.get(key,({},[]))
        for field in ("number","elevation_m","depth_m","water_depth_m"):
            a,b=numeric_text(truth.get(field)),numeric_text(observed.get(field))
            symbols+=len(a)
            errors+=edits(a,b)
        total_layers+=len(layers)
        matched, correct, extra = compare_layers(layers, predicted, tolerance)
        matched_layers+=matched
        class_hits+=correct
        extra_layers+=extra
    return {
        "reference_wells":len(expected),"matched_wells":len(expected.keys() & found.keys()),
        "extra_wells":len(found.keys()-expected.keys()), "reference_symbols":symbols,
        "symbol_edits":errors, "normalized_symbol_accuracy":max(0,1-errors/symbols) if symbols else None,
        "reference_layers":total_layers,"matched_boundaries":matched_layers,"extra_layers":extra_layers,
        "correct_lithology":class_hits,"layer_accuracy":class_hits/total_layers if total_layers else None,
        "tolerance_m":tolerance,
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("result",type=Path)
    parser.add_argument("--tolerance",type=float,required=True,help="Допуск абсолютной отметки подошвы в метрах")
    args=parser.parse_args()
    print(json.dumps(score(json.loads(args.reference.read_text(encoding="utf-8-sig")),
                           json.loads(args.result.read_text(encoding="utf-8-sig")),args.tolerance),indent=2))
