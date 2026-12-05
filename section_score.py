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


def ordered_floor_pairs(reference, predicted, tolerance):
    """Максимум совпадений по порядку, затем минимум общей ошибки высот. Порода не влияет на выбор."""
    m, n = len(reference), len(predicted)
    scores = [[(0, 0.)] * (n + 1) for _ in range(m + 1)]
    previous = {}
    for i, truth in enumerate(reference, 1):
        for j, value in enumerate(predicted, 1):
            options = [(scores[i-1][j], (i-1, j)), (scores[i][j-1], (i, j-1))]
            if truth is not None and value is not None and abs(truth-value) <= tolerance:
                count, negative_error = scores[i-1][j-1]
                options.insert(0, ((count+1, negative_error-abs(truth-value)), (i-1, j-1)))
            scores[i][j], previous[i, j] = max(options, key=lambda x: x[0])
    i, j = m, n
    pairs = []
    while i and j:
        a, b = previous[i, j]
        if a < i and b < j:
            pairs.append((a, b))
        i, j = a, b
    return pairs[::-1]


def compare_layers(layers, predicted, tolerance):
    pairs = ordered_floor_pairs([v[0] for v in layers], [v[0] for v in predicted], tolerance)
    correct = sum(bool(layers[i][1]) and layers[i][1] == predicted[j][1] for i,j in pairs)
    return len(pairs), correct, len(predicted)-len(pairs)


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
