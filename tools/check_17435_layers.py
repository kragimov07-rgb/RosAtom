"""Compare ordinary CLI workbooks against the 21 entries transcribed from the four photos."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from section_score import ordered_floor_pairs


def exported_layers(path):
    book = load_workbook(path, read_only=True, data_only=True)
    wells = defaultdict(list)
    try:
        rows = book["Слои"].values
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            terminal = row["Тип нижней границы"] == "Забой · подошва не вскрыта"
            rock = row["Литология"] or ""
            _, marker, detail = (row["Источник"] or "").partition("включения по легенде: ")
            if rock and marker:
                rock += " + " + detail.split(" · ", 1)[0].strip()
            wells[str(row["Скважина"])].append({
                "kind": "bottom_of_well" if terminal else "contact",
                "top": row["Отметка кровли, м"],
                "bottom": row["Отметка низа вскрытого интервала, м"] if terminal else row["Подошва, м"],
                "rock": rock,
            })
    finally:
        book.close()
    return wells


def words(value):
    return " ".join(value.casefold().replace("ё", "е").split())


def base_matches(predicted, expected):
    base = words(predicted.partition("+")[0])
    # Appendix 22 gives a longer description of this base lithology.
    if base == "песчано-дресвянистые отложения с примесью щебня и мелкой слабоокатанной гальки":
        base = "песчано-дресвянистые отложения"
    return base == words(expected)


def compare(directory, reference, tolerance):
    totals = Counter()
    details = []
    books = {page: exported_layers(directory / f"p{page}.xlsx") for page in {p for p, _ in reference}}
    for (page, number), refs in reference.items():
        predicted = books[page].get(number, [])
        totals["recognized_wells"] += bool(predicted)
        pairs = {}
        for kind in ("contact", "bottom_of_well"):
            expected = [(i, float(row["lower_m"])) for i, row in enumerate(refs) if row["lower_kind"] == kind]
            observed = [row for row in predicted if row["kind"] == kind]
            matched = ordered_floor_pairs([z for _, z in expected], [r["bottom"] for r in observed], tolerance)
            totals[kind + "_matched"] += len(matched)
            totals[kind + "_expected"] += len(expected)
            totals[kind + "_unmatched_predictions"] += len(observed) - len(matched)
            pairs.update({expected[i][0]: observed[j] for i, j in matched})
        top = float(refs[0]["pdf_collar_m"])
        for i, ref in enumerate(refs):
            bottom = float(ref["lower_m"])
            midpoint = (top + bottom) / 2
            rock = next((r["rock"] for r in predicted if r["top"] is not None and r["bottom"] is not None
                         and r["top"] >= midpoint > r["bottom"]), "")
            pair = pairs.get(i, {})
            available = [r for r in predicted if r["kind"] == ref["lower_kind"] and r["bottom"] is not None]
            nearest = min(available, key=lambda r: abs(r["bottom"] - bottom), default=None)
            full = " + ".join(filter(None, (ref["base_rock"], ref["additional"])))
            full_hit = bool(pair) and words(pair["rock"]) == words(full)
            base_hit = base_matches(rock, ref["base_rock"])
            totals["full_description_and_boundary"] += full_hit
            totals["base_at_midpoint"] += base_hit
            totals["rows"] += 1
            details.append({
                "Лист": page, "Скважина": number, "Слой на фото": ref["order"], "Описание на фото": full,
                "Тип": "Забой" if ref["lower_kind"] == "bottom_of_well" else "Контакт",
                "Фото, м абс.": bottom, "Низ в допуске, м абс.": pair.get("bottom"),
                "Порода у сопоставленной границы": pair.get("rock"),
                "Ближайшая автоматическая отметка, м абс.": nearest["bottom"] if nearest else None,
                "Ближайшая минус фото, м": round(nearest["bottom"] - bottom, 4) if nearest else None,
                "Середина слоя, м абс.": round(midpoint, 4),
                "Автоматическая порода в середине": rock, "Совпала основная порода": int(base_hit),
                "Совпали отметка и полное описание": int(full_hit), "Фотография": ref["source_photo"],
            })
            top = bottom
    return dict(totals), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.25)
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("Допуск должен быть неотрицательным.")
    reference = defaultdict(list)
    with (ROOT / "validation/layers_17435_p02_p03.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            reference[int(row["page"]), row["number"]].append(row)
    summary = {"tolerance_m": args.tolerance}
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for state, folder, name in (("before", args.before, "До"), ("after", args.after, "После")):
        summary[state], details = compare(folder, reference, args.tolerance)
        all_rows.extend({"Прогон": name, **r} for r in details)
    if args.tolerance != 1.0:
        summary["at_1_m"] = {state: compare(folder, reference, 1.0)[0]
                             for state, folder in (("before", args.before), ("after", args.after))}
    with (args.output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(all_rows)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
