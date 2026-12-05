"""Переобучить модель пород учебного JPG на ПРАВИЛЬНОЙ таблице и замерить точность.

Источник истины — Разрез_1_ред.xlsx (исправленная командой). Из неё берутся
верные подошвы и верные названия пород для скважин 7320, 7351, 7321.

Меряем два показателя:
  1. деление пород — совпадение найденных подошв с эталоном (±0,25 м);
  2. распознавание пород — точность имени при ЗАДАННЫХ эталонных границах
     (leave-one-well-out, чтобы не было утечки).

Итог: сохраняем новую модель в legend/sample_xlsx.npz и печатаем отчёт.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from section_export import measure_well
from section_geology import (SAMPLE_CATALOG, sample_model, sample_readings,
                             sample_neighbor_vote, predict_sample_features)
from section_source import read_sheet, source_path

CORRECT_TABLE = ROOT / "Разрез_1_ред.xlsx"
TOLERANCE_M = 0.25


def normalize_rock(name: str) -> str:
    name = " ".join(str(name).split())
    name = name.replace("слобосвязанные", "слабосвязанные")
    name = name.replace("разнозернистые, слабосвязанные", "разнозернистые слабосвязанные")
    if name:
        name = name[0].upper() + name[1:]
    return name


def parse_correct_table(path):
    """Вернуть {номер: [(подошва_абс, порода)]}, остановившись на немонотонном участке."""
    book = load_workbook(path, read_only=True, data_only=True)
    rows = {}
    try:
        for row in book.active.iter_rows(min_row=2, values_only=True):
            number = str(row[0]).strip()
            elevation = float(row[1])
            floors = []
            previous = elevation + 1
            for col in range(3, 39, 2):
                floor, rock = row[col], row[col + 1]
                if floor is None or not rock:
                    continue
                floor = float(floor)
                if floor >= previous:  # не монотонно — мусор после забоя
                    break
                floors.append((floor, normalize_rock(rock)))
                previous = floor
            rows[number] = (elevation, floors)
    finally:
        book.close()
    return rows


def learn_metric(vectors, names, wells):
    mean = vectors.mean(axis=0)
    deviation = np.maximum(vectors.std(axis=0), 0.0001)
    x = np.clip((vectors - mean) / deviation, -6, 6)
    squares = (x[:, None] - x[None, :]) ** 2
    available = wells[:, None] != wells[None, :]
    same_rock = available & (names[:, None] == names[None, :])
    informative = same_rock.any(axis=1)
    weights = np.ones(x.shape[1])

    def normalized(logits, mask):
        limited = np.where(mask, logits, -np.inf)
        exp_scores = np.exp(limited - limited.max(axis=1, keepdims=True))
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    if informative.any():
        differences = squares[informative]
        for _ in range(25):
            scores = -2 * (differences @ weights) / len(weights)
            positive = normalized(scores, same_rock[informative])
            all_neighbors = normalized(scores, available[informative])
            gradient = np.einsum("ij,ijk->k", positive - all_neighbors, differences)
            gradient *= 2 / (len(differences) * len(weights))
            weights = np.clip(weights - 0.8 * (gradient + 0.04 * (weights - 1)), 0.2, 5)
    return mean, deviation, weights


def train_models(vectors, names, numbers):
    folds = ["", *sorted(set(numbers))]
    fits = []
    for held_out in folds:
        train = numbers != held_out
        fits.append(learn_metric(vectors[train], names[train], numbers[train]))
    means, deviations, weights = map(np.stack, zip(*fits))
    return dict(version=np.int32(2), folds=np.asarray(folds), means=means, deviations=deviations,
                weights=weights, names=names, numbers=numbers, vectors=vectors)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path, help="JSON разметки учебного JPG (результат detect)")
    ap.add_argument("--save", action="store_true", help="сохранить новую модель в legend/sample_xlsx.npz")
    args = ap.parse_args()

    project = json.loads(args.project.read_text(encoding="utf-8-sig"))
    image = read_sheet(source_path(args.project, project))
    wells = {w["number"]: w for p in project["profiles"] for w in p["wells"]}
    correct = parse_correct_table(CORRECT_TABLE)

    names, numbers, readings = [], [], []
    boundary_report = []
    for number, (elevation, floors) in correct.items():
        well = wells[number]
        mouth_y, bottom_y = well["mouth_px"][1], well["bottom_px"][1]
        scale = well["depth_m"] / (bottom_y - mouth_y)

        # 1) деление пород: найденные подошвы vs эталон
        candidates = [c for c in sorted(set(well.get("contact_candidates_px", [])))
                      if mouth_y < c <= bottom_y]
        predicted_marks = [elevation - (c - mouth_y) * scale for c in candidates]
        true_marks = [f for f, _ in floors]
        matched = extra = 0
        used = set()
        for t in true_marks:
            best = min((abs(p - t), i) for i, p in enumerate(predicted_marks) if i not in used)
            if best[0] <= TOLERANCE_M:
                matched += 1
                used.add(best[1])
        extra = len(candidates) - matched
        boundary_report.append((number, matched, len(floors), extra))

        # 2) чтение признаков на ЭТАЛОННЫХ границах
        previous = mouth_y
        for floor, rock in floors:
            y = mouth_y + (elevation - floor) / scale
            y = min(float(bottom_y), max(float(mouth_y + 1), y))
            readings.append(sample_readings(image, well, previous, y, radius=2))
            previous = y
            names.append(rock)
            numbers.append(number)

    names = np.array(names)
    numbers = np.array(numbers)
    readings = np.stack(readings)

    model = train_models(readings[:, 0], names, numbers)
    model.update(version=np.int32(3), radius_px=np.zeros(len(model["folds"]), np.int16),
                 reference_readings=readings)

    # leave-one-well-out: точность имени при известных границах
    correct_name = 0
    for number in sorted(set(numbers)):
        held = numbers == number
        labels = predict_sample_features(readings[held, 0], number, model)
        correct_name += int((labels == names[held]).sum())

    print("=== Правильная таблица:", CORRECT_TABLE.name, "===")
    print(f"интервалов: {len(names)} на {len(set(numbers))} скважинах; классов пород: {len(set(names))}")
    print("\n=== 1) Деление пород (допуск ±%.2f м) ===" % TOLERANCE_M)
    total_matched = total_true = total_extra = 0
    for number, matched, true_n, extra in boundary_report:
        print(f"  {number}: {matched}/{true_n} подошв совпало, лишних {extra}")
        total_matched += matched; total_true += true_n; total_extra += extra
    print(f"  ИТОГО подошвы: {total_matched}/{total_true} = {total_matched/total_true*100:.1f}%")

    print("\n=== 2) Распознавание пород при известных границах (leave-one-well-out) ===")
    print(f"  {correct_name}/{len(names)} = {correct_name/len(names)*100:.1f}%")

    if args.save:
        np.savez_compressed(SAMPLE_CATALOG, **model)
        sample_model.cache_clear()
        print(f"\n  Модель сохранена: {SAMPLE_CATALOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
