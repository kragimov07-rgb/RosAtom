"""Воспроизвести отозванный эксперимент с ошибочными ответами организаторов."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from section_export import TEMPLATE, measure_well
from section_geology import SAMPLE_CATALOG, sample_model, sample_readings, sample_neighbor_vote, predict_sample_features
from section_source import read_sheet, source_path
from section_score import compare_layers, ordered_floor_pairs


def learn_metric(vectors, names, wells):
    """Обучить веса признаков, повышая вероятность соседей той же породы на других скважинах."""
    mean = vectors.mean(axis=0)
    deviation = np.maximum(vectors.std(axis=0), .0001)
    x = np.clip((vectors-mean)/deviation, -6, 6)
    squares = (x[:,None]-x[None,:])**2
    available = wells[:,None] != wells[None,:]
    same_rock = available & (names[:,None] == names[None,:])
    informative = same_rock.any(axis=1)
    weights = np.ones(x.shape[1])

    def normalized(logits, mask):
        limited = np.where(mask, logits, -np.inf)
        exp_scores = np.exp(limited-limited.max(axis=1, keepdims=True))
        return exp_scores/exp_scores.sum(axis=1, keepdims=True)

    if informative.any():
        differences = squares[informative]
        for _ in range(25):
            scores = -2 * (differences @ weights) / len(weights)
            positive = normalized(scores, same_rock[informative])
            all_neighbors = normalized(scores, available[informative])
            gradient = np.einsum("ij,ijk->k", positive-all_neighbors, differences)
            gradient *= 2/(len(differences)*len(weights))
            weights = np.clip(weights - .8*(gradient+.04*(weights-1)), .2, 5)
    return mean, deviation, weights


def train_models(vectors, names, numbers):
    if len(set(numbers)) < 2:
        raise ValueError("Нужны интервалы как минимум двух скважин.")
    folds = ["", *sorted(set(numbers))]
    fits = []
    for held_out in folds:
        train = numbers != held_out
        fits.append(learn_metric(vectors[train], names[train], numbers[train]))
    means, deviations, weights = map(np.stack, zip(*fits))
    return dict(version=np.int32(2), folds=np.asarray(folds), means=means, deviations=deviations,
                weights=weights, names=names, numbers=numbers, vectors=vectors)


def fit_reading_radii(model, observed, labels, well_numbers):
    """Выбрать чтение центра или полосы ±2 px на других размеченных скважинах."""
    radii = []
    for held_out in model["folds"]:
        wins = np.zeros(2, dtype=int)
        eligible = model["numbers"] != held_out
        for validation_well in np.unique(well_numbers[well_numbers != held_out]):
            training = eligible & (model["numbers"] != validation_well)
            valid = well_numbers == validation_well
            if not training.any():
                continue
            samples = model["vectors"][training]
            names = model["names"][training]
            metric = learn_metric(samples, names, model["numbers"][training])
            for index, count in enumerate((1, 5)):
                guess = sample_neighbor_vote(observed[valid, :count], samples, names, *metric)
                wins[index] += (guess == labels[valid]).sum()
        radii.append(2 if wins[1] > wins[0] else 0)
    return np.array(radii, dtype=np.int16)


def build(project_file):
    project = json.loads(project_file.read_text(encoding="utf-8-sig"))
    image = read_sheet(source_path(project_file, project))
    wells = {w["number"]: w for p in project["profiles"] for w in p["wells"]}
    names, numbers, readings = [], [], []
    detected_readings, detected_labels, detected_numbers = [], [], []
    book = load_workbook(TEMPLATE, read_only=True, data_only=True)
    try:
        for row in book.active.iter_rows(min_row=2,values_only=True):
            number, elevation = str(row[0]), row[1]
            well = wells[number]
            previous = well["mouth_px"][1]
            floors, rocks = [], []
            for col in range(3,39,2):
                floor, rock = row[col:col+2]
                if floor is None or not rock:
                    continue
                # Измеренная линейка этого JPG: 394 px соответствуют 50 м.
                y = well["mouth_px"][1]+(elevation-floor)*(394/50)
                readings.append(sample_readings(image, well, previous, y, radius=2))
                previous = y
                names.append(rock)
                numbers.append(number)
                floors.append(floor)
                rocks.append(rock)
            top = well["mouth_px"][1]
            bottom = well["bottom_px"][1]
            candidates = sorted({y for y in well.get("contact_candidates_px", []) if top < y <= bottom})
            candidate_well = well | {"contacts": [{"y": y} for y in candidates]}
            heights = [layer[0] for layer in measure_well(candidate_well, None)[-1]]
            for i, j in ordered_floor_pairs(floors, heights, .25):
                start = top if j == 0 else candidates[j-1]
                detected_readings.append(sample_readings(image, well, start, candidates[j], radius=2))
                detected_labels.append(rocks[i])
                detected_numbers.append(number)
    finally:
        book.close()
    names, numbers, readings = np.array(names), np.array(numbers), np.stack(readings)
    model = train_models(readings[:, 0], names, numbers)
    radii = fit_reading_radii(model, np.asarray(detected_readings), np.asarray(detected_labels),
                              np.asarray(detected_numbers))
    model.update(version=np.int32(3), radius_px=radii, reference_readings=readings)
    np.savez_compressed(SAMPLE_CATALOG, **model)
    sample_model.cache_clear()
    print(f"Обучено по {len(names)} интервалам {len(set(numbers))} скважин. Модель сохранена в {SAMPLE_CATALOG.name}.")


def evaluate(project, tolerance):
    model = sample_model()
    names, numbers, vectors = model["names"], model["numbers"], model["vectors"]
    folds = {}
    for number in np.unique(numbers):
        held_out = numbers == number
        held_readings = model.get("reference_readings", vectors)[held_out]
        labels = predict_sample_features(held_readings, number, model)
        folds[str(number)] = {"intervals":int(held_out.sum()), "correct":int((labels==names[held_out]).sum())}
    correct = sum(row["correct"] for row in folds.values())
    found = {str(w["number"]):measure_well(w,p.get("vertical_m_per_px"))[-1] for p in project["profiles"] for w in p["wells"]}
    book = load_workbook(TEMPLATE,read_only=True,data_only=True)
    matched = matched_class = extra = reference_count = 0
    try:
        for row in book.active.iter_rows(min_row=2,values_only=True):
            reference = [row[i:i+2] for i in range(3,39,2) if row[i] is not None]
            reference_count += len(reference)
            a,b,c = compare_layers(reference,found.pop(str(row[0]),[]),tolerance)
            matched += a
            matched_class += b
            extra += c
    finally:
        book.close()
    extra += sum(map(len,found.values()))
    return {"reference_intervals":reference_count,"rock_names":len(set(names)),"reference_wells":len(set(numbers)),
            "correct_with_known_boundaries":correct,"by_held_out_well":folds,"tolerance_m":tolerance,"matched_boundaries":matched,
            "correct_boundary_and_rock":matched_class,"extra_boundaries":extra}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_project", type=Path)
    parser.add_argument("--historical", action="store_true", help="Воспроизвести архивный результат по ошибочной таблице")
    args = parser.parse_args()
    if not args.historical:
        parser.exit(2, "Ответы в Разрез_1.xlsx отозваны. Текущую модель обучает tools/train_synthetic_model.py.\n")
    build(args.sample_project)
