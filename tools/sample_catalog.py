"""Подготовить каталог примеров из предоставленного XLSX и измерить качество по скважинам."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from section_export import TEMPLATE, measure_well
from section_geology import SAMPLE_CATALOG, sample_features, sample_model, predict_sample_features
from section_source import read_sheet, source_path
from section_score import compare_layers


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


def build(project_file):
    project = json.loads(project_file.read_text(encoding="utf-8-sig"))
    image = read_sheet(source_path(project_file, project))
    wells = {w["number"]: w for p in project["profiles"] for w in p["wells"]}
    names, numbers, vectors = [], [], []
    book = load_workbook(TEMPLATE, read_only=True, data_only=True)
    try:
        for row in book.active.iter_rows(min_row=2,values_only=True):
            number, elevation = str(row[0]), row[1]
            well = wells[number]
            previous = well["mouth_px"][1]
            for col in range(3,39,2):
                floor, rock = row[col:col+2]
                if floor is None or not rock:
                    continue
                # Измеренная линейка этого JPG: 394 px соответствуют 50 м.
                y = well["mouth_px"][1]+(elevation-floor)*(394/50)
                descriptor = sample_features(image, well, previous, y)
                previous = y
                names.append(rock)
                numbers.append(number)
                vectors.append(descriptor)
    finally:
        book.close()
    names, numbers, vectors = np.array(names), np.array(numbers), np.stack(vectors)
    model = train_models(vectors,names,numbers)
    np.savez_compressed(SAMPLE_CATALOG, **model)
    sample_model.cache_clear()
    print(f"Обучено по {len(names)} интервалам {len(set(numbers))} скважин. Модель сохранена в {SAMPLE_CATALOG.name}.")


def evaluate(project, tolerance):
    model = sample_model()
    names, numbers, vectors = model["names"], model["numbers"], model["vectors"]
    folds = {}
    for number in np.unique(numbers):
        held_out = numbers == number
        labels = predict_sample_features(vectors[held_out], number, model)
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
    build(parser.parse_args().sample_project)
