"""Проверка переноса голосов архивной легенды в набор названий учебной XLSX."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from check_sample_refit import PROJECT, ROOT, TEMPLATE, build
from sample_catalog import learn_metric
from section_geology import SAMPLE_CATALOG, sample_model, sample_neighbor_vote, sample_readings
from sample_transfer import (MIXING,MODEL_PATH,fuse_names,fusion_distances,legend_vector,
                                     transfer_contacts,transfer_model)
from section_synthetic_model import MODEL_PATH as TEXTURE_PATH, synthetic_model


def train():
    image,wells,raster,rows,_ = build()
    model = sample_model()
    assert "folder3/18" not in set(synthetic_model()["training_pages"])
    numbers = np.array([r["number"] for r in rows])
    labels = np.array([r["truth"] for r in rows])
    known = np.array([r["mode"]=="known" for r in rows])
    assert np.array_equal(numbers[known],model["numbers"])
    assert np.array_equal(labels[known],model["names"])
    vectors,readings = [],[]
    previous_key = None
    last = None
    for r in rows:
        well = wells[r["number"]]
        key = r["number"],r["mode"]
        start = last if previous_key==key else well["mouth_px"][1]
        previous_key,last = key,r["y"]
        vectors.append(legend_vector(image,well,start,last))
        readings.append(sample_readings(image,well,start,last,radius=2))
    vectors,readings = np.stack(vectors),np.stack(readings)
    readings[known] = model["reference_readings"]

    @lru_cache(maxsize=None)
    def metric_for(training_numbers):
        subset = np.isin(model["numbers"],training_numbers)
        return learn_metric(model["vectors"][subset],model["names"][subset],model["numbers"][subset])

    def inner_radius(training_numbers):
        # Повторить выбор чтения строки с центральным окном или окном ±2 px только внутри train.
        score = np.zeros(2,dtype=int)
        for held in training_numbers:
            eligible = tuple(n for n in training_numbers if n!=held)
            sample = np.isin(model["numbers"],eligible)
            validation = (numbers==held)&(~known)&(labels!="")
            for idx,n in enumerate((1,5)):
                guess = sample_neighbor_vote(readings[validation,:n],model["vectors"][sample],
                                             model["names"][sample],*metric_for(eligible))
                score[idx] += (guess==labels[validation]).sum()
        return 2 if score[1]>score[0] else 0

    learned,fold_results = [],{}
    for fold_idx,hold in enumerate(model["folds"].tolist()):
        eligible = tuple(n for n in sorted(wells) if n!=hold)
        wins = np.zeros(len(MIXING),dtype=int)
        for validation in eligible:
            train_numbers = tuple(n for n in eligible if n!=validation)
            train = np.isin(model["numbers"],train_numbers)
            valid = (numbers==validation)
            d = fusion_distances(readings[valid],vectors[valid],model["vectors"][train],
                                 vectors[known][train],model["numbers"][train],
                                 metric_for(train_numbers),inner_radius(train_numbers))
            for idx,weight in enumerate(MIXING):
                pred = fuse_names(d,model["names"][train],weight)
                wins[idx] += (pred==labels[valid]).sum()
        mix = MIXING[int(wins.argmax())]
        learned.append(mix)
        fold_results[hold]=dict(training_wells=eligible,mixing=mix,inner_scores=wins.tolist())
        if not hold:
            continue
        subset = numbers==hold
        train = model["numbers"]!=hold
        radius = int(model["radius_px"][fold_idx])
        metric = tuple(model[k][fold_idx] for k in ("means","deviations","weights"))
        distances = fusion_distances(readings[subset],vectors[subset],model["vectors"][train],
                                     vectors[known][train],model["numbers"][train],metric,radius)
        base = fuse_names(distances,model["names"][train],0.)
        updated = fuse_names(distances,model["names"][train],mix)
        for i,b,p in zip(np.flatnonzero(subset),base,updated):
            assert rows[i]["baseline"]==b
            rows[i]["transfer"]=str(p)
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent,suffix=".npz",delete=False) as staged:
        temp = Path(staged.name)
    try:
        np.savez_compressed(temp,legend=vectors[known],mixing=np.asarray(learned))
        temp.replace(MODEL_PATH)
    finally:
        temp.unlink(missing_ok=True)
    transfer_model.cache_clear()
    for number,well in wells.items():
        auto = [r for r in rows if r["number"]==number and r["mode"]=="automatic"]
        actual = transfer_contacts(image,well,[r["y"] for r in auto])
        assert all(r["transfer"]==c["lithology"] and r["y"]==c["y"] for r,c in zip(auto,actual,strict=True))
    def summarize(records):
        result={}
        for mode in ("known","automatic"):
            subset = [r for r in records if r["mode"]==mode]
            result[mode] = dict(proposed=len(subset),matched=sum(bool(r["truth"]) for r in subset),
                                **{k:sum(r["truth"]==r[k] for r in subset) for k in ("baseline","transfer")})
        return result
    sources = (raster,TEMPLATE,PROJECT,PROJECT.with_suffix(".xlsx"),SAMPLE_CATALOG,TEXTURE_PATH,MODEL_PATH,
               ROOT/"tools/sample_transfer.py",ROOT/"tools/check_sample_refit.py",Path(__file__).resolve())
    report = dict(validation="Nested leave-one-well-out for mixing. Outer metric and reading radii from the preexisting leakage-controlled sample model. Known training labels only for classifier. Inner validation compares exact names at both known and paired automatic floors. Weights ordered weak to strong; ties favor weak. Geometric candidates unchanged.",
                  mixing_grid=MIXING,folds=fold_results,totals=summarize(rows),
                  by_well={n:summarize([r for r in rows if r["number"]==n]) for n in wells},
                  sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},rows=rows)
    out = ROOT/"work/synthetic_rocks/sample_transfer.json"
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(report["totals"],learned)


if __name__=="__main__":
    cv2.setNumThreads(2)
    train()
