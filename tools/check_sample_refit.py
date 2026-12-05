"""Переобучение по учебному XLSX с вложенной проверкой по целым скважинам."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from check_new_wells import read_export
from section_export import TEMPLATE
from section_geology import predict_sample_features, sample_model
from sample_refit import (BLOCK_WEIGHTS, CONFIGS, MODEL_PATH, component_distances, train_forest,
    interval_vectors, name_sequence, refit_contacts, sample_refit_model, transition_scores)
from section_score import ordered_floor_pairs
from section_source import read_sheet, source_path


PROJECT = ROOT / "work/final/floors/sample.json"
OUTPUT = ROOT / "work/synthetic_rocks/sample_refit.json"


def build():
    project = json.loads(PROJECT.read_text(encoding="utf-8"))
    raster = source_path(PROJECT,project)
    image = read_sheet(raster)
    wells = {str(w["number"]):w for p in project["profiles"] for w in p["wells"]}
    automatic = read_export(PROJECT.with_suffix(".xlsx"))
    previous = sample_model()
    book = load_workbook(TEMPLATE,read_only=True,data_only=True)
    rows,vectors = [],[]
    try:
        for row in book.active.iter_rows(min_row=2,values_only=True):
            number = str(row[0])
            well = wells[number]
            floor_m,rocks = zip(*(row[i:i+2] for i in range(3,39,2) if row[i] is not None))
            detected = automatic[number]
            pairs = ordered_floor_pairs(floor_m,[layer["elevation_m"] for layer in detected],.25)
            paired = {j:rocks[i] for i,j in pairs}
            mask = previous["numbers"]==number
            assert list(previous["names"][mask]) == list(rocks)
            known_baseline = predict_sample_features(previous["reference_readings"][mask],number,previous)
            coords = [well["mouth_px"][1]+(row[1]-z)*394/50. for z in floor_m]
            for mode,floors,truth,baseline in (
                ("known",coords,rocks,known_baseline),
                ("automatic",[d["y_px"] for d in detected],[paired.get(j,"") for j in range(len(detected))],
                 [d["lithology"] for d in detected]),
            ):
                vectors.extend(interval_vectors(image,well,floors))
                rows.extend(dict(number=number,mode=mode,y=y,truth=t,baseline=b)
                            for y,t,b in zip(floors,truth,baseline,strict=True))
    finally:
        book.close()
    return image,wells,raster,rows,np.stack(vectors)


def train_and_check(output):
    image,wells,raster,rows,vectors = build()
    numbers = np.array([r["number"] for r in rows])
    labels = np.array([r["truth"] for r in rows])
    known = np.array([r["mode"]=="known" for r in rows])
    folds = ["",*sorted(wells)]
    settings, diagnostics = [],{}
    for outside in folds:
        # Имя, метка и вектор внешней скважины исключены до подбора параметров.
        eligible = numbers!=outside
        scores = np.zeros(len(CONFIGS),dtype=int)
        for validation in np.unique(numbers[eligible]):
            training = eligible & (numbers!=validation) & (labels!="")
            targets = labels[training]
            classes = np.unique(targets)
            trans = transition_scores(targets,numbers[training],known[training],classes)
            for use_known in (True,False):
                inner = (numbers==validation)&(known==use_known)
                distance = component_distances(vectors[inner],vectors[training],targets)
                for idx in range(len(CONFIGS)):
                    predicted = name_sequence(distance,targets,classes,trans,idx)
                    scores[idx] += np.count_nonzero(predicted==labels[inner])
        chosen = int(scores.argmax())
        settings.append(chosen)
        group,k,s = CONFIGS[chosen]
        diagnostics[outside] = dict(weights=BLOCK_WEIGHTS[group],neighbors=k,transition_strength=s,
                                    training_wells=sorted(set(numbers[eligible].tolist())))
    train = labels!=""
    forests = {}
    for fold in folds:
        subset = train & (numbers!=fold)
        trees,roots = train_forest(vectors[subset],labels[subset])
        forests["forest_"+fold+"_nodes"] = trees
        forests["forest_"+fold+"_roots"] = roots
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent,suffix=".npz",delete=False) as staged:
        temp = Path(staged.name)
    try:
        np.savez_compressed(temp,labels=labels[train],vectors=vectors[train],numbers=numbers[train],
                            known=known[train],folds=np.array(folds),settings=np.array(settings),**forests)
        temp.replace(MODEL_PATH)
    finally:
        temp.unlink(missing_ok=True)
    sample_refit_model.cache_clear()
    for number,well in wells.items():
        for mode in ("known","automatic"):
            group = [r for r in rows if r["number"]==number and r["mode"]==mode]
            result = refit_contacts(image,well,[r["y"] for r in group])
            forest = refit_contacts(image,well,[r["y"] for r in group],forest=True)
            for observation,contact,tree in zip(group,result,forest,strict=True):
                assert contact["y"] == observation["y"]
                observation["refit"] = contact["lithology"]
                observation["forest"] = tree["lithology"]
    def summary(subset):
        results = {}
        for mode in ("known","automatic"):
            group = [r for r in subset if r["mode"]==mode]
            counts = {method:sum(r[method]==r["truth"] for r in group)
                      for method in ("baseline","refit","forest")}
            results[mode] = dict(count=len(group),paired=sum(bool(r["truth"]) for r in group),**counts)
        return results
    sources = (raster,TEMPLATE,PROJECT,PROJECT.with_suffix(".xlsx"),MODEL_PATH,
               ROOT/"tools/sample_refit.py",Path(__file__).resolve())
    report = dict(validation="Nested leave-one-well-out within a single section, 20 configurations for sequence voting. Fixed 200-tree forest, max depth 7, min leaf split size 2 as a separate experiment. Inner score counts exact labels on known floors and matched automatic floors within 0.25 m. No held-out well labels in any choice for that well.",
                  training=dict(known_intervals=int(known.sum()),matched_automatic=int((train&~known).sum())),
                  folds=diagnostics,totals=summary(rows),by_well={n:summary([r for r in rows if r["number"]==n]) for n in wells},
                  sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},rows=rows)
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report["totals"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    cv2.setNumThreads(2)
    train_and_check(parser.parse_args().output)
