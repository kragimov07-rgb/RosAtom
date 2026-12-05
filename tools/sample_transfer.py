"""Оценка сходства слоёв учебного JPG по каротажу и голосам легенды 23."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from section_geology import sample_fold, sample_model, sample_readings
from section_legend_model import layer_patch
from section_synthetic_model import synthetic_model, synthetic_scores


MODEL_PATH = Path(__file__).resolve().parents[1] / "work/synthetic_rocks/sample_transfer.npz"
MIXING = (0., .1, .25, .5, .75, 1.)


def legend_vector(image,well,start,end):
    names = synthetic_model()["appendix23_names"]
    scores = synthetic_scores(layer_patch(image,well,start,end),"appendix23")
    return np.sqrt([scores.get(name,0.) for name in names])


def base_distance(readings, samples, metric, radius):
    mean,dev,weights = metric
    train = np.clip((samples-mean)/dev,-6,6)
    queries = np.clip((readings[:,:1+2*radius]-mean)/dev,-6,6)
    distances = np.zeros((len(readings),len(samples)))
    for query in queries.transpose(1,0,2):
        distances += np.square(query[:,None]-train) @ weights
    return distances/(queries.shape[1]*weights.sum())


def fusion_distances(readings, vectors, samples, legend_samples, numbers, metric, radius):
    base = base_distance(readings,samples,metric,radius)
    metric_training = base_distance(samples[:,None],samples,metric,0)
    training_pairs = numbers[:,None]!=numbers
    scale = np.median(metric_training[training_pairs])
    # Квадрат расстояния Хеллингера для квадратных корней из голосов по 30 образцам.
    secondary = np.clip(1.-vectors @ legend_samples.T,0.,1.)
    train_ink = legend_samples.any(axis=1)
    measured = training_pairs & train_ink[:,None] & train_ink
    if not measured.any():
        return base,base
    legend_scale = np.median((1.-legend_samples @ legend_samples.T)[measured])
    secondary *= scale/max(legend_scale,.001)
    usable = vectors.any(axis=1)[:,None] & train_ink
    return base,np.where(usable,secondary,base)


def fuse_names(distances,labels,weight):
    base,secondary = distances
    distance = (1-weight)*base + weight*secondary
    best = np.argsort(distance,axis=1,kind="stable")[:,:7]
    votes = 1/(.1+np.take_along_axis(distance,best,axis=1))
    classes = np.unique(labels)
    scores = (votes[:,:,None]*(labels[best,None]==classes)).sum(axis=1)
    return classes[scores.argmax(axis=1)]


@lru_cache(maxsize=1)
def transfer_model():
    with np.load(MODEL_PATH,allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}


def transfer_contacts(image,well,floors,profile_scale=None):
    number = str(well["number"])
    top,bottom = well["mouth_px"][1],well["bottom_px"][1]
    floors = sorted({y for y in floors if top < y <= bottom})
    if not floors:
        return []
    model = sample_model()
    extra = transfer_model()
    fold = sample_fold(number,model)
    radius = int(model["radius_px"][fold])
    mix = extra["mixing"][fold]
    starts = [top,*floors[:-1]]
    readings = np.stack([sample_readings(image,well,a,b,profile_scale,radius) for a,b in zip(starts,floors)])
    train = model["numbers"]!=number
    metric = [model[k][fold] for k in ("means","deviations","weights")]
    vectors = np.stack([legend_vector(image,well,a,b) for a,b in zip(starts,floors)]) if mix else None
    if mix:
        distances = fusion_distances(readings,vectors,model["vectors"][train],extra["legend"][train],
                                     model["numbers"][train],metric,radius)
    else:
        base = base_distance(readings,model["vectors"][train],metric,radius)
        distances = (base,base)
    names = fuse_names(distances,model["names"][train],mix)
    return [dict(y=y,lithology=str(name),source="Модель учебного разреза · каротаж и синтетическая легенда")
            for y,name in zip(floors,names)]
