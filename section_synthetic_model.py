"""Классификатор пород по форме знаков, их ориентации и периодичности штриховки."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from section_legend_model import describe


MODEL_PATH = Path(__file__).with_name("legend") / "synthetic_texture.npz"


@lru_cache(maxsize=1)
def synthetic_model():
    with np.load(MODEL_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _unit(values):
    values = np.asarray(values, dtype=np.float32)
    return values / max(float(np.linalg.norm(values)), 1.e-6)


@lru_cache(maxsize=1)
def _frequency_bins():
    y = np.fft.fftfreq(64)[:,None]
    x = np.fft.rfftfreq(64)[None,:]
    radius = np.sqrt(x*x+y*y)
    ring = np.digitize(radius, (1/40, 1/23, 1/14, 1/8, 1/4, 1/2))
    angle = np.floor((np.arctan2(y,x) % np.pi)*8/np.pi + .5).astype(int) % 8
    valid = (radius >= 1/64) & (radius < .53)
    return valid, (ring*8+angle)[valid]


def texture_descriptor(patch, vocabulary):
    if not patch.size:
        return None
    gray = patch if patch.ndim == 2 else patch.max(axis=2)
    # Исключаем цветные линии. Белый фон неодинаков у разных сканов.
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    contrast = cv2.subtract(closed, gray)
    level = float(np.percentile(contrast, 99.8))
    mask = np.uint8(contrast > np.clip(.20*level, 10, 48))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None
    x, y, w, h, area = stats[1:].T
    height, width = mask.shape
    keep = ~(((w >= .84*width) & (w > 36)) | ((h >= .88*height) & (h > 32) & (w < 4)))
    if not keep.any():
        return None
    valid_labels = np.r_[False, keep]
    mask = np.uint8(valid_labels[labels])
    shape = describe(gray, vocabulary)
    if not shape.any():
        return None

    w, h, area = w[keep], h[keep], area[keep]
    # Размер типового знака задаёт единицу длины для спектра. Ориентация
    # сохраняется при приведении сканов с разным разрешением к общему масштабу.
    sizes = np.maximum(w,h)
    typical = max(1., float(np.median(sizes)))
    stretch = np.clip(8./typical,.16,3.5)
    scaled = cv2.resize(mask.astype(np.float32), (max(1,round(width*stretch)), max(1,round(height*stretch))),
                        interpolation=cv2.INTER_AREA if stretch < 1. else cv2.INTER_LINEAR)
    # Один и тот же знак может быть обрезан границей слоя. Соотношение сторон,
    # заполнение рамки и относительные размеры дополняют словарь форм.
    aspect = np.histogram(np.log2(w/h),(-np.inf,-3,-1.8,-1,-.4,.4,1,1.8,3,np.inf))[0]
    fill = np.histogram(area/(w*h),(0,.2,.4,.6,.8,.96,1.01))[0]
    scale_hist = np.histogram(np.log2(sizes/typical),(-np.inf,-1,-.5,0,.5,1,2,np.inf))[0]
    geometry = _unit(np.sqrt(np.r_[aspect,fill,scale_hist]/len(w)))

    dx = cv2.Sobel(scaled,cv2.CV_32F,1,0,ksize=3)
    dy = cv2.Sobel(scaled,cv2.CV_32F,0,1,ksize=3)
    magnitude, orientation = cv2.cartToPolar(dx,dy)
    directions = np.rint(orientation*(12/np.pi)).astype(np.int32) % 12
    angles = _unit(np.sqrt(np.bincount(directions.ravel(),weights=magnitude.ravel(),minlength=12)))

    # Отражение заполняет недостающую часть окна для тонкого слоя. Из спектра
    # берём энергию частот и направлений, она не зависит от фазы узора.
    sh, sw = scaled.shape
    spectrum_input = cv2.copyMakeBorder(scaled,0,max(0,64-sh),0,max(0,64-sw),cv2.BORDER_REFLECT_101)
    sh, sw = spectrum_input.shape
    positions = ((0,0),((sh-64)//2,(sw-64)//2),(sh-64,sw-64))
    windows = np.stack([spectrum_input[t:t+64,l:l+64] for t,l in dict.fromkeys(positions)])
    power = (np.abs(np.fft.rfft2(windows,axes=(-2,-1)))**2).mean(axis=0)
    valid, bins = _frequency_bins()
    spectrum = _unit(np.sqrt(np.bincount(bins,weights=power[valid],minlength=56)))
    return np.concatenate((.84*shape,.27*geometry,.26*angles,.32*spectrum)).astype(np.float32)


def feature_kernel(left, right):
    squared = (left*left).sum(axis=1)[:,None] + (right*right).sum(axis=1)[None,:] - 2*left@right.T
    return np.exp(-5.*np.maximum(squared,0))


def crop_views(patch):
    """Полное поле плюс до пяти перекрывающихся фрагментов вдоль длинной оси."""
    h,w = patch.shape[:2]
    yield patch
    if max(h,w)<58:
        return
    if w >= h:
        size = min(w,max(36,min(round(w*.70),max(64,h))))
        for x in np.unique(np.linspace(0,w-size,5,dtype=int)):
            if size < w:
                yield patch[:,x:x+size]
    else:
        size = min(h,max(36,min(round(h*.70),max(64,w))))
        for y in np.unique(np.linspace(0,h-size,5,dtype=int)):
            if size < h:
                yield patch[y:y+size]


def texture_votes(patch, key):
    """Усреднённые оценки по нескольким фрагментам. Возвращает пустой ответ для пустого поля."""
    data = synthetic_model()
    names = data[key+"_names"]
    vectors = []
    weights = []
    for index, view in enumerate(crop_views(patch)):
        vector = texture_descriptor(view, data["vocabulary"])
        if vector is not None:
            vectors.append(vector)
            weights.append(4. if index==0 else 1.)
    if not vectors:
        return {}
    raw = feature_kernel(np.stack(vectors),data[key+"_centers"]) @ data[key+"_weights"]
    votes = np.exp((raw-raw.max(axis=1,keepdims=True))/.15)
    average = np.average(votes/votes.sum(axis=1,keepdims=True),axis=0,weights=weights)
    return dict(zip(names.tolist(),average.tolist()))


def checked_texture_scores(patch, key):
    from section_legend_evidence import check_texture_votes
    votes = texture_votes(patch, key)
    scores, signs = check_texture_votes(patch, key, votes)
    first = max(votes, key=votes.get) if signs else None
    return scores, signs, (first, votes[first]) if first is not None else None


def synthetic_scores(patch, key):
    scores, _, _ = checked_texture_scores(patch, key)
    return scores


def predict_synthetic(patch, key):
    scores = synthetic_scores(patch,key)
    return max(scores,key=scores.get) if scores else None
