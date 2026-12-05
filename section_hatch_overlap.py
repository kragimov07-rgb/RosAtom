"""Сравнение видимой части штриховки с растровыми образцами выбранной легенды."""

from functools import lru_cache

import cv2
import numpy as np


from section_hatch_match import HatchMatch
from section_legend_model import legend_swatches


def _ink(image):
    gray = image if image.ndim == 2 else image.max(axis=2)
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
    contrast = cv2.subtract(closed, gray)
    threshold = np.clip(np.percentile(contrast, 99.9)*.22, 8, 44)
    return np.uint8(contrast > threshold)


@lru_cache(maxsize=7)
def _patterns(key):
    names, templates = legend_swatches(key)
    if key == "appendix10":
        templates = [cv2.resize(im,(96,48),interpolation=cv2.INTER_AREA) for im in templates]
    masks = [_ink(template) for template in templates]
    original = np.vstack(masks)
    return names, original, cv2.integral(original)


def _sample_tiles(ink):
    height, width = ink.shape
    h, w = min(31,height), min(33,width)
    if min(h,w) < 3:
        return []
    _,_,stats,centers=cv2.connectedComponentsWithStats(ink)
    positions=[]
    for (x,y,cw,ch,area),center in zip(stats[1:],centers[1:]):
        if area<2 or cw>width*.8 or (ch>height*.9 and ch>35):
            continue
        px = max(0,min(width-w,round(center[0])-w//2))
        py = max(0,min(height-h,round(center[1])-h//2))
        positions.append((area,px,py))
    positions.sort()
    if len(positions)>6:
        positions=[positions[i] for i in np.linspace(0,len(positions)-1,6,dtype=int)]
    return [ink[y:y+h,x:x+w] for _,x,y in positions]


def _tile_scores(tile, patterns):
    names, original, integral = patterns
    h,w = tile.shape
    # Считаем пересечение только с соответствующим прямоугольником легенды.
    # Окна, пересекающие границу двух образцов в вертикальном стеке, исключаются.
    exact = cv2.matchTemplate(original,tile,cv2.TM_CCORR)
    area = integral[h:,w:] - integral[:-h,w:] - integral[h:,:-w] + integral[:-h,:-w]
    denominator = tile.sum()+area
    score = 2*exact / np.maximum(1, denominator)
    # При совпадении маленькой точки с частью крупного знака внешняя часть
    # за пределами окна не штрафуется, поэтому нужны разные участки одного слоя.
    row_indices = np.arange(len(names))[:,None]*48 + np.arange(49-h)
    maps = score[row_indices]
    return maps.max(axis=(1,2))


def overlap_scores(image, key):
    """Вернуть лучшие оценки согласия чёрных штрихов для каждого названия породы."""
    if not image.size:
        return {}
    source = _ink(image)
    patterns = _patterns(key)
    best = None
    for scale in (.3,.45,.65,.9,1.25,1.75):
        size = (max(1,round(source.shape[1]*scale)),max(1,round(source.shape[0]*scale)))
        resized = cv2.resize(source.astype(np.float32),size,
                             interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        ink = np.uint8(resized > min(.45,scale*.55))
        tiles = _sample_tiles(ink)
        if tiles:
            values = np.stack([_tile_scores(tile,patterns) for tile in tiles])
            combined = values.mean(axis=0)
            best = combined if best is None else np.maximum(best,combined)
    if best is None:
        return {}
    scores = {}
    for name,value in zip(patterns[0],best):
        scores[name] = max(scores.get(name,0.),float(np.clip(value,0.,1.)))
    return scores


def overlap_match(scores):
    """Средний Dice видимых окон ≥0,40 с отрывом от альтернативы ≥0,05."""
    ranked = sorted(scores.items(),key=lambda item:item[1],reverse=True)
    if not ranked:
        return HatchMatch()
    name,top = ranked[0]
    second, score = ranked[1] if len(ranked)>1 else (None,0.)
    margin = top-score
    return HatchMatch(name,top,second,score,margin,accepted=top >= .40 and margin >= .05)
