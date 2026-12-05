"""Проверка возможного контакта пород на краю геохимической окраски."""

import numpy as np

from section_beds import interval_ornament, traced_floors
from section_legend_evidence import _pattern
from section_synthetic_model import checked_texture_scores, synthetic_model
from section_tectonics import clean_tectonic_patch


def _printed_line(image, well, y):
    """Штрих у ствола должен быть темнее обоих граничащих фонов."""
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    x = round(mx+(bx-mx)*(y-my)/(by-my))
    radius = min(40, x, image.shape[1]-1-x)
    if radius < 20:
        return False
    dx = np.r_[np.arange(-radius,-6),np.arange(7,radius+1)]
    # Трассировка уже определила высоту на стволе. Ищем одну касательную,
    # подтверждённую с обеих сторон, допускаем погрешность в пиксель.
    slopes = np.arange(-.85,.86,1/radius)
    rows = np.rint(y+slopes[:,None]*dx).astype(int)
    if rows.min()<4 or rows.max()+4>=image.shape[0]:
        return False
    local = image[max(0,rows.min()-4):rows.max()+5,x-radius:x+radius+1].max(axis=2)
    rows -= rows.min()-4
    cols = radius+dx
    center = np.minimum.reduce([local[rows+offset,cols] for offset in (-1,0,1)])
    flank = np.minimum(local[rows-4,cols],local[rows+4,cols])
    darker = flank.astype(int)-center >= 14
    left, right = np.split(darker,2,axis=1)
    return bool(np.any((left.mean(axis=1)>=.65) & (right.mean(axis=1)>=.65)))


def _repeated_host(image, well, start, end, legend, overlays):
    patch, box = interval_ornament(image,well,start,end)
    patch, box = clean_tectonic_patch(patch,box,overlays,return_box=True)
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    x = round(mx+(bx-mx)*((start+end)/2-my)/(by-my))-box[0]
    reach = round(np.clip(.04*image.shape[1],50,180))
    patch = patch[:,max(0,x-reach):max(0,x+reach+1)]
    axis = 1 if patch.shape[1]>=patch.shape[0] else 0
    if min(patch.shape[:2])<5 or patch.shape[axis]<24:
        return None
    names = []
    for view in np.array_split(patch,2,axis=axis):
        counts, _ = _pattern(view,require_separation=True)
        if max(counts.values(),default=0)<2:
            return None
        scores, _, _ = checked_texture_scores(view,legend)
        ranking = sorted(scores,key=scores.get,reverse=True)
        if len(ranking)<2 or scores[ranking[0]]<.45 or scores[ranking[0]]-scores[ranking[1]]<.20:
            return None
        names.append(ranking[0])
    if names[0]!=names[1]:
        return None
    counts, _ = _pattern(patch,require_separation=True)
    return names[0], {kind for kind,count in counts.items() if count>=max(2,.05*sum(counts.values()))}


def confirmed_color_floors(image, well, legend, floors, overlays):
    """Дополнить подошвы там, где есть цветовая кромка, печатный штрих и смена знаков."""
    known = sorted(set(floors))
    start, end = well["mouth_px"][1], well["bottom_px"][1]
    proposed = {row[side] for row in overlays if row.get("kind")=="geochemical"
                for side in ("top_y_px","bottom_y_px") if row.get(side) is not None}
    fixed = [start,*known,end]
    proposed = [y for y in proposed if start<y<end and all(abs(y-v)>4 for v in fixed)]
    if not proposed or not legend or legend+"_names" not in synthetic_model():
        return known
    printed = [y for y in traced_floors(image,well,proposed)
               if all(abs(y-v)>4 for v in fixed) and _printed_line(image,well,y)]
    if not printed:
        return known
    bounds = sorted(set(fixed+printed))
    hosts = {}
    depth = round(np.clip(.02*image.shape[1],36,90))
    accepted = []
    for y in printed:
        i = bounds.index(y)
        # Отдалённая часть мощного интервала может содержать другой, ещё
        # не найденный контакт. Проверяем рисунок вблизи цветовой границы.
        upper = max(bounds[i-1],y-depth), y
        lower = y, min(bounds[i+1],y+depth)
        for side in (upper,lower):
            if side not in hosts:
                hosts[side] = _repeated_host(image,well,*side,legend,overlays)
        above, below = hosts[upper], hosts[lower]
        if above and below and above[0]!=below[0] and above[1] and below[1] and above[1]!=below[1]:
            accepted.append(y)
    return sorted(known+accepted)
