"""Проверка возможного контакта пород на краю геохимической окраски."""

from collections import Counter

import cv2
import numpy as np

from section_beds import interval_ornament, traced_floors
from section_legend_evidence import _compound_ornament, _pattern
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


def _colored_crossings(image, well):
    """Короткий по высоте цветной штрих должен проходить через оба фланга оси."""
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    rows = np.arange(int(np.ceil(my)), int(np.floor(by)), dtype=int)
    if not len(rows):
        return []
    xs = np.rint(mx + (bx-mx)*(rows-my)/(by-my)).astype(int)
    dx = np.arange(7, 27)
    if xs.min()<dx[-1] or xs.max()+dx[-1]>=image.shape[1]:
        return []
    sides = [np.ptp(image[rows[:,None], xs[:,None]+sign*dx],axis=2) > 65 for sign in (-1,1)]
    hits = rows[(sides[0].mean(axis=1)>=.4) & (sides[1].mean(axis=1)>=.4)]
    return [float(np.median(group)) for group in np.split(hits, np.flatnonzero(np.diff(hits)>1)+1)
            if 0 < len(group) <= 9]


def _contact_slope(image, x, y, reach):
    """Касательная к тонкой или точечной границе. Заливка без штриха даёт ноль."""
    radius = min(reach,x,image.shape[1]-1-x)
    if radius<30:
        return None
    dx = np.r_[np.arange(-radius,-7), np.arange(8,radius+1)]
    slopes = np.arange(-.8,.81,1/radius)
    rows = np.rint(y+slopes[:,None]*dx).astype(int)
    if rows.min()<4 or rows.max()+4>=image.shape[0]:
        return None
    cols = x+dx
    top = rows.min()-4
    light = image[top:rows.max()+5,x-radius:x+radius+1].max(axis=2)
    rows -= top
    cols = cols-x+radius
    middle = np.minimum.reduce([light[rows+j,cols] for j in (-1,0,1)])
    surround = np.minimum(light[rows-4,cols],light[rows+4,cols])
    contrast = np.clip(surround.astype(int)-middle,0,100)
    stroke = np.uint8(contrast >= 16)
    # Точки пунктирной линии повторяются вдоль обеих половин касательной.
    # Один знак породы, линия ствола и гладкая кромка этого не дают.
    closed = cv2.morphologyEx(stroke,cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))
    support = np.minimum.reduce([part.mean(axis=1) for part in np.array_split(closed,4,axis=1)])
    score = np.where((support>=.78) & (stroke.mean(axis=1)>=.27),contrast.mean(axis=1),0)
    best = score.argmax()
    return float(slopes[best]) if score[best]>0 else None


def _ornament_change(image, well, y, previous, following):
    mx,my = well["mouth_px"]
    bx,by = well["bottom_px"]
    x = round(mx+(bx-mx)*(y-my)/(by-my))
    slope = _contact_slope(image,x,y,180)
    if slope is None:
        # На изгибе дальний фланг уходит от касательной к стволу.
        slope = _contact_slope(image,x,y,65)
    if slope is None:
        return False
    reach = round(np.clip(.067*image.shape[1],80,300))
    dominant = []
    compound = []
    for near,far in ((-min(45,y-previous),-2),(2,min(45,following-y))):
        flanks = []
        shapes = Counter()
        for l,r in ((max(0,x-reach),x-12),(x+18,min(image.shape[1],x+reach+1))):
            if r-l < 40:
                return False
            center = y + slope*(np.arange(l,r)-x)
            top = max(0,int(np.floor(center.min()+near)))
            bottom = min(image.shape[0],int(np.ceil(center.max()+far))+1)
            if bottom-top < 5:
                return False
            patch = image[top:bottom,l:r]
            ink = cv2.morphologyEx(patch.max(axis=2),cv2.MORPH_BLACKHAT,np.ones((13,13),np.uint8))
            offset = np.arange(top,bottom)[:,None]-center
            ink[(offset<near)|(offset>far)|(np.ptp(patch,axis=2)>45)] = 0
            marks = 255-ink
            counts,_ = _pattern(cv2.cvtColor(marks,cv2.COLOR_GRAY2BGR),require_separation=True)
            most = max(counts,key=counts.get,default=None)
            flanks.append(most if most and counts[most]>=3 else None)
            shapes.update(_compound_ornament(marks)[0])
        dominant.append(flanks[0] if flanks[0]==flanks[1] else None)
        compound.append(shapes)
    # Смежные породы иногда имеют общий крест, но только одна содержит
    # дополнительный повторяющийся знак. Один случайный символ недостаточен.
    different_marks = any(n>=2 and not compound[1-i][mark] for i,group in enumerate(compound)
                          for mark,n in group.items())
    return bool((all(dominant) and dominant[0]!=dominant[1]) or
                (all(max(group.values(),default=0)>=2 for group in compound) and different_marks))


def confirmed_color_floors(image, well, legend, floors, overlays):
    """Дополнить подошвы там, где есть цветовая кромка, печатный штрих и смена знаков."""
    known = sorted(set(floors))
    start, end = well["mouth_px"][1], well["bottom_px"][1]
    proposed = {row[side] for row in overlays if row.get("kind")=="geochemical"
                for side in ("top_y_px","bottom_y_px") if row.get(side) is not None}
    proposed.update(_colored_crossings(image,well))
    fixed = [start,*known,end]
    proposed = [y for y in proposed if start<y<end and all(abs(y-v)>4 for v in fixed)]
    if not proposed or not legend or legend+"_names" not in synthetic_model():
        return known
    printed = [y for y in traced_floors(image,well,proposed) if all(abs(y-v)>4 for v in fixed)]
    if not printed:
        return known
    bounds = sorted(set(fixed+printed))
    hosts = {}
    depth = round(np.clip(.02*image.shape[1],36,90))
    accepted = []
    for y in printed:
        i = bounds.index(y)
        if _ornament_change(image,well,y,bounds[i-1],bounds[i+1]):
            accepted.append(y)
            continue
        if not _printed_line(image,well,y):
            continue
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
