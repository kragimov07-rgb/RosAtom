"""Сверка повторяющихся элементов штриховки с печатными образцами легенды."""

from functools import lru_cache

import cv2
import numpy as np

from section_legend_model import legend_swatches


def _dash_fraction(marks):
    """Длина дефиса в долях горизонтального шага. Масштаб рисунка сокращается."""
    if len(marks) < 3:
        return None
    widths, _, xs, ys = np.asarray(marks).T
    distances = []
    for w, x, y in zip(widths, xs, ys):
        dx = xs-x
        neighbors = (dx > w) & (dx < 8*w) & (np.abs(ys-y) <= max(2, .12*w))
        if neighbors.any():
            distances.append(w / dx[neighbors].min())
    return float(np.median(distances)) if len(distances) >= 2 else None


def _straight_dash(mark):
    if mark.shape[0] <= 2:
        return True
    yy, xx = np.nonzero(mark)
    columns, index, thickness = np.unique(xx, return_inverse=True, return_counts=True)
    centers = np.bincount(index, weights=yy)/thickness
    slope, intercept = np.polyfit(columns, centers, 1)
    residual = centers - slope*columns - intercept
    spread = np.percentile(residual, 90)-np.percentile(residual, 10)
    return spread <= max(1., .8*float(np.median(thickness)))


def _pattern(image, *, require_separation=False):
    gray = image if image.ndim == 2 else image.max(axis=2)
    if not gray.size:
        return {}, None
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13,13), np.uint8))
    ink = np.uint8(contrast > np.clip(.19*np.percentile(contrast, 99.9), 9, 45))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink)
    groups = {}
    for i, ((x,y,w,h,area), (cx,cy)) in enumerate(zip(stats[1:], centers[1:]), 1):
        if (area < 2 or x == 0 or y == 0 or x+w == gray.shape[1] or y+h == gray.shape[0]
                or (w >= .8*gray.shape[1] and w > 36)):
            continue
        mark = np.uint8(labels[y:y+h, x:x+w] == i)
        if w >= 3*h and w >= 5 and _straight_dash(mark):
            kind = "горизонтальные штрихи"
        elif .5 < w/h < 1.8 and area/(w*h) >= .55:
            kind = "точки"
        elif min(w,h) >= 4:
            contours, hierarchy = cv2.findContours(mark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            hole = any(row[3] >= 0 and cv2.contourArea(c) >= .10*w*h
                       for row,c in zip(hierarchy[0],contours))
            kind = "замкнутые знаки" if hole else "открытые знаки"
            if hole and min(w,h) >= 7:
                outline = max(contours,key=cv2.contourArea)
                enclosing_area, _ = cv2.minEnclosingTriangle(outline)
                # У треугольника отношение площадей близко к единице, у
                # эллипса — около 0.60, в том числе при растяжении скана.
                if enclosing_area and cv2.contourArea(outline) >= .80*enclosing_area:
                    kind = "треугольные знаки"
        else:
            continue
        groups.setdefault(kind, []).append((w,h,cx,cy))

    counts = {}
    dashes = []
    if not groups:
        return counts, None
    centers = np.asarray([m[2:] for group in groups.values() for m in group])
    spans = np.ptp(centers, axis=0)
    axis = int(spans.argmax())
    for kind, marks in groups.items():
        # Знак должен повторяться в сопоставимых размерах. Одиночные элементы
        # цифр или обрезанные края контура не определяют состав орнамента.
        data = np.asarray(marks)
        sizes = np.maximum(1, data[:,:2])
        unique, frequency = np.unique(sizes, axis=0, return_counts=True)
        # Один пиксель дополнительной толщины обычен на полутоновом скане.
        same = np.all(np.abs(np.log((unique[:,None,:]+1)/(unique[None,:,:]+1))) <= np.log(1.6), axis=2)
        common = unique[(same @ frequency).argmax()]
        group = data[np.all(np.abs(np.log((sizes+1)/(common+1))) <= np.log(1.6), axis=1)]
        if require_separation and np.ptp(group[:,2+axis]) < max(2*common[axis], .25*spans[axis]):
            # Одна вставка в соседний слой или буква в подписи может дать
            # сразу несколько похожих компонент в одном месте.
            continue
        counts[kind] = len(group)
        if kind == "горизонтальные штрихи":
            dashes = group
    return counts, _dash_fraction(dashes)


@lru_cache(maxsize=7)
def _legend_patterns(key):
    names, images = legend_swatches(key)
    result = {}
    for name, image in zip(names, images, strict=True):
        result.setdefault(str(name), []).append(_pattern(image))
    return result


def check_texture_votes(patch, key, votes):
    """Сохранить голоса замороженной модели среди вариантов, совместимых с рисунком."""
    if not votes:
        return votes, ()
    counts, fraction = _pattern(patch, require_separation=True)
    required = {kind for kind,count in counts.items() if count >= max(2, .05*sum(counts.values()))}
    if len(required) < 2:
        return votes, ()
    catalog = _legend_patterns(key)
    compatible = {}
    for name, value in votes.items():
        for observed, spacing in catalog.get(name, []):
            if not required.issubset(observed):
                continue
            if (fraction is not None and spacing is not None
                    and abs(fraction-spacing) > .12 and max(fraction,spacing) > 1.6*min(fraction,spacing)):
                continue
            compatible[name] = value
            break
    ranked = sorted(votes,key=votes.get,reverse=True)
    winner = ranked[0]
    # При конфликте со всеми правдоподобными ответами сохраняем исходный выбор.
    # Возвращаем абсолютные доли голосов, без перенормировки после исключения.
    if winner in compatible or not compatible:
        return votes, ()
    best = max(compatible,key=compatible.get)
    # Для слабого второго кандидата нужны и повторяющиеся треугольники, и
    # дуги. Небольшие кольца на скане легко сливаются при пороговой обработке.
    triangles = "треугольные знаки"
    triangle_conflict = (triangles in required and "открытые знаки" in required and best==ranked[1]
                         and all(triangles not in observed for observed,_ in catalog.get(winner, [])))
    if compatible[best] < (.10 if triangle_conflict else .25)*votes[winner]:
        return votes, ()
    return compatible, tuple(sorted(required))
