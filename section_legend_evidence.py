"""Сверка повторяющихся элементов штриховки с печатными образцами легенды."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from section_legend_model import legend_swatches


def _compound_ornament(image):
    """Прямые/косые кресты с разрывом в центре и вертикальный S из печатного образца."""
    gray=image if image.ndim==2 else image.max(axis=2)
    contrast=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((13,13),np.uint8))
    ink=np.uint8(contrast>np.clip(.17*np.percentile(contrast,99.9),8,42))
    # Четыре раздельных конца креста объединяем лишь для нахождения рамки.
    # Есть ли разрыв внутри рамки, решаем на исходных пикселях.
    _,labels,boxes,_=cv2.connectedComponentsWithStats(cv2.dilate(ink,np.ones((5,5),np.uint8)))
    signs={}
    unrecognized=0
    for i,(l,t,w,h,area) in enumerate(boxes[1:],1):
        if w>65 or h>65 or w<6 or h<8:
            continue
        mask=(labels[t:t+h,l:l+w]==i) & (ink[t:t+h,l:l+w]>0)
        yy,xx=np.nonzero(mask)
        x,y=xx.min(),yy.min()
        width,height=np.ptp(xx)+1,np.ptp(yy)+1
        if l+x==0 or t+y==0 or l+x+width==gray.shape[1] or t+y+height==gray.shape[0]:
            continue
        mask=np.uint8(mask[y:y+height,x:x+width])
        sign=None
        if height>=7 and 3<=width<=.60*height and mask.sum() < .72*width*height:
            center=np.array([np.flatnonzero(row).mean() if row.any() else np.nan for row in mask])
            if np.isfinite(center).all():
                upper,lower=np.array_split(center,2)
                # Изгиб сначала в одну сторону и затем в другую; вертикальная
                # черта, обломок волны и дуга такой формы не имеют.
                turn=max(min(upper[0]-upper.min(), lower.max()-lower[-1], lower.max()-upper.min()),
                         min(upper.max()-upper[0], lower[-1]-lower.min(), upper.max()-lower.min()))
                if turn>=max(.85,.18*width):
                    sign="S"
        elif min(width,height)>=6 and .64<width/height<1.6:
            u=2*(xx-x)/(width-1)-1
            v=2*(yy-y)/(height-1)-1
            cross=np.minimum(abs(u),abs(v))
            diagonal=abs(abs(u)-abs(v))
            tol=max(.16,1.9/min(width,height))
            if np.mean(cross<tol)>.88 and all(np.any(group) for group in
                    ((u>.65)&(abs(v)<tol),(u<-.65)&(abs(v)<tol),(v>.65)&(abs(u)<tol),(v<-.65)&(abs(u)<tol))):
                sign="+"
            elif np.mean(diagonal<tol*1.35)>.88 and all(np.any((xx_sign*u>.6)&(yy_sign*v>.6))
                    for xx_sign,yy_sign in ((-1,-1),(-1,1),(1,-1),(1,1))):
                sign="×"
            if sign:
                # Полутон скана соединяет края разорванного креста. Сверяем
                # число отдельных плеч и яркость именно в точке пересечения.
                strength=contrast[t+y:t+y+height,l+x:l+x+width]*mask
                level=np.percentile(strength[mask>0],85)
                core=np.uint8(strength>.45*level)
                _,_,stats,_=cv2.connectedComponentsWithStats(core,connectivity=4 if sign=="+" else 8)
                pieces=sum(stats[1:,cv2.CC_STAT_AREA]>=max(2,.065*core.sum()))
                cx,cy=(float((width-1)/2),float((height-1)/2))
                if sign=="+":
                    cx=float(np.median(xx[abs(v)>.55])-x)
                    cy=float(np.median(yy[abs(u)>.55])-y)
                center=cv2.getRectSubPix(strength.astype(np.float32),(1,1),(cx,cy))[0,0]
                if pieces>=3 and center<.5*level:
                    sign+=" с разрывом"
                elif pieces!=1 or center<.60*level:
                    sign=None
        if sign:
            signs[sign]=signs.get(sign,0)+1
        elif min(width,height)>=4:
            unrecognized+=1
    return signs,unrecognized


@lru_cache(maxsize=7)
def _compound_legend(key):
    names,swatches=legend_swatches(key)
    catalog={}
    for name,swatch in zip(names,swatches):
        counts,unknown=_compound_ornament(swatch)
        if counts and not unknown:
            catalog.setdefault(frozenset(counts),set()).add(name)
    return catalog


def compound_rock(counts,key):
    """Вернуть единственный образец легенды с таким составом знаков."""
    signs=frozenset(counts)
    if not signs or signs=={"S"}:
        return None
    catalog=_compound_legend(key)
    hits=catalog.get(signs,set())
    # У S-образного знака подтверждаем сам тип сопровождающего креста:
    # мелкий разрыв в его середине часто сливается при печати.
    if "S" in signs:
        shape={s.split(" ")[0] for s in signs}
        hits=set().union(*(names for pattern,names in catalog.items() if {s.split(" ")[0] for s in pattern}==shape))
    return next(iter(hits)) if len(hits)==1 else None


def has_gravel_mixture(image):
    """Мелкие заполненные точки, треугольники и отдельные контуры гальки на одном участке."""
    gray=image if image.ndim==2 else image.max(axis=2)
    contrast=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((13,13),np.uint8))
    ink=np.uint8(contrast>np.clip(.19*np.percentile(contrast,99.9),9,45))
    _,labels,boxes,centers=cv2.connectedComponentsWithStats(ink)
    dots=[]
    triangles=[]
    pebbles=0
    for i,(l,t,w,h,area) in enumerate(boxes[1:],1):
        if (min(l,t)==0 or l+w==gray.shape[1] or t+h==gray.shape[0]
                or area<2 or not .42<w/h<2.1 or max(w,h)>50):
            continue
        mask=np.uint8(labels[t:t+h,l:l+w]==i)
        shapes,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        hole=any(row[3]>=0 and cv2.contourArea(c)>=max(1.,.04*w*h) for row,c in zip(tree[0],shapes))
        if not hole:
            if area>=.55*w*h and .5<=w/h<=1.8:
                dots.append((max(w,h),*centers[i]))
            continue
        outline=max(shapes,key=cv2.contourArea)
        box_area,_=cv2.minEnclosingTriangle(outline)
        if box_area<=0:
            continue
        compactness=cv2.contourArea(outline)/box_area
        polygon=cv2.approxPolyDP(outline,.065*cv2.arcLength(outline,True),True)
        if len(polygon)==3 and compactness>=.72:
            triangles.append(max(w,h))
        elif len(polygon)>=4 and .46<=compactness<=.77:
            pebbles+=1
    if not pebbles or not triangles or len(dots)<3:
        return False
    size,x,y=np.asarray(dots).T
    small=size<=.60*np.median(triangles)
    return bool(small.sum()>=3 and max(np.ptp(x[small]),np.ptp(y[small]))>=2*np.median(triangles))


@lru_cache(maxsize=7)
def gravel_mixture_rock(key):
    names,swatches=legend_swatches(key)
    hits={name for name,swatch in zip(names,swatches) if has_gravel_mixture(swatch)}
    return next(iter(hits)) if len(hits)==1 else None


def has_oblique_ruling(image):
    """Find three evenly spaced oblique strokes continuing through a horizontal band.

    Unlike a component counter this can see the strokes in a thin bed where
    each of them touches the upper and lower edges of the sample.
    """
    gray = image if image.ndim == 2 else image.max(axis=2)
    height, width = gray.shape
    if height < 11 or width < 28:
        return False
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    ink = np.uint8(contrast > np.clip(.20 * np.percentile(contrast, 99.8), 10, 48))
    ink = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    span = min(height, 34)
    rows = np.arange(span)
    columns = np.arange(width)
    for top in np.unique(np.linspace(0, height - span, 3, dtype=int)):
        band = ink[top:top + span]
        for slope in np.arange(.35, 1.56, .10):
            xs = columns[None, :] - np.rint(slope * (rows - (span - 1) / 2)).astype(int)[:, None]
            inside = (xs >= 0) & (xs < width)
            support = (band[rows[:, None], xs.clip(0, width - 1)] * inside).sum(axis=0)
            strong = np.r_[False, support >= .80 * span, False]
            starts = np.flatnonzero(~strong[:-1] & strong[1:])
            ends = np.flatnonzero(strong[:-1] & ~strong[1:])
            centers = (starts + ends - 1) / 2
            gaps = np.diff(centers[(ends - starts) <= 6])
            if len(gaps) >= 2 and np.any((gaps[:-1] >= 7) & (gaps[:-1] <= 65)
                    & (abs(gaps[:-1] - gaps[1:]) <= .18 * gaps[:-1])):
                return True
    return False


@lru_cache(maxsize=7)
def ruling_rock(key):
    names, swatches = legend_swatches(key)
    hits = {name for name, swatch in zip(names, swatches) if has_oblique_ruling(swatch)}
    return next(iter(hits)) if len(hits) == 1 else None


def winding_strokes(image):
    """Вертикальный S и его видимые концы. Обычная дуга внутри слоя не подходит."""
    gray = image if image.ndim == 2 else image.max(axis=2)
    strength = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    ink = np.uint8(strength > np.clip(.17 * np.percentile(strength, 99.9), 8, 42))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    found = []
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if h < 8 or not 3 <= w <= .45*h or x == 0 or x+w == gray.shape[1]:
            continue
        glyph = labels[y:y+h, x:x+w] == i
        if np.percentile(glyph.sum(axis=1), 90) > max(3, .50*w):
            continue
        weight = strength[y:y+h, x:x+w] * glyph
        center = (weight @ np.arange(w)) / np.maximum(1, weight.sum(axis=1))
        upper, lower = np.array_split(center, 2)
        amplitude = max(1.05, .25*(w-1))
        # У печатного S сначала минимум X, затем максимум, далее ход влево.
        swing = lower.max() - upper.min()
        left = center[0] - upper.min()
        right = lower.max() - center[-1]
        if swing < 1.55 or max(left, right) < amplitude:
            continue
        full = min(left, right) >= amplitude
        if full or (left >= amplitude and y+h == gray.shape[0]) or (right >= amplitude and y == 0):
            found.append((int(x + w//2), bool(full)))
    return found


@lru_cache(maxsize=7)
def winding_rock(key):
    """Название единственного образца с подтверждённым S и сопровождающим крестом."""
    names, swatches = legend_swatches(key)
    hits = set()
    for name, swatch in zip(names, swatches):
        if any(full for _, full in winding_strokes(swatch)):
            crosses, _ = _compound_ornament(swatch)
            if any(mark.startswith(("+", "×")) for mark in crosses):
                hits.add(name)
    return next(iter(hits)) if len(hits) == 1 else None


@lru_cache(maxsize=1)
def _inclusion_templates():
    # 17435.pdf, лист 1, приложение 22, «Включения в породах», знаки 1 и 2.
    path = Path(__file__).with_name("legend") / "appendix22_inclusions.png"
    atlas = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return np.vsplit(atlas, 2)


def remove_printed_inclusions(patch):
    """Маскирует только разнесённые повторения знака, совпавшего с образцом приложения 22."""
    gray = patch.max(axis=2)
    strength = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    ink = np.uint8(strength > np.clip(.18 * np.percentile(strength, 99.9), 8, 42))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink)
    templates = _inclusion_templates()
    groups = [[], []]
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if (w < 12 or h < 4 or not 1.7 < w/h < 6 or min(x, y) == 0
                or x+w == gray.shape[1] or y+h == gray.shape[0]):
            continue
        glyph = cv2.resize(strength[y:y+h, x:x+w], (32, 12), interpolation=cv2.INTER_AREA)
        scores = [float(cv2.matchTemplate(glyph, ref, cv2.TM_CCOEFF_NORMED)[0, 0]) for ref in templates]
        best = int(np.argmax(scores))
        if scores[best] >= .68 and scores[best] - scores[1-best] >= .15:
            groups[best].append(i)
    names = ("Фрагменты растительной органики, частично или полностью углефицированные", "Торфяники")
    selected, found = [], []
    for name, group in zip(names, groups):
        if len(group) >= 2 and np.ptp(centers[group, 0]) >= 2 * np.median(stats[group, cv2.CC_STAT_WIDTH]):
            selected.extend(group)
            found.append(name)
    if not selected:
        return patch, ()
    mask = cv2.dilate(np.uint8(np.isin(labels, selected)), np.ones((3, 3), np.uint8))
    return cv2.inpaint(patch, mask, 2, cv2.INPAINT_TELEA), tuple(found)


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
