"""Сверка отдельных знаков штриховки с образцами выбранной легенды."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HatchMatch:
    name: str | None = None
    score: float = 0.
    runner_up: str | None = None
    runner_up_score: float = 0.
    margin: float = 0.
    marks: int = 0
    accepted: bool = False
    legend_checks: tuple[str, ...] = ()
    original_vote: tuple[str, float] | None = None
    review_reason: str = ""


def _extract(image):
    """Маски, флаги обрезанных краёв и доля пикселей штрихов на разрезе."""
    if not image.size:
        return [], 0.
    gray = image if image.ndim == 2 else image.max(axis=2)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contrast = cv2.subtract(background, gray)
    ink = np.uint8(contrast > np.clip(np.percentile(contrast, 99.8)*.20, 10, 48))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = ink.shape
    marks = []
    ink_area = 0
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (w >= .85*width and w > 40) or (h >= .9*height and h > 32 and w < 4):
            continue
        edge = int(x == 0) | (int(x+w == width) << 1) | (int(y == 0) << 2) | (int(y+h == height) << 3)
        mask = np.uint8(labels[y:y+h, x:x+w] == index)
        marks.append((mask, edge))
        ink_area += int(area)
    if len(marks) > 96:
        marks = [marks[i] for i in np.linspace(0, len(marks)-1, 96, dtype=int)]
    return marks, ink_area/ink.size


def _normalized(mask):
    """Сохранить пропорции штриха и привести его габарит к 16 пикселям."""
    h, w = mask.shape
    scale = 16/max(w, h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    shape = np.zeros((18, 18), np.uint8)
    x, y = (18-rw)//2, (18-rh)//2
    scaled = cv2.resize(mask.astype(np.float32), (rw,rh), interpolation=cv2.INTER_AREA)
    shape[y:y+rh, x:x+rw] = scaled >= .22
    if not shape.any():
        shape[y:y+rh, x:x+rw] = scaled > 0
    return shape


def _cut(mask, edge, fraction):
    h, w = mask.shape
    dx, dy = round((1-fraction)*w), round((1-fraction)*h)
    dx,dy = min(dx,w-1),min(dy,h-1)
    left = dx//2 if edge & 3 == 3 else dx if edge & 1 else 0
    top = dy//2 if edge & 12 == 12 else dy if edge & 4 else 0
    right = w-(dx-left) if edge & 2 else w
    bottom = h-(dy-top) if edge & 8 else h
    cropped = mask[top:bottom,left:right]
    points = cv2.findNonZero(cropped)
    if points is None:
        return None
    x,y,w,h = cv2.boundingRect(points)
    return cropped[y:y+h,x:x+w]


class _MaskSet:
    def __init__(self, normalized):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        self.ink = np.stack(normalized).reshape(len(normalized),-1).astype(np.float32)
        self.dilated = np.stack([cv2.dilate(mask,kernel) for mask in normalized]).reshape(self.ink.shape).astype(np.float32)
        self.area = np.maximum(1, self.ink.sum(axis=1))

    def overlap(self, other):
        # Доля видимого штриха, покрытая вторым знаком, в обоих направлениях.
        # Допуск в один приведённый пиксель учитывает толщину линии на скане.
        query = cv2.gemm(self.ink,other.dilated,1,None,0,flags=cv2.GEMM_2_T)/self.area[:,None]
        atlas = cv2.gemm(self.dilated,other.ink,1,None,0,flags=cv2.GEMM_2_T)/other.area[None,:]
        tolerant = 2*query*atlas/np.maximum(query+atlas, 1.e-6)
        hits = cv2.gemm(self.ink,other.ink,1,None,0,flags=cv2.GEMM_2_T)
        exact = 2*hits/(self.area[:,None]+other.area[None,:])
        return .72*tolerant + .28*exact


def _weights(marks):
    weight = np.sqrt([mask.sum() for mask,_ in marks])
    weight = np.minimum(weight, 3*np.median(weight))
    return weight*np.array([.35 if edge else 1. for _,edge in marks])


class _Templates:
    def __init__(self, marks_by_name, densities):
        self.names = list(marks_by_name)
        self.masks = [mask for name in self.names for mask,_ in marks_by_name[name]]
        self.clipped = np.array([bool(edge) for name in self.names for _,edge in marks_by_name[name]])
        self.weights = np.concatenate([_weights(marks_by_name[name]) for name in self.names]) if self.names else []
        counts = [len(marks_by_name[name]) for name in self.names]
        self.starts = np.cumsum([0,*counts[:-1]])
        self.ends = np.cumsum(counts)
        self.density = np.array([np.median(densities[name]) for name in self.names])
        self.views = {}

    def view(self, edge):
        if edge not in self.views:
            normalized = []
            starts = []
            for mask in self.masks:
                starts.append(len(normalized))
                normalized.append(_normalized(mask))
                if edge:
                    for fraction in (.35,.60,.82):
                        cropped = _cut(mask,edge,fraction)
                        if cropped is not None:
                            normalized.append(_normalized(cropped))
            self.views[edge] = _MaskSet(normalized), np.asarray(starts)
        return self.views[edge]


def build_templates(images, names):
    """Подготовить каталог из изображений BGR (или серых) в порядке названий."""
    by_name = {}
    densities = {}
    for image, name in zip(images,names,strict=True):
        marks, density = _extract(image)
        if marks:
            by_name.setdefault(str(name),[]).extend(marks)
            densities.setdefault(str(name),[]).append(density)
    return _Templates(by_name, densities)


def match_symbols(image, templates):
    """Вернуть лидера и ближайшую альтернативу. Балл измеряет сходство, не вероятность."""
    marks, density = _extract(image)
    if not marks or not templates.names:
        return HatchMatch()
    overlaps = np.empty((len(marks), len(templates.masks)), np.float32)
    edges = np.array([edge for _,edge in marks])
    for edge in np.unique(edges):
        rows = np.flatnonzero(edges == edge)
        observed = _MaskSet([_normalized(marks[i][0]) for i in rows])
        catalog, starts = templates.view(int(edge))
        overlaps[rows] = np.maximum.reduceat(observed.overlap(catalog),starts,axis=1)

    # В прямом направлении оцениваем знаки разреза; в обратном учитываем
    # характерные элементы легенды, которых у соседней породы может не быть.
    complete = edges == 0
    overlaps[np.ix_(complete,templates.clipped)] *= .88
    strongest = np.maximum.reduceat(overlaps,templates.starts,axis=1)
    weights = _weights(marks)
    observed_score = np.average(strongest**2,axis=0,weights=weights)
    reverse = (overlaps*np.where(complete,1.,.92)[:,None]).max(axis=0)
    atlas_score = np.array([np.average(reverse[i:j]**2, weights=templates.weights[i:j])
                            for i,j in zip(templates.starts,templates.ends)])
    # Точки часто встречаются в нескольких породах. Ограничиваем их суммарный
    # вклад долей таких знаков в легенде (мягкое соответствие с равным весом полей).
    weights /= weights.sum()
    transported = []
    for i,j in zip(templates.starts,templates.ends):
        similarity = overlaps[:,i:j]
        likelihood = np.exp((similarity-1.)/.065)
        desired = templates.weights[i:j]/templates.weights[i:j].sum()
        v = np.ones(j-i)
        for _ in range(10):
            u = weights / np.maximum(likelihood @ v, 1.e-12)
            v = desired / np.maximum(u @ likelihood, 1.e-12)
        transported.append(np.sum((u[:,None]*likelihood*v[None,:])*similarity))
    scores = .45*np.sqrt(.62*observed_score + .38*atlas_score) + .55*np.asarray(transported)
    if np.count_nonzero(complete) >= 4:
        # Одинаковые отдельные точки могут образовать редкую либо густую сетку.
        difference = np.abs(np.log(density/templates.density))
        scores *= np.exp(-.10*np.minimum(difference, 1.7))
    rank = np.argsort(-scores,kind="stable")
    best = int(rank[0])
    score = float(scores[best])
    second = int(rank[1]) if len(rank)>1 else None
    alternative = float(scores[second]) if second is not None else 0.
    margin = score-alternative
    accepted = score >= .8 and margin >= .035
    return HatchMatch(templates.names[best],score,templates.names[second] if second is not None else None,
                      alternative,margin,len(marks),accepted)
