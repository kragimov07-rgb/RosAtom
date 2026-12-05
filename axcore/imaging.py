"""Примитивы работы с изображениями: чернильная маска, отрезки, проекции.

Ключевая идея: на геологических разрезах «структурные» линии и текст — чёрные,
а каротажные кривые и заливки — цветные. Поэтому рабочая маска — не «тёмное»,
а «тёмное и серое» (низкая насыщенность). Это убирает красные и зелёные кривые
из всех геометрических измерений.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def to_array(img: Image.Image) -> np.ndarray:
    """PIL -> RGB int16 массив (H, W, 3)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img).astype(np.int16)


def luma(a: np.ndarray) -> np.ndarray:
    """Яркость 0..255 (int32, без переполнения)."""
    b = a.astype(np.int32, copy=False)
    return (b[:, :, 0] * 299 + b[:, :, 1] * 587 + b[:, :, 2] * 114) // 1000


def ink_mask(img: Image.Image, dark: int = 150, sat: int = 55) -> np.ndarray:
    """Маска «чёрных чернил»: темно и малонасыщенно.

    dark — порог яркости; sat — максимальный разброс каналов (max-min).
    Цветные каротажные кривые и заливки в маску не попадают.
    """
    a = to_array(img)
    y = luma(a)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    return (y < dark) & ((mx - mn) < sat)


def colored_mask(img: Image.Image, sat: int = 60, min_lum: int = 40) -> np.ndarray:
    """Маска цветных чернил (каротаж, рудные контуры)."""
    a = to_array(img)
    y = luma(a)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    return ((mx - mn) >= sat) & (y < 250) & (y > min_lum)


def runs_with_gaps(flags: np.ndarray, max_gap: int = 6) -> list[tuple[int, int]]:
    """Непрерывные отрезки True, допускающие разрывы длиной <= max_gap.

    Возвращает список (start, end) включительно.
    """
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    out: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev <= max_gap + 1:
            prev = i
        else:
            out.append((start, prev))
            start = prev = i
    out.append((start, prev))
    return out


def longest_run(flags: np.ndarray, max_gap: int = 6) -> tuple[int, int, int]:
    """Самый длинный отрезок: (length, start, end). Пусто -> (0, -1, -1)."""
    best = (0, -1, -1)
    for s, e in runs_with_gaps(flags, max_gap):
        if e - s > best[0]:
            best = (e - s, s, e)
    return best


def band(mask: np.ndarray, y0_frac: float, y1_frac: float) -> np.ndarray:
    """Полоса по вертикали (доли высоты)."""
    h = mask.shape[0]
    return mask[int(y0_frac * h): int(y1_frac * h), :]


def cluster_indices(values: np.ndarray, max_dist: int = 4) -> list[list[int]]:
    """Группировка близких индексов/координат."""
    if len(values) == 0:
        return []
    groups = [[int(values[0])]]
    for v in values[1:]:
        if int(v) - groups[-1][-1] <= max_dist:
            groups[-1].append(int(v))
        else:
            groups.append([int(v)])
    return groups
