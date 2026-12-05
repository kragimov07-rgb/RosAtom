"""Самостоятельные интервалы геохимической окраски по палитре выбранного чертежа."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def color_legends():
    path = Path(__file__).with_name("legend") / "geochemical_colors.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _hex(rgb):
    return "#" + "".join(f"{int(round(c)):02X}" for c in rgb)


def _background_classes(rgb, legend):
    swatches = legend["swatches"]
    colors = np.array([s["rgb"] for s in swatches + legend["exclusions"]], np.float32)
    sample = rgb.astype(np.float32)
    # Ахроматическая заливка, бумага и масляно-серые/рудные включения тоже
    # участвуют в сравнении. Особенно похожи две голубоватые заливки прил. 30.
    neutral = ((sample - sample.mean(axis=2, keepdims=True)) ** 2).sum(axis=2)
    errors = np.stack([((sample - c) ** 2).sum(axis=2) for c in colors] + [neutral], axis=2)
    nearest = errors.argmin(axis=2)
    first_two = np.partition(errors, 1, axis=2)[:, :, :2]
    distance = np.sqrt(first_two[:, :, 0])
    margin = np.sqrt(first_two[:, :, 1]) - distance
    valid = (nearest < len(swatches)) & (distance <= 12) & (margin >= .7)
    return np.where(valid, nearest, -1), margin


def geochemical_intervals(image, well, legend_key):
    """Вернуть цветные полосы у ствола с абсолютными координатами их кровли и подошвы."""
    legend = color_legends().get(legend_key)
    if not legend or image is None or image.ndim != 3 or image.shape[2] != 3:
        return []
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    height, width = image.shape[:2]
    if not np.isfinite([mx,my,bx,by]).all() or by <= my:
        return []
    top, bottom = max(0, int(np.ceil(my))), min(height, int(np.ceil(by)))
    if bottom <= top or width < 4:
        return []

    radius = int(np.clip(round(.006 * width), 8, 30))
    inner = max(2, round(.16 * radius))
    offsets = np.arange(-radius, radius+1)
    rows = np.arange(top, bottom)
    centers = np.rint(mx + (rows-my) * (bx-mx) / (by-my)).astype(int)
    xs = centers[:,None] + offsets
    inside = (xs >= 0) & (xs < width)
    rgb = image[rows[:,None], xs.clip(0,width-1), ::-1]
    # Восстанавливаем светлый фон под тонкими тёмными штрихами. Яркий
    # белый промежуток и контрастная рудная заливка остаются самостоятельными.
    field = cv2.morphologyEx(rgb,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    classes, margin = _background_classes(field, legend)
    visible = inside & (rgb.min(axis=2) >= 145)
    sides = [visible & (offsets <= -inner), visible & (offsets >= inner)]
    possible = [s.sum(axis=1) for s in sides]
    min_side = max(3, (radius-inner+1)//4)
    near_radius = max(5,round(.44*radius))
    near = [visible & (d*offsets >= 2) & (d*offsets <= near_radius) for d in (-1,1)]
    outer = [visible & (d*offsets > near_radius) for d in (-1,1)]
    swatches = legend["swatches"]
    scores = np.zeros((len(rows), len(swatches)), dtype=np.float32)
    narrow_scores = np.zeros_like(scores)
    bilateral = np.zeros_like(scores)
    for k in range(len(swatches)):
        # Штрихи контура, подписи уровня воды и каротаж не образуют заливку.
        mask = np.uint8((classes == k) & inside)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        left, right = [(mask * s).sum(axis=1) / np.maximum(1, count)
                       for s, count in zip(sides, possible)]
        weaker = np.minimum(left,right)
        enough = (possible[0] >= min_side) & (possible[1] >= min_side)
        strength = (left + right) / 2
        scores[:,k] = np.where(enough & (weaker >= .19) & (strength >= .53), strength, 0)
        bilateral[:,k] = weaker
        # Возле наклонного борта узкий пояс окрашен у самой оси. Дальнее
        # продолжение хотя бы с одной стороны отличает его от цвета ствола.
        close = [(mask*s).sum(axis=1) / np.maximum(1,s.sum(axis=1)) for s in near]
        far = [(mask*s).sum(axis=1) / np.maximum(1,s.sum(axis=1)) for s in outer]
        supported = (np.minimum(near[0].sum(axis=1),near[1].sum(axis=1)) >= max(3,near_radius//3))
        reaches_outside = np.maximum(far[0],far[1]) >= .27
        score = (close[0] + close[1])/2
        narrow_scores[:,k] = np.where(supported & reaches_outside &
                                      (np.minimum(close[0],close[1]) >= .30) & (score >= .58),score,0)
    best = scores.argmax(axis=1)
    state = np.where(scores.max(axis=1) > 0, best, -1)
    narrow = narrow_scores.argmax(axis=1)
    peak = narrow_scores.max(axis=1)
    fallback = (peak > 0) & ((state < 0) | ((peak >= .82) & (state != narrow)))
    state[fallback] = narrow[fallback]
    minimum_run = max(3, round(.0008 * width))
    breaks = np.r_[0, np.flatnonzero(np.diff(state))+1, len(state)]
    for start, end in zip(breaks, breaks[1:]):
        if end-start < minimum_run:
            state[start:end] = -1
    # Короткий чёрный штрих поперёк окрашенного тела не делит его надвое.
    # Видимую белую прослойку сохраняем даже при одинаковом цвете над и под ней.
    paper = np.min(rgb,axis=2) >= 251
    white_fraction = (paper & inside).sum(axis=1) / np.maximum(1, inside.sum(axis=1))
    breaks = np.r_[0, np.flatnonzero(np.diff(state))+1, len(state)]
    for start, end in zip(breaks, breaks[1:]):
        if (state[start] == -1 and start > 0 and end < len(state) and end-start <= max(2,round(width*.0015))
                and state[start-1] == state[end] and max(white_fraction[start:end]) < .4):
            local = classes[start:end][inside[start:end]]
            if len(local) and np.mean((local >= 0) & (local != state[end])) < .30:
                state[start:end] = state[end]
    breaks = np.r_[0, np.flatnonzero(np.diff(state))+1, len(state)]
    out = []
    for start, end in zip(breaks, breaks[1:]):
        k = state[start]
        if k < 0 or end-start < minimum_run:
            continue
        retained = (classes[start:end] == k) & (sides[0] | sides[1])[start:end]
        pixels = field[start:end][retained]
        if not len(pixels):
            continue
        observed = np.median(pixels, axis=0)
        review = (bool(fallback[start:end].any()) or float(np.median(bilateral[start:end,k])) < .55
                  or float(np.median(margin[start:end][retained])) < 4
                  or float(np.linalg.norm(observed-swatches[k]["rgb"])) > 6)
        record = {
            "kind":"geochemical", "name":swatches[k]["name"],
            "top_y_px":float(max(0,my) if start==0 else top+start-.5),
            "bottom_y_px":float(min(height,by) if end==len(state) else top+end-.5),
            "color_hex":_hex(observed), "legend_color_hex":_hex(swatches[k]["rgb"]),
            "source":f"{legend['heading']} · {legend['archive']}, стр. {legend['page']} · "
                     f"приложение {legend_key.removeprefix('appendix')} · заливка по обе стороны ствола",
            "review":bool(review),
        }
        if fallback[start:end].any():
            record["review_reason"] = "У ствола видна узкая окрашенная полоса. Её границы требуют сверки."
        out.append(record)
    return out
