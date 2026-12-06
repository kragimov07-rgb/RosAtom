"""Чтение глубины, напечатанной непосредственно над полкой водного указателя."""

import cv2
import numpy as np


def _label_crop(image, leader):
    """Вернуть цветовые каналы над верхней кромкой полки, в координатах листа."""
    points = np.asarray(leader)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        return None
    left, right = sorted(round(x) for x in points[:, 0])
    y = round(float(points[:, 1].mean()))
    height, width = image.shape[:2]
    span = right - left + 1
    if span < 8 or not (0 <= left <= right < width and 0 <= y < height):
        return None
    # Цифры иногда выступают за край полки на целую её длину.
    margin = max(span, 30)
    x0 = max(0, left - margin)
    top = max(0, y - min(max(span, 32), 50))
    scan = image[top:min(height, y + 4), x0:min(width, right + margin + 1)].astype(np.int16)
    blue, green, red = cv2.split(scan)
    cyan, teal = blue - red, green - red
    ink = (cyan > 22) & (teal > 5)
    # Детектор возвращает ось полки. Отрезаем верхний ряд самой черты,
    # иначе она может склеить цифры, особенно на мелком скане.
    start = max(0, y - top - 4)
    density = ink[start:, left-x0:right-x0+1].mean(axis=1)
    shelf = np.flatnonzero(density >= .65)
    if not len(shelf):
        return None
    end = start + int(shelf[0])
    return cyan[:end], teal[:end], top, (left-x0, right-x0+1)


def read_marker_depth(image, well, marker, engine):
    """Принять десятичную подпись только при согласии двух чтений у её полки.

    Глубина относится к графическому знаку, даже если устье в старом
    проекте оказалось смещено. Геометрию проверяет детектор знака.
    """
    from section_cv import read_decimal_line

    if not marker or marker.get("kind") not in ("marker", "curve") or engine is None:
        return None
    leader = marker.get("leader_px")
    if leader is None:
        return None
    crop = _label_crop(image, leader)
    if crop is None:
        return None
    cyan, teal, top, (leader_left, leader_right) = crop
    total_depth = well.get("depth_m")
    known_depth = (isinstance(total_depth, (int, float)) and not isinstance(total_depth, bool)
                   and np.isfinite(total_depth) and total_depth >= 0)
    for threshold, trim in ((22, 0), (50, 1)):
        end = len(cyan) - trim
        if end < 5:
            continue
        mask = np.uint8((cyan[:end] > threshold) & (teal[:end] > 5)) * 255
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        digits = stats[(stats[:, 4] >= 4) & (stats[:, 3] >= 4)]
        if len(digits) < 2:
            continue
        x1, y1 = digits[:, :2].min(axis=0)
        x2, y2 = (digits[:, :2] + digits[:, 2:4]).max(axis=0)
        h, w = y2 - y1, x2 - x1
        overlap = min(x2, leader_right) - max(x1, leader_left)
        if (overlap < .25 * min(w, leader_right-leader_left)
                or x1 == 0 or x2 == mask.shape[1] or y1 == 0
                or h < 5 or not 1.2*h <= w <= 6*h or end-y2 > max(4, .45*h)):
            continue
        hard = 255 - mask[y1:y2, x1:x2]
        value = read_decimal_line(engine, hard, .55)
        if value is None or (known_depth and float(value) > total_depth):
            continue
        soft = 255 - np.clip(2 * cyan[y1:y2, x1:x2], 0, 255).astype(np.uint8)
        if read_decimal_line(engine, soft, .55) == value:
            return {"depth_m": float(value), "raw_text": value.raw,
                    "label_y": float(top + (y1+y2-1)/2),
                    "method": "Подпись у стрелки уровня воды"}
    return None
