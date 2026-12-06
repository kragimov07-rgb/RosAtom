"""Пересечения цветных рудных тел со стволом в приложениях 10 и 23."""

import cv2
import numpy as np

from section_calibration import vertical_scale


def _filled_at_axis(solid, first, last, axis, reach):
    """Между двумя обводками должна прослеживаться сплошная полоса у ствола."""
    for flank in (solid[first:last, axis:axis+reach+1],
                  solid[first:last, axis-reach:axis+1][:, ::-1]):
        columns = np.flatnonzero(flank.mean(axis=0) >= .9)
        for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1)+1):
            if (len(run) >= max(4, round(reach*.23)) and run[0] <= max(3, reach*.28)
                    and np.all(flank[:, run].mean(axis=1) >= .5)):
                return True
    return False


def _stroke_center(rows, band, weights):
    support = weights[band]
    return float(np.average(rows[band], weights=support)) if support.any() else float(np.median(rows[band]))


def _enclosed_pixels(ink):
    """Замкнутая обводка иногда полая; фон, выходящий из полосы, остаётся внешним."""
    closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    exterior = np.pad(closed, 1)
    cv2.floodFill(exterior, None, (0, 0), 2)
    return exterior[1:-1, 1:-1] == 0


def _tinted_interior(strength, roof, floor, axis, reach, threshold):
    """Проверить слабую заливку между обводками и смену оттенка за обеими границами."""
    middle = strength[roof[-1]+1:floor[0]]
    above = strength[max(0, roof[0]-7):max(0, roof[0]-2)]
    below = strength[floor[-1]+3:floor[-1]+8]
    if not len(above) or not len(below):
        return False
    for flank in (slice(axis-reach,axis-2), slice(axis+3,axis+reach+1)):
        shades = np.median(middle[:, flank], axis=1)
        outside = max(np.median(above[:, flank]), np.median(below[:, flank]))
        if np.min(shades) < max(.45*threshold, outside+10):
            return False
    return True


def color_crossings(image, well):
    """Геометрия красных и зелёных пересечений. Смысл цвета задаёт легенда."""
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    height, width = image.shape[:2]
    if bottom <= top:
        return []
    rows = np.arange(max(0, int(np.ceil(top))), min(height, int(bottom)+1))
    if not len(rows):
        return []
    radius = 65
    reach = min(radius, max(10, round(width*.005)))
    axis = np.rint(x1+(x2-x1)*(rows-top)/(bottom-top)).astype(int)
    columns = axis[:, None] + np.arange(-radius, radius+1)
    strip = image[rows[:, None], np.clip(columns, 0, width-1)].astype(np.int16)
    valid = (columns >= 0) & (columns < width)
    blue, green, red = strip.transpose(2, 0, 1)
    intervals = []
    for color, strength, threshold in (("red", np.minimum(red-green, red-blue), 30),
                                       ("green", np.minimum(green-red-5, green-blue), 20)):
        ink = valid & (strength > threshold)
        solid = valid & (strength > 55)
        # Штрихи контура должны продолжаться по обе стороны оси. Одинокая
        # кривая каротажа с одной стороны скважины пересечения тела не даёт.
        crossing = (ink[:, :radius-2].sum(axis=1) >= 5) & (ink[:, radius+3:].sum(axis=1) >= 5)
        crossing &= ink[:, radius-reach:radius].any(axis=1) & ink[:, radius+1:radius+reach+1].any(axis=1)
        edge_weight = np.minimum(solid[:, radius-reach:radius-2].sum(axis=1),
                                 solid[:, radius+3:radius+reach+1].sum(axis=1))
        hits = np.flatnonzero(crossing)
        bands = np.split(hits, np.flatnonzero(np.diff(hits) > 2)+1)
        enclosed = None
        spans = []
        for band in bands:
            if not len(band):
                continue
            if spans:
                first, last = spans[-1][-1][-1]+1, band[0]
                if enclosed is None:
                    enclosed = _enclosed_pixels(ink)
                gap = enclosed[first:last, radius-2:radius+3]
                if (_filled_at_axis(solid, first, last, radius, reach) or np.all(gap.any(axis=1))
                        or _tinted_interior(strength, spans[-1][-1], band, radius, reach, threshold)):
                    spans[-1].append(band)
                    continue
            spans.append([band])
        for edges in spans:
            if len(edges) == 1:
                if len(edges[0]) < 3:
                    continue
                y1, y2 = rows[edges[0][0]], rows[edges[0][-1]]
            else:
                # У полой обводки пересечение относится к середине каждой
                # линии. Чтобы получить один интервал, берём кровлю и подошву.
                y1 = _stroke_center(rows, edges[0], edge_weight)
                y2 = _stroke_center(rows, edges[-1], edge_weight)
            interval = dict(color=color, y1=float(y1), y2=float(y2))
            if len(edges) > 1:
                interval["contour_support"] = "Обводки соединены заливкой у ствола или замкнутым контуром"
            intervals.append(interval)
    return sorted(intervals, key=lambda row: row["y1"])


def measured_crossing(crossing, top, scale, legend):
    y1, y2 = crossing["y1"], crossing["y2"]
    row = dict(top_depth_m=round((y1-top)*scale, 3), bottom_depth_m=round((y2-top)*scale, 3),
               contour_top_y_px=round(y1, 2), contour_bottom_y_px=round(y2, 2), depth_reference="vertical")
    if "contour_support" in crossing:
        row["contour_support"] = crossing["contour_support"]
    if legend in ("appendix10", "appendix23"):
        row.update(category=">=0.01" if crossing["color"] == "red" else "<0.01",
                   source="Цветной контур, приложение "+legend.removeprefix("appendix"))
    else:
        row.update(category=None, source="Цветной контур у ствола; категория требует сверки")
    return row


def ore_contours(image, well, profile_scale=None, legend="appendix10"):
    """Вернуть по одному пересечению тела, сохраняя глубины и пиксели его границ."""
    scale = vertical_scale(well, profile_scale)
    if legend not in ("appendix10", "appendix23") or scale is None or scale <= 0:
        return []
    return [measured_crossing(c, well["mouth_px"][1], scale, legend) for c in color_crossings(image, well)]
