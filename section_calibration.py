"""Подстановка вертикального масштаба по согласованным стволам того же профиля."""

import math
import re
from collections import Counter

import cv2
import numpy as np


SOURCE = "По глубинам соседних скважин одного профиля"
HORIZON_SOURCE = "По отметке устья и подписанной горизонтали"
ELEVATION_TOLERANCE_M = 0.25


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _geometry(well):
    mouth = well.get("mouth_px")
    bottom = well.get("bottom_px")
    if not all(isinstance(point, (list, tuple)) and len(point) == 2 for point in (mouth, bottom)):
        return None
    if not all(_finite(value) for value in (*mouth, *bottom)):
        return None
    height = bottom[1] - mouth[1]
    return (height, abs(bottom[0] - mouth[0])) if height > 0 else None


def own_vertical_scale(well):
    geometry = _geometry(well)
    depth = well.get("depth_m")
    if geometry and _finite(depth) and depth > 0 and geometry[1] <= geometry[0] * 0.1:
        return depth / geometry[0]
    return None


def vertical_scale(well, profile_scale=None):
    """Вертикальные метры на пиксель. Масштаб, явно заданный геологом, имеет приоритет."""
    if profile_scale is not None:
        return profile_scale
    own = own_vertical_scale(well)
    if own is not None:
        return own
    return (well.get("scale_calibration") or {}).get("m_per_px")


def _from_neighbors(wells):
    references = []
    numbers = Counter(str(well.get("number") or "").strip() for well in wells)
    for well in wells:
        well.pop("scale_calibration", None)
        depth = well.get("depth_m")
        number = str(well.get("number") or "").strip()
        geometry = _geometry(well)
        if not number or numbers[number] != 1 or not geometry or not _finite(depth) or depth <= 0:
            continue
        height, offset = geometry
        # Подписанная длина наклонного ствола может отличаться от вертикальной глубины.
        if offset <= height * 0.1:
            references.append((number, height, depth, well["mouth_px"][0]))

    if len(references) < 2:
        return
    # Повторный контур возле той же оси не служит независимой опорой.
    ordered = sorted(references, key=lambda row: row[3])
    if any(right[3] - left[3] <= 0.05 * min(left[1], right[1]) for left, right in zip(ordered, ordered[1:])):
        return
    rates = [depth / height for _, height, depth, _ in references]
    spread = max(rates) - min(rates)
    if spread > 0.02 * min(rates):
        return
    # Подгонка через начало координат уменьшает влияние округления концов коротких стволов.
    scale = sum(height * depth for _, height, depth, _ in references) / sum(
        height * height for _, height, _, _ in references
    )
    max_deviation = max(abs(rate - scale) for rate in rates)
    for well in wells:
        geometry = _geometry(well)
        if own_vertical_scale(well) is not None or not _finite(well.get("elevation_m")) or not geometry:
            continue
        if geometry[0] * max_deviation > ELEVATION_TOLERANCE_M:
            continue
        well["scale_calibration"] = {
            "m_per_px": scale,
            "source": SOURCE,
            "reference_wells": [row[0] for row in ordered],
            "reference_m_per_px": [depth / height for _, height, depth, _ in ordered],
        }


def parse_horizon_label(text):
    # Английский алфавит OCR отображает кириллическое «Гор.» как «Fop.», «Top.» или «rop.».
    clean = re.sub(r"\s+", "", text.casefold())
    match = re.fullmatch(r"(?:[гfтtr][оo0][рp][.,:]?|[оo][рp]\.)"
                         r"(-?\d{1,5}(?:[.,]\d{1,2})?)[мm]\.?", clean)
    return float(match[1].replace(",", ".")) if match else None


def _read_label(gray, start, y, width, engine):
    # В начале длинной линии ищем подпись целиком, включая префикс и единицу измерения.
    left = max(0, start - round(width * 0.003))
    top = max(0, y - round(width * 0.018))
    crop = gray[top:y-max(1, round(width*0.00055)), left:min(gray.shape[1], start + round(width * 0.11))]
    if min(crop.shape, default=0) < 5:
        return None
    ink = (crop < 190).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    chars = sorted((x, x+w, yy, yy+h) for x, yy, w, h, area in stats[1:]
                   if 0.08*len(crop) <= h < 0.95*len(crop) and 2 <= w <= 2*h and area >= 4
                   and yy+h > 0.48*len(crop))
    if not chars:
        return None
    group = [chars[0]]
    for char in chars[1:]:
        height = max(c[3] - c[2] for c in group)
        if char[0] - max(c[1] for c in group) > max(3, height * 0.9):
            break
        group.append(char)
    if len(group) < 4:
        return None
    x1, x2 = group[0][0], max(c[1] for c in group)
    y1, y2 = min(c[2] for c in group), max(c[3] for c in group)
    pad = max(3, round((y2-y1) * 0.22))
    line = cv2.copyMakeBorder(crop[y1:y2, x1:x2], pad, pad//2, pad, pad, cv2.BORDER_CONSTANT, value=255)
    reads = []
    for height in (24, 32):
        tile = cv2.resize(line, (round(line.shape[1]*height/line.shape[0]), height), interpolation=cv2.INTER_CUBIC)
        result, _ = engine.text_recognizer([cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)])
        if not result:
            return None
        text, confidence = result[0]
        value = parse_horizon_label(text)
        if value is None or confidence < 0.68:
            return None
        reads.append((value, text, float(confidence)))
    if reads[0][0] != reads[1][0]:
        return None
    value, text, score = min(reads, key=lambda read: read[2])
    return value, text, score, [int(left+x1), int(top+y1), int(left+x2), int(top+y2)]


def _surface_row(gray, x, y, span):
    # Подчёркивание номера и нарисованный треугольник устья короче линии поверхности с двух сторон.
    x, y = round(x), round(y)
    r = max(8, round(span * 0.055))
    halfheight = max(3, round(span * 0.025))
    if x-r < 0 or x+r >= gray.shape[1]:
        return None
    top = max(0, y-halfheight)
    rows = gray[top:min(gray.shape[0], y+halfheight+1)]
    left = (rows[:, x-r:x-r//3] < 185).mean(axis=1)
    right = (rows[:, x+r//3:x+r] < 185).mean(axis=1)
    scores = np.minimum(left, right)
    if scores.size == 0 or scores.max() < 0.65:
        return None
    hits = np.flatnonzero(scores >= max(0.65, scores.max()-0.12))
    if hits[-1] - hits[0] > max(3, round(r*0.1)):
        return None
    return int(round(top + float(np.median(hits))))


def _find_horizons(image, engine, bounds, wells):
    x0, y0, x2, y2 = bounds or (0, 0, image.shape[1], image.shape[0])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    region = gray[y0:y2, x0:x2]
    if not region.size:
        return
    width = region.shape[1]
    ink = (region < 235).astype(np.uint8)
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(10, width//5)), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    mouths = [w["mouth_px"][0]-x0 for w in wells if _geometry(w)]
    if len(mouths) < 2:
        return
    for index, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if w < 0.4*width or h > max(4, w*0.009) or x > min(mouths) or x+w < max(mouths):
            continue
        # По центрам штриха оцениваем малый наклон отсканированного листа.
        points = []
        for xx in np.linspace(x, x+w-1, 21).astype(int):
            ys = np.flatnonzero(labels[y:y+h, xx] == index)
            if len(ys):
                points.append([xx, y + float(np.median(ys))])
        if len(points) < 10:
            continue
        xx, yy = np.asarray(points).T
        slope, intercept = np.polyfit(xx, yy, 1)
        if np.max(np.abs(yy - (xx*slope + intercept))) > max(2, width*0.0007):
            continue
        line_y = round(x*slope + intercept)
        label = _read_label(region, int(x), line_y, width, engine)
        if label is None:
            continue
        elevation, text, confidence, box = label
        line = [int(x+x0), float(x*slope+intercept+y0), int(x+x0+w-1), float((x+w-1)*slope+intercept+y0)]
        for well in wells:
            geom = _geometry(well)
            if not geom or not _finite(well.get("elevation_m")):
                continue
            mx, my = well["mouth_px"]
            surface_y = _surface_row(gray, mx, my, geom[0])
            at_well = float((mx-x0)*slope + intercept + y0)
            # Подтверждённая OCR горизонталь может пересекать наклонную поверхность.
            # Без отдельного измерения поверхности её используем только как линию разметки.
            distance = at_well - (surface_y if surface_y is not None else my)
            if not 0.15*geom[0] < distance < 1.3*geom[0]:
                continue
            well.setdefault("height_references", []).append({
                "z_m": elevation, "line_px": line, "y_at_mouth_x_px": at_well,
                "surface_y_px": surface_y, "observed_mouth_px": list(well["mouth_px"]),
                "label": text, "confidence": round(confidence, 4),
                "label_box_px": [box[0]+x0, box[1]+y0, box[2]+x0, box[3]+y0],
            })


def _from_horizons(wells):
    for well in wells:
        if vertical_scale(well) is not None or not _finite(well.get("elevation_m")):
            continue
        candidates = []
        for anchor in well.get("height_references", []):
            x, surface = anchor["observed_mouth_px"][0], anchor["surface_y_px"]
            if surface is None:
                continue
            if well["mouth_px"] not in (anchor["observed_mouth_px"], [x, surface]):
                continue
            dy = anchor["y_at_mouth_x_px"] - surface
            if dy <= 0:
                continue
            rate = (well["elevation_m"] - anchor["z_m"]) / dy
            if not _finite(rate) or rate <= 0:
                continue
            supporting = []
            for other in wells:
                own = own_vertical_scale(other)
                if own is None or other["number"] == well["number"] or abs(other["mouth_px"][0]-x) < 0.1*dy:
                    continue
                for evidence in other.get("height_references", []):
                    if (evidence["line_px"] != anchor["line_px"] or evidence["surface_y_px"] is None
                            or not _finite(other.get("elevation_m"))):
                        continue
                    observed = evidence["observed_mouth_px"]
                    if other["mouth_px"] not in (observed, [observed[0], evidence["surface_y_px"]]):
                        continue
                    delta_y = evidence["y_at_mouth_x_px"] - evidence["surface_y_px"]
                    if delta_y <= 0:
                        continue
                    neighbor_rate = (other["elevation_m"] - evidence["z_m"]) / delta_y
                    # Отдельная подписанная скважина подтверждает высоту линии и порядок масштаба.
                    if abs(neighbor_rate - rate) <= 0.02*rate and abs(own-rate) <= 0.1*rate:
                        supporting.append(str(other["number"]))
            if supporting:
                candidates.append((rate, anchor, supporting))
        if not candidates or max(c[0] for c in candidates) > 1.02*min(c[0] for c in candidates):
            continue
        rate, anchor, supporting = max(candidates, key=lambda c: c[1]["y_at_mouth_x_px"]-c[1]["surface_y_px"])
        well["mouth_px"] = [well["mouth_px"][0], anchor["surface_y_px"]]
        well["scale_calibration"] = {
            "m_per_px": rate, "source": HORIZON_SOURCE, "reference_wells": supporting,
            "reference_y_px": anchor["y_at_mouth_x_px"], "reference_z_m": anchor["z_m"],
            "surface_y_px": anchor["surface_y_px"], "reference_label": anchor["label"],
        }


def apply_profile_calibration(wells, image=None, engine=None, bounds=None, *, read_horizons=False):
    """Пересчитать масштаб по текущим геометрии, подписям и сохранённым опорам."""
    _from_neighbors(wells)
    unresolved = any(_geometry(w) and vertical_scale(w) is None and _finite(w.get("elevation_m")) for w in wells)
    if not unresolved and not read_horizons:
        return
    if image is not None and engine is not None:
        for well in wells:
            well.pop("height_references", None)
        _find_horizons(image, engine, bounds, wells)
    _from_horizons(wells)
