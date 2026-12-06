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
    if geometry and _finite(depth) and depth > 0 and _near_vertical(well, geometry):
        return depth / geometry[0]
    return None


def _near_vertical(well, geometry):
    verified = well.get("geometry_reviewed") or well.get("bottom_tick_px") == well["bottom_px"]
    return geometry[1] <= geometry[0] * (0.15 if verified else 0.1)


def is_near_vertical(well):
    geometry = _geometry(well)
    return geometry is not None and _near_vertical(well, geometry)


def vertical_scale(well, profile_scale=None):
    """Вертикальные м/px из глубины до забоя; масштаб профиля служит резервом."""
    own = own_vertical_scale(well)
    if own is not None:
        return own
    if profile_scale is not None:
        return profile_scale
    return (well.get("scale_calibration") or {}).get("m_per_px")


def absolute_elevation_at(well, y, profile_scale=None):
    """Абсолютная отметка в метрах на высоте y исходного растра."""
    elevation = well.get("elevation_m")
    scale = vertical_scale(well, profile_scale)
    if not (_finite(elevation) and _finite(scale) and scale > 0 and _finite(y) and _geometry(well)):
        return None
    return round(elevation - (y - well["mouth_px"][1]) * scale, 4)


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
        height = geometry[0]
        # Подписанная длина наклонного ствола может отличаться от вертикальной глубины.
        if _near_vertical(well, geometry):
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
                   if 0.08*len(crop) <= h < 0.95*len(crop) and 2 <= w <= 3*h and area >= 4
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


def _surface_row(gray, x, y, span, *, near_marker=False):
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
    if not scores.size:
        return None
    if scores.max() < 0.65:
        # У наклонной поверхности короткие участки слева и справа могут
        # лежать на соседних рядах. Интерполируем только возле знака устья.
        if not near_marker:
            return None
        arms = [np.flatnonzero(side >= max(.75, side.max()-.12)) for side in (left,right)]
        if any(not len(hits) or hits[-1]-hits[0] > 2 for hits in arms):
            return None
        a,b = (float(np.median(hits)) for hits in arms)
        row = round(top + (a+b)/2)
        return row if abs(a-b) <= 2 and abs(row-y) <= 4 else None
    hits = np.flatnonzero(scores >= max(0.65, scores.max()-0.12))
    if hits[-1] - hits[0] > max(3, round(r*0.1)):
        return None
    return int(round(top + float(np.median(hits))))


def _triangle_surface(gray, x, y, span):
    """Найти нижнюю вершину знака устья и измерить пересечение с линией рельефа."""
    from section_beds import _crossing_signal

    x, y = round(x), round(y)
    radius = min(74,max(16,round(.13*span)))
    reach = min(35,max(13,round(.06*span)))
    left, top = max(0,x-reach-12), max(0,y-radius-28)
    crop = gray[top:min(gray.shape[0],y+radius+7),left:min(gray.shape[1],x+reach+13)]
    if min(crop.shape,default=0)<15:
        return None
    ink = cv2.morphologyEx(crop,cv2.MORPH_BLACKHAT,np.ones((13,1),np.uint8))
    center = x-left
    best = None
    for half in range(3,min(15,max(6,round(.028*span)))+1):
        for height in {round(1.7*half),round(2.2*half)}:
            # Последние два ряда на чертеже сливаются с рельефом и стволом.
            stamp = np.zeros((height+5,2*half+7),np.uint8)
            cv2.polylines(stamp,[np.int32([[3,2],[half+3,height+2],[2*half+3,2]])],
                          True,255,1,cv2.LINE_AA)
            stamp = stamp[:height]
            slack = max(2,min(6,round(half/2)))
            l, r = max(0,center-half-3-slack), min(crop.shape[1],center+half+4+slack)
            if stamp.shape[1]>r-l or stamp.shape[0]>len(ink):
                continue
            matches = cv2.matchTemplate(ink[:,l:r],stamp,cv2.TM_CCOEFF_NORMED)
            _,quality,_,(xx,yy) = cv2.minMaxLoc(matches)
            tip_y = yy+height+2
            offset = tip_y+top-y
            if (quality>=.65 and -max(5,.015*span)<=offset<=radius
                    and (best is None or quality>best[0])):
                best = (quality,l+xx+half+3,tip_y)
    if best is None:
        return None
    _, mx, tip = best
    offsets = np.arange(-3,3.01,.25,dtype=np.float32)
    scores = _crossing_signal(ink.astype(np.float32)/255,mx,tip,offsets,reach*5,both_sides=True)
    if not scores.size or scores.max()<.15:
        return None
    peak = int(scores.argmax())
    if peak in (0,len(scores)-1):
        return None
    lo = hi = peak
    while lo and scores[lo-1]>=.88*scores[peak]:
        lo-=1
    while hi+1<len(scores) and scores[hi+1]>=.88*scores[peak]:
        hi+=1
    shift = np.average(offsets[lo:hi+1],weights=scores[lo:hi+1])
    return round(float(top+tip+shift))


def recover_surface_markers(wells, image):
    """Дополнить только подписанные горизонтали с неподтверждённым устьем."""
    gray = None
    found = False
    for well in wells:
        missing = [a for a in well.get("height_references",[])
                   if a.get("surface_y_px") is None and a["observed_mouth_px"]==well["mouth_px"]]
        if not missing or well.get("labels_reviewed") or well.get("geometry_reviewed") or not _geometry(well):
            continue
        if gray is None:
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        surface = _triangle_surface(gray,*well["mouth_px"],_geometry(well)[0])
        if surface is not None:
            for anchor in missing:
                anchor.update(surface_y_px=surface, surface_source="Вершина треугольника на линии рельефа")
            # Иногда ось распознана от верхнего ребра треугольника. Одна
            # скважина даёт независимую проверку вершины: устье и глубина
            # должны воспроизвести подписанную высотную горизонталь.
            mx, my = well["mouth_px"]
            bottom = well["bottom_px"][1]
            depth, elevation = well.get("depth_m"), well.get("elevation_m")
            if (not well.get("surface_marker_px") and is_near_vertical(well)
                    and _finite(depth) and depth > 0 and _finite(elevation)
                    and my + 2 < surface < bottom):
                def residual(anchor, mouth):
                    position = (anchor["y_at_mouth_x_px"] - mouth) / (bottom - mouth)
                    return abs(elevation - position * depth - anchor["z_m"])

                if all(my < a["y_at_mouth_x_px"] < bottom and
                       residual(a, surface) <= max(.25, depth / (bottom-surface))
                       and residual(a, my) > max(.50, 2 * residual(a, surface)) for a in missing):
                    well["mouth_px"] = [mx, surface]
                    well["surface_marker_px"] = [mx, surface]
            found = True
    return found


def _horizon_extent(ink, start, end, slope, intercept, mouths):
    """Продлить измеренную горизонталь за надпись, только если штрих виден за скважиной."""
    height, width = ink.shape
    for mouth in sorted(mouths):
        x = round(mouth)
        if start <= x <= end:
            continue
        direction = -1 if x < start else 1
        gap = start - x if direction < 0 else x - end
        if gap > .05*width:
            return None
        # Сам ствол даёт тёмный пиксель при любой высоте. Проверяем продолжение
        # с внешней стороны ствола вдоль того же наклона.
        xs = x + direction*np.arange(3, max(12, round(.01*width))+1)
        ys = np.rint(xs*slope + intercept).astype(int)
        if xs.min() < 0 or xs.max() >= width or ys.min() < 1 or ys.max()+1 >= height:
            return None
        supported = np.any(ink[ys[None,:]+np.arange(-1,2)[:,None], xs], axis=0)
        if supported.mean() < .75:
            return None
    return min(start, round(min(mouths))), max(end, round(max(mouths)))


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
        if w < 0.4*width or h > max(4, w*0.009):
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
        extent = _horizon_extent(ink, x, x+w-1, slope, intercept, mouths)
        if extent is None:
            continue
        line_y = round(x*slope + intercept)
        label_x0 = x0
        label = _read_label(region, int(x), line_y, width, engine)
        if label is None and x > .015*width:
            # На ряде разрезов подпись слева от начала черты.
            label = _read_label(region,max(0,int(x)-round(.095*width)),line_y,width,engine)
        if label is None and x0 > 0 and x < .11*width:
            # Рамка профиля может обрезать подпись на поле листа. Читаем поле
            # только для горизонтали, которая уже прослежена через все скважины.
            label_x0 = max(0, x0 + int(x) - round(.11*width))
            label = _read_label(gray[y0:y2, label_x0:x2], 0, line_y, width, engine)
        if label is None:
            continue
        elevation, text, confidence, box = label
        left, right = extent
        line = [int(left+x0), float(left*slope+intercept+y0), int(right+x0), float(right*slope+intercept+y0)]
        for well in wells:
            geom = _geometry(well)
            if not geom or not _finite(well.get("elevation_m")):
                continue
            mx, my = well["mouth_px"]
            marker = well.get("surface_marker_px") == [mx,my]
            surface_y = my if marker or well.get("geometry_reviewed") else _surface_row(gray, mx, my, geom[0])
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
                "label_box_px": [box[0]+label_x0, box[1]+y0, box[2]+label_x0, box[3]+y0],
            })


def _from_horizons(wells, refine_known):
    for well in wells:
        own = own_vertical_scale(well)
        if (not _finite(well.get("elevation_m"))
                or (own is not None and not (refine_known or well.get("prefer_signed_scale")))):
            continue
        candidates = []
        for anchor in well.get("height_references", []):
            x, surface = anchor["observed_mouth_px"][0], anchor["surface_y_px"]
            fixed_collar = well.get("geometry_reviewed") or well.get("surface_marker_px") == well["mouth_px"]
            if surface is None or (fixed_collar and surface != well["mouth_px"][1]):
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
            same_line = set()
            for other in wells:
                neighbor_depth_scale = own_vertical_scale(other)
                if other.get("number") == well.get("number") or abs(other["mouth_px"][0]-x) < 0.1*dy:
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
                    if abs(neighbor_rate - rate) <= .02*rate:
                        same_line.add(str(other["number"]))
                    # Отдельная подписанная скважина подтверждает высоту линии и порядок масштаба.
                    depth_scale = neighbor_depth_scale if neighbor_depth_scale is not None else own
                    two_depths = (own is not None and neighbor_depth_scale is not None
                                  and abs(own-rate) <= .05*rate
                                  and abs(neighbor_depth_scale-neighbor_rate) <= .05*neighbor_rate)
                    tolerance = .05 if two_depths else .02
                    if (depth_scale is not None and abs(neighbor_rate - rate) <= tolerance*rate
                            and abs(depth_scale-rate) <= 0.1*rate):
                        supporting.append(str(other["number"]))
            depth_conflict = own is not None and abs(own-rate) > .10*rate
            if len(same_line) >= 2 and not well.get("labels_reviewed"):
                candidates.append((rate, anchor, sorted(same_line)))
            elif supporting and not depth_conflict:
                candidates.append((rate, anchor, supporting))
        if not candidates or max(c[0] for c in candidates) > 1.02*min(c[0] for c in candidates):
            continue
        rate, anchor, supporting = max(candidates, key=lambda c: c[1]["y_at_mouth_x_px"]-c[1]["surface_y_px"])
        well["mouth_px"] = [well["mouth_px"][0], anchor["surface_y_px"]]
        if own is not None:
            well["prefer_signed_scale"] = True
        well["scale_calibration"] = {
            "m_per_px": rate, "source": HORIZON_SOURCE, "reference_wells": supporting,
            "reference_y_px": anchor["y_at_mouth_x_px"], "reference_z_m": anchor["z_m"],
            "surface_y_px": anchor["surface_y_px"], "reference_label": anchor["label"],
        }


def _check_signed_depths(wells, image, engine, bounds):
    from axcore.terminal import terminal_tick
    from section_cv import contact_candidates, read_tick_depth, recover_depth

    l,t,r,b = bounds or (0,0,image.shape[1],image.shape[0])
    crop = image[t:b,l:r]
    for well in wells:
        calibration = well.get("scale_calibration",{})
        if (calibration.get("source") != HORIZON_SOURCE or well.get("labels_reviewed")
                or well.get("geometry_reviewed")):
            continue
        scale = calibration["m_per_px"]
        geom = _geometry(well)
        if not geom or not _near_vertical(well, geom):
            continue
        depth = well.get("depth_m")
        if depth is not None and abs(depth-scale*geom[0]) <= max(2,.12*scale*geom[0]):
            continue
        # Повторно читаем подпись под физической засечкой. Число должно
        # согласоваться с независимо измеренной вертикальной шкалой.
        ocr_text = well.setdefault("ocr_text", {})
        draft = dict(well,depth_m=None,ocr_text=dict(ocr_text))
        for field in ("mouth_px","bottom_px"):
            x,y = well[field]
            draft[field] = [x-l,y-t]
        confirmed_tick = well.get("bottom_tick_px") == well["bottom_px"]
        if confirmed_tick:
            value = read_tick_depth(crop, engine, draft["bottom_px"], geom[0])
            if value is not None:
                draft["depth_m"] = float(value)
                draft["ocr_text"]["depth_m"] = value
        else:
            for threshold in (216,170):
                recover_depth(crop,engine,draft,scale,threshold,try_grid=True,crossing_grid=True)
                if draft["depth_m"] is not None:
                    break
        evidence = well.setdefault("ocr_evidence",{}).setdefault("depth_m",{})
        if draft["depth_m"] is None:
            if depth is not None:
                evidence.update(rejected_raw=ocr_text.get("depth_m"),reason="Не согласуется с подписанной шкалой")
                well["depth_m"] = ocr_text["depth_m"] = None
            continue
        value = draft["ocr_text"]["depth_m"]
        if depth is not None:
            evidence["previous_raw"] = ocr_text.get("depth_m")
        method = ("Локальное чтение под подтверждённой засечкой" if confirmed_tick else
                  "Подпись под засечкой с проверкой по высотной горизонтали")
        evidence.update(raw_text=getattr(value,"raw",str(value)), normalized=str(value), method=method)
        well["depth_m"], ocr_text["depth_m"] = float(value),str(value)
        bx,by = draft["bottom_px"]
        if not confirmed_tick:
            local = terminal_tick(crop,draft["mouth_px"],(bx,by))
            if local and abs(local[0]-bx)<=5 and abs(local[1]-by)<=3:
                bx,by = local
                well["bottom_tick_px"] = [bx+l,by+t]
        well["bottom_px"] = [bx+l,by+t]
        well["prefer_signed_scale"] = True
        positions = contact_candidates(crop,(*draft["mouth_px"],bx,by))
        well["contact_candidates_px"] = [round(y+t,1) for y in positions]


def apply_profile_calibration(wells, image=None, engine=None, bounds=None, *, read_horizons=False):
    """Пересчитать масштаб по текущим геометрии, подписям и сохранённым опорам."""
    _from_neighbors(wells)
    unresolved = any(_geometry(w) and vertical_scale(w) is None and _finite(w.get("elevation_m")) for w in wells)
    if (unresolved or read_horizons) and image is not None and engine is not None:
        for well in wells:
            well.pop("height_references", None)
        _find_horizons(image, engine, bounds, wells)
    if image is not None and (unresolved or read_horizons):
        recover_surface_markers(wells,image)
    _from_horizons(wells, refine_known=read_horizons)
    if read_horizons and image is not None and engine is not None:
        _check_signed_depths(wells,image,engine,bounds)
