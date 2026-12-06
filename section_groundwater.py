"""Поиск водной отметки на исходном разрезе в координатах растра."""

import cv2
import numpy as np


def _blue_strokes(image):
    b, g, r = cv2.split(image)
    blue = cv2.subtract(b, r)
    # Верхнее преобразование убирает целиком окрашенный осадок, сохраняя
    # тёмно-голубое перо указателя, в том числе на цветной подложке.
    relief = cv2.morphologyEx(blue, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    return np.uint8((blue >= 23) & (cv2.subtract(g, r) >= 10)
                    & (cv2.subtract(g, b) <= 6) & (relief >= 13))


def _axis(mouth, bottom, y):
    return mouth[0] + (bottom[0] - mouth[0]) * (y - mouth[1]) / (bottom[1] - mouth[1])


def _filled_tip(ink, cx, tip_y, top_y):
    """Широкое основание треугольника выше его узкой нижней вершины."""
    for ht in range(4, min(22, tip_y - top_y) + 1):
        for half in {max(2, round(ht * ratio)) for ratio in (.50, .72)}:
            if cx-half-2 < 0 or cx+half+3 > ink.shape[1]:
                continue
            rows = ink[tip_y-ht:tip_y, cx-half-2:cx+half+3]
            if len(rows) != ht:
                continue
            heights = np.arange(ht)[:, None]
            distance = abs(np.arange(-half-2, half+3))
            radius = half * (1 - heights / ht)
            inside = distance <= radius
            outside = (distance >= radius + 1.5) & (distance <= half + 1)
            if (outside.any() and rows[inside].mean() >= .80
                    and rows[outside].mean() <= .30
                    and rows[:2, 2:2*half+3].mean() >= .71):
                return True
    return False


def _water_markers(ink, mouth, bottom, search):
    """Найти площадку на стволе, к которой ведёт голубая стрелка под числом."""
    mx, my = mouth
    bx, by = bottom
    l, r = max(0, int(min(mx, bx)-search)), min(ink.shape[1], int(max(mx, bx)+search+1))
    t, b = max(0, int(my-search)), min(ink.shape[0], int(by)+3)
    tile = ink[t:b, l:r]
    if not tile.size:
        return []
    bars = cv2.morphologyEx(tile, cv2.MORPH_OPEN, np.ones((1, 6), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(bars)
    hits = []
    for x, y, w, h, _ in stats[1:]:
        if not (6 <= w <= search and h <= max(3, .21*w)):
            continue
        y = int(y+h-1)
        for side in (-1, 1):
            edge = int(x if side == 1 else x+w-1)
            for step in (0, 1, -1, 2):
                cx = edge + step * side
                if not 3 <= cx < tile.shape[1]-3:
                    continue
                for foot in range(y+5, min(len(tile), y+max(14, int(1.7*w))+1)):
                    at_y = t+foot
                    if not my-3 <= at_y <= by:
                        continue
                    ax = _axis(mouth, bottom, at_y) - l
                    width = abs(ax-cx)
                    if not 4 <= width <= min(search, 2.8*w+5):
                        continue
                    a, z = sorted((int(round(ax)), cx))
                    a, z = max(0, a+1), min(tile.shape[1], z)
                    # Чёрный треугольник устья может закрыть конец площадки
                    # у нулевого уровня воды. Исключаем только край у ствола.
                    if abs(at_y-my) <= 3:
                        trim = min(3, max(0, z-a-3))
                        if ax > cx:
                            z -= trim
                        else:
                            a += trim
                    if z-a < 3 or tile[foot, a:z].mean() < .72:
                        continue
                    neck = tile[y+1:foot, cx-1:cx+2].any(axis=1)
                    if not len(neck) or neck.mean() < .84:
                        continue
                    if not _filled_tip(tile, cx, foot, y):
                        continue
                    # Смежные строки дают толщину одной и той же площадки.
                    hits.append((float(at_y), int(l+cx), float(tile[foot, a:z].mean()),
                                 int(l+x), int(l+x+w-1), int(t+y)))
    groups = []
    for hit in sorted(hits):
        prev = groups[-1][-1] if groups else None
        if prev and (hit[0]-prev[0] <= 3 or
                     (hit[0]-prev[0] <= 8 and abs(hit[1]-prev[1]) <= 3 and abs(hit[5]-prev[5]) <= 2)):
            groups[-1].append(hit)
        else:
            groups.append([hit])
    results = []
    for group in groups:
        y = max(float(my), float(np.median(np.unique([h[0] for h in group]))))
        x = float(_axis(mouth, bottom, y))
        _, arrow_x, _, left, right, upper = max(group, key=lambda a: (a[2], a[4]-a[3]))
        results.append(dict(kind="marker", point_px=[x, y], support_px=[[x, y], [arrow_x, y]],
                            leader_px=[[left, upper], [right, upper]],
                            marker_bbox_px=[min(x,left,arrow_x), upper, max(x,right,arrow_x), y]))
    return results


def _frozen_ground_teeth(ymin, ymax):
    """Проверить ряд равноотстоящих насечек над голубой границей мерзлоты."""
    spans = ymax-ymin+1
    typical = float(np.median(spans))
    raised = np.flatnonzero(spans >= typical+max(1.7, .55*typical))
    if not len(raised):
        return False
    groups = np.split(raised, np.flatnonzero(np.diff(raised)>2)+1)
    centers = [np.mean(g) for g in groups if 1 <= len(g) <= max(16, 3*typical)]
    if len(centers) < 4:
        return False
    steps = np.diff(centers)
    for distance in steps:
        if distance >= 10 and (abs(steps-distance) <= max(2, .14*distance)).sum() >= max(3,.35*len(steps)):
            return True
    return False


def _blue_curves(ink):
    height, width = ink.shape
    # Соединяем небольшие пропуски пера и ствол, закрывающий штрих.
    dx = max(5, min(37, round(width*.007)))
    dy = max(3, round(.35*dx))
    connected = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dx, dy)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    curves = []
    for i, (l, t, w, h, _) in enumerate(stats[1:], 1):
        if w < max(45, width*.14) or h > .66*w:
            continue
        part = (labels[t:t+h,l:l+w] == i) & (ink[t:t+h,l:l+w] != 0)
        col = np.flatnonzero(part.any(axis=0))
        if len(col) < .45*w:
            continue
        upper = part.argmax(axis=0)[col]
        lower = h-1-part[::-1].argmax(axis=0)[col]
        thickness = lower-upper+1
        nominal = float(np.median(thickness))
        if nominal > max(6, .0035*width) or _frozen_ground_teeth(upper, lower):
            continue
        use = thickness <= max(nominal+2, nominal*1.6)
        if use.sum() < .4*w:
            continue
        curves.append((l+col[use], t+.5*(upper[use]+lower[use])))
    return curves


def _curve_crossing(curve, mouth, bottom, radius):
    xs, ys = curve
    x = float(mouth[0])
    for _ in range(8):
        pos = np.searchsorted(xs, x)
        if pos == 0 or pos >= len(xs):
            return None
        # Нужен действительно прочитанный штрих с обеих сторон ствола.
        if max(x-xs[pos-1], xs[pos]-x) > max(6, .75*radius):
            return None
        for half in (radius, max(9, radius//2), max(8, radius//3)):
            a = np.searchsorted(xs, x-half)
            z = np.searchsorted(xs, x+half, side="right")
            if pos-a < 3 or z-pos < 3:
                continue
            local_x, local_y = xs[a:z]-x, ys[a:z]
            slope, origin = np.polyfit(local_x, local_y, 1)
            if abs(slope) <= 2 and np.quantile(abs(local_y-slope*local_x-origin),.8) <= 2:
                break
        else:
            return None
        nx = _axis(mouth, bottom, origin)
        if abs(nx-x) < .15:
            break
        x = nx
    else:
        return None
    if not mouth[1]-1 <= origin <= bottom[1]:
        return None
    origin = max(float(mouth[1]), origin)
    nx = _axis(mouth, bottom, origin)
    return dict(kind="curve", point_px=[float(nx), float(origin)],
                support_px=[[float(xs[a]), float(ys[a])], [float(xs[z-1]), float(ys[z-1])]])


def _appendix23_water_curve(curve, panel):
    """Линия со стр. 1 «Папка 3»: протяжённый гладкий голубой штрих через ствол."""
    xs, ys = curve
    span = xs[-1] - xs[0] + 1
    if span < max(60, panel.shape[1] * .25) or len(xs) < span * .75:
        return False
    if np.quantile(abs(np.diff(ys) / np.diff(xs)), .95) > 1.5:
        return False
    # В оригинальном образце и на разрезах 7 и 30 оттенок пера H≈100
    # по шкале OpenCV 0–179. Прозрачные края штриха и обесцвеченные
    # пиксели на стволах не должны устанавливать цвет всего контура.
    pixels = panel[np.rint(ys).astype(int), xs]
    hsv = cv2.cvtColor(pixels[None, :, :], cv2.COLOR_BGR2HSV)[0]
    return np.mean((hsv[:, 0] >= 95) & (hsv[:, 0] <= 106) & (hsv[:, 1] >= 55)) >= .80


def find_groundwater_intersections(image, wells, bounds=None, *, legend=None):
    """Прочитать уровень у каждого ствола в координатах полной страницы.

    На разрезах приложения 23 легенда показывает отдельный штрих уровня
    воды через ствол. На прочих листах привязку даёт водный указатель профиля.
    """
    height, width = image.shape[:2]
    l,t,r,b = bounds or (0,0,width,height)
    l,t,r,b = max(0,int(l)),max(0,int(t)),min(width,int(r)),min(height,int(b))
    if l >= r or t >= b or not len(wells):
        return [None for _ in wells]
    panel = image[t:b,l:r]
    ink = _blue_strokes(panel)
    search = max(40, min(120, round(width*.027)))
    radius = max(12, min(56, round(width*.012)))
    axes = []
    markers = []
    for well in wells:
        mx,my = well["mouth_px"]
        bx,by = well["bottom_px"]
        mouth,bottom = (mx-l,my-t), (bx-l,by-t)
        active = by > my and l <= mx < r and t <= my < b
        axes.append((mouth,bottom) if active else None)
        markers.append(_water_markers(ink, mouth, bottom, search) if active else [])
    tolerance = max(3, radius*.14)
    # Указатели принадлежат конкретному листу. Для другой легенды нельзя
    # переносить назначение голубого цвета с ранее проверенного разреза.
    marker_heights = [[hit["point_px"][1] for hit in hits] for hits in markers]
    for curve in _blue_curves(ink):
        crossings = [_curve_crossing(curve, *axis, radius) if axis else None for axis in axes]
        anchored = any(hit and any(abs(hit["point_px"][1]-y) <= tolerance for y in heights)
                       for hit, heights in zip(crossings,marker_heights))
        if anchored or (legend == "appendix23" and _appendix23_water_curve(curve, panel)):
            for hits, crossing in zip(markers,crossings):
                if crossing:
                    same = next((h for h in hits
                                 if abs(crossing["point_px"][1]-h["point_px"][1]) <= tolerance), None)
                    if same is None:
                        hits.append(crossing)
                    elif same["kind"] == "marker":
                        same.update(crossing)
    result = []
    for hits in markers:
        if len(hits)>1:
            result.append(dict(status="ambiguous", reason="У ствола выявлено несколько возможных уровней воды"))
        elif hits:
            hit=hits[0]
            for p in (hit["point_px"], *hit["support_px"], *hit.get("leader_px", [])):
                p[0],p[1]=round(p[0]+l,2),round(p[1]+t,2)
            if "marker_bbox_px" in hit:
                x1,y1,x2,y2 = hit["marker_bbox_px"]
                hit["marker_bbox_px"] = [round(x1+l,2),round(y1+t,2),round(x2+l,2),round(y2+t,2)]
            result.append(hit)
        else:
            result.append(None)
    return result
