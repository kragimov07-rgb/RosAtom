"""Find well candidates and read nearby numeric labels on a raster section."""

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from axcore.collar import collar_markers
from axcore.terminal import terminal_from_collar
from axcore.wells import detect_trunks, terminal_tick
from section_layout import without_tables
from section_source import read_sheet as load_image


class NumericReading(str):
    """Keep OCR punctuation and acquisition method alongside the normalized field."""

    def __new__(cls, raw, method):
        value = super().__new__(cls, raw.strip().replace(",", "."))
        value.raw = raw
        value.method = method
        return value


def inclined_candidates(image):
    """Find line segments that may be missed by column-count detection."""
    height, width = image.shape[:2]
    ratio = min(1.0, 5000 / max(height, width))
    preview = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    dark = cv2.inRange(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY), 0, 198)
    minimum = max(40, round(dark.shape[0] * 0.07))
    raw = cv2.HoughLinesP(dark, 1, np.pi / 720, minimum // 2, minLineLength=minimum, maxLineGap=12)
    candidates = []
    for x1, y1, x2, y2 in raw.reshape(-1, 4) if raw is not None else ():
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if abs(x2 - x1) <= (y2 - y1) * 0.14 and dark.shape[1] * 0.025 < x1 < dark.shape[1] * 0.975:
            candidates.append(tuple(round(value / ratio) for value in (x1, y1, x2, y2)))
    return candidates


def overlaps(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    common_top, common_bottom = max(y1, b1), min(y2, b2)
    if common_bottom - common_top < min(y2 - y1, b2 - b1) / 2:
        return False
    middle = (common_top + common_bottom) / 2
    first_x = x1 + (x2 - x1) * (middle - y1) / (y2 - y1)
    second_x = a1 + (a2 - a1) * (middle - b1) / (b2 - b1)
    return abs(first_x - second_x) < 12


def recognize_numbers(engine, image, box, color, allow_suffix=False, min_scale=1):
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    crop = image[y1:max(y1, y2), x1:max(x1, x2)]
    if crop.size == 0:
        return []
    if color == "blue":
        blue, green, red = (channel.astype(np.int16) for channel in cv2.split(crop))
        ink = (blue - red > 24) & (green - red > 12)
        if not ink.any():
            return []
        crop = np.where(ink, 0, 255).astype(np.uint8)
    elif color == "gray":
        low = crop.min(axis=2)
        high = crop.max(axis=2)
        crop = np.where(high - low < 32, cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 255).astype(np.uint8)

    scale = min(3, max(min_scale, 180 // max(1, crop.shape[0])))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    results, _ = engine(crop)
    numbers = []
    for polygon, text, score in results or []:
        number = NumericReading(text, "Числа на цветовой маске" if color=="blue" else "Числа на нейтральном растре")
        if re.fullmatch(r"-?\d+(?:\.\d+)?", number) or (allow_suffix and re.fullmatch(r"\d{3,8}[A-Za-zА-Яа-яЁё]{1,5}", number)):
            x, y = np.mean(polygon, axis=0)
            numbers.append((number, x1 + (x - 10) / scale, y1 + (y - 10) / scale, float(score)))
    return numbers


def choose_header(numbers, center, size):
    pairs = []
    for number, nx, ny, number_score in numbers:
        if not re.fullmatch(r"\d{2,8}[A-Za-zА-Яа-яЁё]{0,5}", number):
            continue
        for elevation, ex, ey, elevation_score in numbers:
            if "." in elevation and ny < ey and abs(ex - nx) < size * 0.13:
                cost = abs(ex - center) / size + (2 - number_score - elevation_score) * 0.3
                pairs.append((cost, number, elevation))
    return min(pairs, default=None)


def closest_depth(numbers, target_y, maximum=None, *, allow_zero=False):
    options = [
        (abs(y - target_y), -score, number, round(y, 1))
        for number, _, y, score in numbers
        if "." in number and float(number) >= 0 and (allow_zero or float(number) > 0)
        and (maximum is None or float(number) <= maximum)
    ]
    if options:
        _, _, value, y = min(options)
        return value, y
    return None, None


def well_labels(engine, image, line, header_pair=None):
    x1, y1, x2, y2 = line
    length = y2 - y1
    text_width = max(40, round(image.shape[1] * 0.012), round(length * 0.13))
    text_height = max(55, text_width, round(length * 0.20))
    pair = header_pair
    if pair is None:
        header = recognize_numbers(engine, image, (x1 - text_width, y1 - text_height,
                                                   x1 + text_width, y1 + length * 0.025), "gray", allow_suffix=True)
        pair = choose_header(header, x1, max(length, text_width * 4))
    if pair is None:
        return None
    _, number, elevation = pair
    footer = recognize_numbers(engine, image, (x2 - text_width, y2 + length * 0.005,
                                               x2 + text_width, y2 + max(30, text_width * 0.65)), "gray")
    depth, _ = closest_depth(footer, y2)
    if depth is None:
        extended = recognize_numbers(engine, image, (x2 - text_width * 0.55, y2 + length * 0.01,
                                                      x2 + text_width * 0.55, y2 + length * 0.60), "gray")
        depth, label_y = closest_depth(extended, y2)
        if label_y is not None:
            x2, y2 = refine_bottom(image, x2, y2, label_y)
    water_text = recognize_numbers(engine, image, (min(x1, x2) - text_width, y1 - text_height * 0.35,
                                                   max(x1, x2) + text_width, y2), "blue")
    water, water_y = closest_depth(water_text, y1, float(depth) if depth else None, allow_zero=True)
    return {
        "number": number, "elevation_m": float(elevation), "depth_m": float(depth) if depth else None,
        "water_depth_m": float(water) if water else None, "water_label_y": water_y,
        "ocr_text": dict(number=number,elevation_m=elevation,depth_m=depth,water_depth_m=water),
        "mouth_px": [x1, y1], "bottom_px": [x2, y2],
        "contacts": [], "ore_intervals": [],
    }


def refine_bottom(image, x, y, label_y):
    """Snap a truncated line to a horizontal bottom tick above its depth label."""
    left = max(0, x - 24)
    right = min(image.shape[1], x + 25)
    top = max(y, round(label_y) - 48)
    bottom = min(image.shape[0], round(label_y) - 5)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return x, y
    dark = (crop.max(axis=2) < 178).astype(np.uint8)
    runs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    for row in range(len(runs) - 1, -1, -1):
        hits = np.flatnonzero(runs[row])
        if len(hits):
            return left + int(np.median(hits)), top + row
    return x, y


def refine_symbols(image, engine, well):
    """Use the mouth triangle and the bottom tick to align OCR boxes."""
    if well.get("geometry_reviewed"):
        return
    collar = well.pop("_confirmed_collar", None)
    wide_tick = None
    if collar is not None:
        well["mouth_px"] = list(collar)
        well["surface_marker_px"] = list(collar)
        tick = terminal_from_collar(image, collar, well["bottom_px"])
        if tick is not None:
            local = terminal_tick(image, collar, well["bottom_px"])
            span = well["bottom_px"][1]-collar[1]
            # A broad search can follow a parallel curve on heavily hatched
            # sheets. Keep an independently confirmed local end near the
            # preliminary axis. Nearby strokes in the footer itself are
            # distinguished by the continuous ray coming from the collar.
            if (local is not None and abs(local[1]-tick[1]) > max(18, .04*span)
                    and abs(local[1]-well["bottom_px"][1]) <= max(15, .09*span)):
                tick = local
        if tick is not None:
            value = read_tick_depth(image, engine, tick, tick[1]-collar[1])
            if value is not None:
                well.update(bottom_px=list(tick),bottom_tick_px=list(tick),depth_m=float(value))
                well.setdefault("ocr_text",{})["depth_m"] = value
                return
            wide_tick = tick
    x,y=well["mouth_px"]
    bx,by=well["bottom_px"]
    height,width=image.shape[:2]
    strip_left=max(0,min(x,bx)-70)
    strip_right=min(width,max(x,bx)+71)
    strip=image[:,strip_left:strip_right]
    gray=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
    ink=(255-gray).astype(np.uint8)
    ink[np.ptp(strip,axis=2)>45]=0
    head_top=max(0,y-70)
    head=ink[head_top:min(height,y+100)]
    best=(.60,None)
    down_marker = None
    for radius in (4,5,6,7,8,10,12):
        rise=round(radius*2.7)
        symbol=np.zeros((rise+5,2*radius+5),np.uint8)
        cv2.polylines(symbol,[np.array([[2,rise+2],[radius+2,2],[2*radius+2,rise+2]])],True,255,1,cv2.LINE_AA)
        if min(np.subtract(head.shape,symbol.shape))<0:
            continue
        scores=cv2.matchTemplate(head,symbol,cv2.TM_CCOEFF_NORMED)
        _,value,_,pos=cv2.minMaxLoc(scores)
        cx=strip_left+pos[0]+radius+2
        if value>best[0] and abs(cx-x)<25:
            best=(value,(cx,head_top+pos[1]+rise+2))
    # На части листов вершина треугольника смотрит вниз на поверхность.
    # Горизонтальный штрих у вершины с двух сторон отличает её от цифр в подписи.
    for radius in (4,5,6,7,8,10,12):
        rise = round(2.4*radius)
        symbol = np.zeros((rise+5,2*radius+5),np.uint8)
        cv2.polylines(symbol,[np.int32([[2,2],[radius+2,rise+2],[2*radius+2,2]])],True,255,1,cv2.LINE_AA)
        if min(np.subtract(head.shape,symbol.shape)) < 0:
            continue
        scores = cv2.matchTemplate(head,symbol,cv2.TM_CCOEFF_NORMED)
        for py,px in zip(*np.where(scores>max(.68,best[0]))):
            cy,cx = int(py+rise+2),int(px+radius+2)
            sides = [head[cy-2:cy+3,max(0,cx-18):max(0,cx-7)],head[cy-2:cy+3,cx+8:cx+19]]
            if (abs(cx+strip_left-x)<25 and scores[py,px]>best[0]
                    and all(s.size and (s.max(axis=0)>29).mean()>=.75 for s in sides)):
                best = (scores[py,px],(cx+strip_left,cy+head_top))
                down_marker = best[1]
    if collar is None and best[1] and best[1][1]<by:
        x,y=best[1]
        well["mouth_px"]=[x,y]
        if down_marker == best[1]:
            well["surface_marker_px"] = [x,y]

    start=max(0,y+round((by-y)*.45))
    stop=min(height,by+max(80,round((by-y)*2.8)))
    foot=ink[start:stop]
    matches=[]
    for half in (5,7,9,12):
        shape=np.zeros((14,2*half+5),np.uint8)
        cv2.line(shape,(half+2,0),(half+2,8),255,1,cv2.LINE_AA)
        cv2.line(shape,(2,8),(2*half+2,8),255,2,cv2.LINE_AA)
        if min(np.subtract(foot.shape,shape.shape))<0:
            continue
        response=cv2.matchTemplate(foot,shape,cv2.TM_CCOEFF_NORMED)
        for _ in range(3):
            _,quality,_,pos=cv2.minMaxLoc(response)
            if quality<.62:
                break
            px,py=pos
            cx,cy=strip_left+px+half+2,start+py+8
            response[max(0,py-10):py+11,max(0,px-12):px+13]=0
            if abs(cx-bx)<42:
                matches.append((quality,cx,cy,half))
    tried=[]
    for quality,cx,cy,half in sorted(matches,reverse=True):
        if any(abs(cy-p)<10 for p in tried):
            continue
        tried.append(cy)
        box=(cx-5*half,cy+2,cx+5*half,cy+6*half+8)
        nums=recognize_numbers(engine,image,box,"gray",min_scale=3)
        centered=[n for n in nums if abs(n[1]-cx)<max(half*2,12)]
        depth,_=closest_depth(centered,cy)
        if depth is not None:
            well.update(depth_m=float(depth),bottom_px=[cx,cy])
            well.setdefault("ocr_text",{})["depth_m"]=depth
            break
    if wide_tick is not None and well.get("depth_m") is None:
        # Keep this as a fallback until the search for a different bar with
        # a printed depth has had a chance to resolve the ambiguity.
        well["_unlabeled_tick"] = list(wide_tick)
    if well.get("water_depth_m") is None:
        # Isolate cyan writing above the water arrow from nearby log curves.
        height_px=well["bottom_px"][1]-y
        text=recognize_numbers(engine,image,(x-115,y-42,x+115,y+max(80,height_px*.52)),"blue",min_scale=2)
        water,label_y=closest_depth(text,y,well.get("depth_m"),allow_zero=True)
        well.update(water_depth_m=float(water) if water else None,water_label_y=label_y)
        well.setdefault("ocr_text",{})["water_depth_m"]=water


def read_decimal_line(engine, gray, minimum=.80):
    """Распознать одну выделенную строку целиком, включая десятичный знак."""
    if gray.size == 0:
        return None
    ratio = 24 / gray.shape[0]
    line = cv2.resize(gray, (max(1, round(gray.shape[1]*ratio)), 24), interpolation=cv2.INTER_CUBIC)
    line = cv2.copyMakeBorder(line, 2, 2, 3, 3, cv2.BORDER_CONSTANT, value=255)
    results, _ = engine(line)
    for _, text, quality in results or []:
        value = NumericReading(text, "Отдельная строка измерения")
        if float(quality) >= minimum and re.fullmatch(r"\d{1,4}\.\d{1,2}", value):
            return value
    return None


def water_at_arrow(engine, ink, cyan, bars, mouth, bottom, depth):
    """Read the digits above a cyan leader that points to the shaft's water mark."""
    mx, my = mouth
    bx, by = bottom
    if by <= my:
        return None
    for x, y, width, height in bars:
        nearby = []
        for foot_x, foot_y, foot_width, _ in bars:
            gap = foot_y - y
            shaft_x = mx + (bx-mx) * (foot_y-my) / (by-my)
            if not (max(7, .23*width) <= gap <= min(70, 1.5*width)):
                continue
            if min(abs(shaft_x-foot_x), abs(shaft_x-foot_x-foot_width)) > 8:
                continue
            for edge in (x, x+width-1):
                if foot_x <= edge <= foot_x+foot_width:
                    leg = ink[y+height:foot_y,max(0,edge-3):edge+4]
                    if leg.size and leg.any(axis=1).mean() >= .80:
                        nearby.append(foot_y)
        if not nearby:
            continue
        top, left = max(0,y-min(35,width)), max(0,x-5)
        mask = ink[top:y,left:x+width+5]
        if not mask.size:
            continue
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        # Bound the text by the digit strokes. This keeps the decimal
        # separator between digits and excludes speckles outside the number.
        digits = stats[(stats[:,4] >= 4) & (stats[:,3] >= 4)]
        if len(digits) < 2:
            continue
        x1,y1 = digits[:,:2].min(axis=0)
        x2,y2 = (digits[:,:2]+digits[:,2:4]).max(axis=0)
        if not (5 <= y2-y1 <= 32 and 1.2*(y2-y1) <= x2-x1 <= 6*(y2-y1)
                and len(mask)-y2 <= max(4,(y2-y1)*.35)):
            continue
        hard = 255-mask[y1:y2,x1:x2]
        soft = 255-np.uint8(np.clip(2*cyan[top+y1:top+y2,left+x1:left+x2],0,255))
        value = read_decimal_line(engine,hard,.55)
        if value is None or value != read_decimal_line(engine,soft,.55):
            continue
        if depth is not None:
            estimates = [(foot_y-my)*depth/(by-my) for foot_y in nearby]
            if float(value)>depth or all(abs(float(value)-z)>max(3, .15*abs(z)) for z in estimates):
                continue
        return NumericReading(value.raw,"Голубая подпись над стрелкой уровня воды"), top+(y1+y2-1)/2
    return None


def recover_water(image, engine, well):
    x, y = well["mouth_px"]
    # Уровень подписан над горизонтальной чертой голубого указателя.
    left, top = max(0, x-120), max(0, y-50)
    crop = image[top:min(image.shape[0], max(y+90,well["bottom_px"][1])),
                 left:min(image.shape[1], x+120)].astype(np.int16)
    b, g, r = cv2.split(crop)
    ink = np.uint8((b-r > 22) & (g-r > 10)) * 255
    bars = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    contours, _ = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = sorted((box for box in map(cv2.boundingRect, contours) if 13<=box[2]<100 and box[3]<=6),
                  key=lambda box:box[1])
    bx, by = well["bottom_px"]
    reading = water_at_arrow(engine, ink, b-r, bars, (x-left,y-top), (bx-left,by-top), well.get("depth_m"))
    if reading:
        value, label_y = reading
        well.update(water_depth_m=float(value), water_label_y=top+label_y)
        well.setdefault("ocr_text",{})["water_depth_m"] = value
        return
    if well.get("water_depth_m") is not None:
        return
    for bx, by, width, height in bars:
        x1, x2 = max(0, bx-4), min(ink.shape[1], bx+width+4)
        text_top = max(0, by-min(35, max(13, width//2)))
        above = ink[text_top:by, x1:x2]
        if not above.size:
            continue
        nonzero = cv2.findNonZero(above)
        if nonzero is None:
            continue
        ax, ay, aw, ah = cv2.boundingRect(nonzero)
        if ah < 5 or aw < ah:
            continue
        cols = np.flatnonzero(above.any(axis=0))
        # Отдельная точка за длинным пробелом относится к фону.
        gaps = np.flatnonzero(np.diff(cols) > max(4, ah*.40))
        if len(gaps) and cols[gaps[0]]-ax >= ah:
            aw = cols[gaps[0]]-ax+1
        glyphs = above[ay:ay+ah, ax:ax+aw]
        value = read_decimal_line(engine, 255-glyphs)
        if value is None:
            weak = read_decimal_line(engine, 255-glyphs, .50)
            if weak is not None:
                # Слабая оценка принимается при повторном чтении по полутонам голубых цифр.
                soft = 255-np.clip(2*(b-r), 0, 255).astype(np.uint8)
                chars = soft[text_top+ay:text_top+ay+ah, x1+ax:x1+ax+aw]
                if read_decimal_line(engine, chars, .50) == weak:
                    value = weak
        depth = well.get("depth_m")
        if value is not None and (depth is None or float(value) <= depth):
            well.update(water_depth_m=float(value), water_label_y=top+by-ah/2)
            well["ocr_text"]["water_depth_m"] = value
            return
    # Когда выноска соединена с самой линией воды, выделяем компактные символы,
    # удаляя длинный контур. Число проверяем по примерному положению стрелки.
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    keep=np.zeros(count,np.uint8)
    for i,(_,_,w,h,area) in enumerate(stats[1:],1):
        if 1<=w<=46 and 2<=h<=42 and area>=3:
            keep[i]=255
    glyphs=keep[labels]
    grouped=cv2.morphologyEx(glyphs,cv2.MORPH_CLOSE,np.ones((3,8),np.uint8))
    contours,_=cv2.findContours(grouped,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    depth=well.get("depth_m")
    scale=(depth or 0)/(well["bottom_px"][1]-y)
    for a,b,w,h in sorted(map(cv2.boundingRect,contours),key=lambda box: box[1]):
        if not (6<=h<=42 and 1.3*h<=w<=6*h):
            continue
        below=ink[b+h:b+3*h,max(0,a-h):a+w+h]
        if below.size==0 or np.count_nonzero(below)<h:
            continue
        text=255-glyphs[max(0,b-2):b+h+2,max(0,a-3):a+w+3]
        value=read_decimal_line(engine,text,.55)
        if value is None or (depth is not None and float(value)>depth):
            continue
        if scale and abs(float(value)-(top+b+2*h-y)*scale)>max(3,4*h*scale):
            continue
        well.update(water_depth_m=float(value),water_label_y=top+b+h/2)
        well["ocr_text"]["water_depth_m"]=value
        return


def offsets_below_tick(gray,cx,cy,width, *, remove_grid=False):
    """Locate text printed beneath a bottom tick, including labels shifted sideways."""
    dx=max(50,4*width)
    left=max(0,cx-dx)
    top=cy+3
    patch=gray[top:top+max(35,3*width),left:cx+dx+1]
    ink=np.uint8(patch<165)
    if remove_grid:
        # A detached arm of a grid cross can touch a digit only after word joining.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        sides = stats[:, cv2.CC_STAT_WIDTH:cv2.CC_STAT_HEIGHT+1]
        thickness = sides.min(axis=1)
        strokes = (thickness <= 2) & (sides.max(axis=1) >= 7*thickness)
        strokes[0] = False
        if not strokes.any():
            return []
        ink[strokes[labels]] = 0
    joined=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((2,max(6,round(width*.54))),np.uint8))
    contours,_=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    words=[(left+x,top+y,w,h) for x,y,w,h in map(cv2.boundingRect,contours)
           if 6<=h<=45 and 1.4*h<=w<=7*h and y<max(25,width*1.6)]
    return sorted(words,key=lambda box: abs(box[0]+box[2]/2-cx))


def depth_matches_scale(text, expected):
    return text is not None and float(text)>0 and (expected is None or abs(float(text)-expected)<=max(2,.15*expected))


def printed_depth_on_grid(engine, patch, expected):
    """Прочитать ряд цифр с общей базовой линией среди диагональной штриховки."""
    _,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(patch<178))
    digits = [i for i,(x,y,w,h,area) in enumerate(stats[1:],1)
              if 6 <= h <= 38 and .22*h <= w <= 1.05*h and area >= .23*w*h]
    seen = set()
    for i in digits:
        _,y,_,h,_ = stats[i]
        group = [j for j in digits if abs(stats[j,1]-y)<=max(2,.15*h)
                 and abs(stats[j,3]-h)<=max(2,.2*h)]
        if len(group)<3 or tuple(group) in seen:
            continue
        seen.add(tuple(group))
        ordered = sorted(group,key=lambda j:stats[j,0])
        if any(stats[b,0]-(stats[a,0]+stats[a,2]) > h for a,b in zip(ordered,ordered[1:])):
            continue
        left = stats[ordered[0],0]
        right = stats[ordered[-1],0]+stats[ordered[-1],2]
        top = min(stats[j,1] for j in group)
        bottom = max(stats[j,1]+stats[j,3] for j in group)
        points = [j for j,(x,dy,w,dh,area) in enumerate(stats[1:],1) if left < x < right
                  and max(w,dh)<=.4*h and abs(dy+dh-bottom)<=.20*h]
        if not points:
            continue
        mask = np.uint8(np.isin(labels,[*group,*points]))
        mask = cv2.dilate(mask,np.ones((3,3),np.uint8))
        line = np.where(mask,patch,255)[max(0,top-2):bottom+2,max(0,left-2):right+2]
        reads = []
        for size in (26,36):
            tile = cv2.resize(line,(round(line.shape[1]*size/line.shape[0]),size),interpolation=cv2.INTER_CUBIC)
            tile = cv2.copyMakeBorder(tile,3,3,4,4,cv2.BORDER_CONSTANT,value=255)
            result,_ = engine.text_recognizer([cv2.cvtColor(tile,cv2.COLOR_GRAY2BGR)])
            if result and result[0][1] >= .72:
                reads.append(NumericReading(result[0][0],"Цифры под засечкой на штриховке"))
        if (len(reads)==2 and reads[0]==reads[1] and re.fullmatch(r"\d{1,4}\.\d{1,2}",reads[0])
                and depth_matches_scale(reads[0],expected)):
            return reads[0]
    return None


def recover_depth(image, engine, well, scale, ink_threshold=216, *, try_grid=False, crossing_grid=False):
    """Найти засечку с подписью под ней и проверить глубину по соседним стволам."""
    x, y = well["mouth_px"]
    bx, by = well["bottom_px"]
    height, width = image.shape[:2]
    margin = max(30, round((height-y)*.12))
    left, right = max(0, x-margin), min(width, x+margin+1)
    top = min(height, y+20)
    zone = image[top:, left:right]
    if zone.shape[0] < 35:
        return
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    gray[np.ptp(zone, axis=2)>45] = 255
    ink = np.uint8(gray < ink_threshold)
    bars = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
    contours, _ = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ticks = []
    for a, b, w, h in map(cv2.boundingRect, contours):
        cx, cy = a+w//2, b+h//2
        if b<14 or b+24>=len(gray) or not (9<=w<=38 and h<=5):
            continue
        # У засечки ствол подходит сверху, а сразу под ней остаётся просвет до цифр.
        center = slice(max(0,cx-3), cx+4)
        stem = ink[b-14:b,center].any(axis=1).mean()
        continues = ink[b+h:b+h+4,center].any(axis=1).mean() > .5
        if continues and crossing_grid and scale:
            # Наклонный штрих может пересечь засечку у центра, но при удалении
            # ниже неё не продолжает ось. Подпись ещё проверяется по высотной шкале.
            continues = ink[b+h:b+h+8,cx-1:cx+2].any(axis=1).mean() > .65
        if stem < .75 or continues:
            continue
        true_x, true_y = cx+left, cy+top
        if abs(true_x-x) > max(18, (true_y-y)*.10):
            continue
        ticks.append((abs(true_x-bx)+.015*abs(true_y-by), cx, cy, w))
    ticks = sorted(ticks)[:12]
    for _, cx, cy, w in ticks:
        half = max(24, round(1.7*w))
        x1, x2 = max(0, cx-half), min(gray.shape[1], cx+half+1)
        label = gray[cy+3:min(len(gray), cy+max(28, 2*w)+4), x1:x2]
        nums = recognize_numbers(engine, image, (left+x1, top+cy+3, left+x2, top+cy+3+len(label)), "gray", min_scale=3)
        value, _ = closest_depth([n for n in nums if abs(n[1]-cx-left) < max(8,w*.75)], cy+top)
        if value is None:
            value = read_decimal_line(engine, label)
        expected = (cy+top-y)*scale if scale else None
        if crossing_grid and not depth_matches_scale(value,expected):
            value = printed_depth_on_grid(engine,label,expected)
        if not depth_matches_scale(value, expected):
            for ax,ay,aw,ah in offsets_below_tick(gray,cx,cy,w):
                value=read_header_line(engine,image,(ax+left,ay+top,aw,ah),False)
                if depth_matches_scale(value, expected):
                    break
        if not depth_matches_scale(value, expected) and scale:
            dx=max(50,4*w)
            numbers=recognize_numbers(engine,image,(cx+left-dx,cy+top+4,cx+left+dx,cy+top+max(36,3*w)),
                                      "gray",min_scale=2)
            options=[n for n in numbers if "." in n[0] and depth_matches_scale(n[0], expected)]
            if options:
                value=min(options,key=lambda n:abs(float(n[0])-expected))[0]
        if not depth_matches_scale(value, expected):
            continue
        well.update(depth_m=float(value), bottom_px=[int(left+cx), int(top+cy)])
        well["ocr_text"]["depth_m"] = value
        return

    if not try_grid or not scale or well.get("depth_m") is not None:
        return
    for _, cx, cy, w in ticks:
        cleaned = offsets_below_tick(gray, cx, cy, w, remove_grid=True)
        if not cleaned:
            continue
        original = set(offsets_below_tick(gray, cx, cy, w))
        expected = (cy+top-y)*scale
        for box in cleaned:
            if box in original:
                continue
            ax, ay, aw, ah = box
            value = read_header_line(engine, image, (ax+left, ay+top, aw, ah), False)
            if depth_matches_scale(value, expected):
                well.update(depth_m=float(value), bottom_px=[int(left+cx), int(top+cy)])
                well["ocr_text"]["depth_m"] = NumericReading(value.raw, "Строка под засечкой с отделением штрихов сетки")
                return


def read_offset_footer(image, engine, well, scale):
    """Re-read an inconsistent depth without clipping the first digit of an offset label."""
    x, y = well["bottom_px"]
    span = y - well["mouth_px"][1]
    expected = span * scale
    radius = max(40, min(100, round(span * .095)))
    readings = recognize_numbers(engine, image, (x-radius, y+3, x+radius+1, y+max(35, radius*.75)),
                                 "gray", min_scale=3)
    candidates = [(abs(y-pos_y), -score, value) for value, pos_x, pos_y, score in readings
                  if "." in value and float(value)>0 and abs(pos_x-x)<radius*.7
                  and abs(float(value)-expected)<=max(2,.15*expected)]
    if not candidates:
        return False
    value = min(candidates)[2]
    well["depth_m"] = float(value)
    well["ocr_text"]["depth_m"] = NumericReading(value.raw, "Расширенная рамка под забоем с проверкой масштаба")
    return True


def _read_depth_through_hatching(engine, gray):
    """Снять длинные наклонные штрихи и дважды прочитать десятичную строку под засечкой."""
    h, w = gray.shape
    strokes = cv2.HoughLinesP(np.uint8(gray < 150), 1, np.pi/180, max(15, h//2),
                              minLineLength=round(.88*h), maxLineGap=3)
    if strokes is None:
        return None
    mask = np.zeros_like(gray)
    for x1,y1,x2,y2 in strokes.reshape(-1,4):
        dy, dx = y2-y1, x2-x1
        if not (.4*abs(dy) <= abs(dx) <= 2.4*abs(dy) and min(y1,y2) < .18*h and max(y1,y2) > .82*h):
            continue
        slope = dx/dy
        cv2.line(mask, (round(x1-y1*slope),0), (round(x1+(h-1-y1)*slope),h-1), 255, max(1,min(3,round(.07*h))))
    if not mask.any():
        return None
    clean = cv2.inpaint(gray, mask, 2, cv2.INPAINT_TELEA)
    _,_,stats,_ = cv2.connectedComponentsWithStats(np.uint8(clean < 160))
    glyphs = [(x,y,x+b,y+a) for x,y,b,a,area in stats[1:]
              if max(6,.22*h) <= a <= .96*h and b <= a and area >= max(10,.16*b*a)
              and abs(x+b/2-w/2) < .38*w]
    if len(glyphs) < 2:
        return None
    left = min(g[0] for g in glyphs)
    top = min(g[1] for g in glyphs)
    right = max(g[2] for g in glyphs)
    bottom = max(g[3] for g in glyphs)
    size = bottom-top
    # Отдельная точка на базовой линии обязательна: штриховка может разделить единую цифру.
    if not any(left < x < right and max(a,b) <= .3*size and abs(y+a-bottom) <= max(3,.22*size)
               for x,y,b,a,_ in stats[1:]):
        return None
    word = clean[max(0,top-2):bottom+2,max(0,left-2):right+2]
    reads = []
    for label, height in ((word,24), (np.uint8(word >= 170)*255,30)):
        line = cv2.resize(label,(max(1,round(height*label.shape[1]/label.shape[0])),height),
                          interpolation=cv2.INTER_CUBIC)
        line = cv2.copyMakeBorder(line,3,3,4,4,cv2.BORDER_CONSTANT,value=255)
        result,_ = engine.text_recognizer([cv2.cvtColor(line,cv2.COLOR_GRAY2BGR)])
        if not result or result[0][1] < .68:
            return None
        value = NumericReading(result[0][0], "Двойное чтение подписи под засечкой на диагональной штриховке")
        if not re.fullmatch(r"\d{1,4}\.\d{1,2}",value) or float(value) <= 0:
            return None
        reads.append(value)
    return reads[0] if reads[0] == reads[1] else None


def _small_depth_at_tick(image, engine, tick):
    """Read a small decimal printed just below or beside the terminal bar."""
    x, y = map(round, tick)
    left, top = max(0,x-45), max(0,y-9)
    gray = image[top:y+29,left:x+46].max(axis=2)
    if min(gray.shape,default=0)<8:
        return None
    _,_,stats,_ = cv2.connectedComponentsWithStats(np.uint8(gray<155))
    boxes = [(int(a),int(b),int(w),int(h)) for a,b,w,h,_ in stats[1:]]
    digits = [(a,b,w,h) for a,b,w,h in boxes if 6<=h<=15 and .24*h<=w<=1.05*h
              and b+top>=y-4 and b+top<=y+14 and 0<a and a+w<len(gray[0])]
    words = {}
    for a,b,w,h in digits:
        # A detached decimal locates the baseline even in an off-centre
        # label. Join adjacent digit-sized strokes in their printed order.
        points = [px for px,py,pw,ph in boxes if max(pw,ph)<=.34*h and px+pw<=a
                  and a-px-pw<=.62*h and abs(py+ph-b-h)<=.32*h]
        for point in points:
            baseline = sorted(q for q in digits if abs(q[1]+q[3]-b-h)<=max(2,.27*h)
                              and abs(q[1]-b)<=max(2,.30*h))
            before = [q for q in baseline if q[0]+q[2]<=point and point-q[0]-q[2]<=.65*h]
            if not before:
                continue
            start = end = baseline.index(before[-1])
            while start and baseline[start][0]-(baseline[start-1][0]+baseline[start-1][2])<=.62*h:
                start -= 1
            after = baseline.index((a,b,w,h))
            if after != end+1:
                continue
            finish = after
            while finish+1<len(baseline) and baseline[finish+1][0]-(baseline[finish][0]+baseline[finish][2])<=.62*h:
                finish += 1
            nd, nf = end-start+1, finish-after+1
            if not (1<=nd<=4 and 1<=nf<=2):
                continue
            group = baseline[start:finish+1]
            x1,y1 = group[0][0],min(q[1] for q in group)
            x2,y2 = max(q[0]+q[2] for q in group),max(q[1]+q[3] for q in group)
            # A hatch touching just one digit can grow its contour below
            # the shared baseline of the neighbouring digits.
            y2 = min(y2, round(float(np.median([q[1]+q[3] for q in group])))+1)
            if not left+x1-2*h <= x <= left+x2+2*h:
                continue
            words[(x1,y1,x2,y2)] = (nd,nf)
    readings = set()
    for (x1,y1,x2,y2),(nd,nf) in words.items():
        word = gray[y1:y2,x1:x2]
        variants = [word, (np.minimum(word,200)*(255./200)).astype(np.uint8), np.uint8(word>155)*255]
        matches = []
        for variant in variants:
            line = cv2.resize(variant,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
            line = cv2.copyMakeBorder(line,4,4,5,5,cv2.BORDER_CONSTANT,value=255)
            result,_ = engine.text_recognizer([cv2.cvtColor(line,cv2.COLOR_GRAY2BGR)])
            if result and result[0][1]>=.65:
                value = NumericReading(result[0][0],"Десятичная подпись у засечки по контурам цифр")
                if re.fullmatch(rf"\d{{{nd}}}\.\d{{{nf}}}",value) and float(value)>0:
                    matches.append(value)
        readings.update(v for v in matches if matches.count(v)>=2)
    return readings.pop() if len(readings)==1 else None


def read_tick_depth(image, engine, tick, span):
    """Прочитать ближайшую подпись непосредственно под подтверждённой засечкой."""
    x, y = map(round, tick)
    half = max(28, min(85, round(span * .095)))
    below = max(25, min(66, round(half * .8)))
    readings = recognize_numbers(engine, image, (x-half, y+2, x+half+1, y+below+1), "gray", min_scale=3)
    centered = [r for r in readings if abs(r[1]-x) <= half*.65 and r[3] >= .78]
    value = closest_depth(centered, y)[0]
    if value is None:
        value = _small_depth_at_tick(image, engine, tick)
    patch = image[y+2:y+below+1,max(0,x-half):x+half+1]
    if value is None and min(patch.shape[:2]) >= 12:
        gray = patch.max(axis=2)
        gray[np.ptp(patch,axis=2) > 32] = 255
        # Сначала берём раздельно видимые цифры и десятичную точку около оси.
        center = min(x, half)
        reach = round(.68*half)
        value = printed_depth_on_grid(engine, gray[:,max(0,center-reach):center+reach+1], None)
        if value is None:
            value = _read_depth_through_hatching(engine, gray)
    return value


def align_to_tick(image, engine, well, tick):
    old_x, old_y = well["bottom_px"]
    x, y = tick
    if well["depth_m"] is None or abs(old_y-y)>6 or abs(old_x-x)>8:
        # Подпись, прочитанную под другой линией, нельзя переносить к новой засечке.
        value = read_tick_depth(image, engine, tick, y-well["mouth_px"][1])
        well["depth_m"] = float(value) if value is not None else None
        well["ocr_text"]["depth_m"] = value
    well["bottom_px"] = list(tick)
    well["bottom_tick_px"] = list(tick)


def contact_candidates(image, line, score_threshold=0.18):
    """Intersect the trunk with continuous neutral strokes supported on both sides."""
    x1, y1, x2, y2 = line
    height = y2 - y1
    if height < 12:
        return []
    radius = max(25, min(100, round(height*.12)))
    pad = round(radius*.8)+5
    left = max(0, min(x1,x2)-radius)
    right = min(image.shape[1], max(x1,x2)+radius+1)
    top = max(0,y1-pad)
    crop = image[top:min(image.shape[0],y2+pad+1),left:right]
    if not crop.size:
        return []
    light = crop.max(axis=2)
    # Локальный контраст сохраняет тонкие серые границы на цветной заливке.
    ink = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((9,1),np.uint8)).astype(np.float32)/255
    ink[np.ptp(crop,axis=2)>=40] = 0
    rows = np.arange(height+1,dtype=np.float32)[:,None]
    trunk_x = np.rint(x1-left+rows*(x2-x1)/height)
    strip_y = rows+(y1-top)
    side_scores = []
    for sign in (-1,1):
        dx = sign*np.arange(5,radius+1,dtype=np.float32)
        map_x = trunk_x+dx
        strongest = np.zeros(height+1,np.float32)
        # У границы может меняться наклон при пересечении ствола.
        for slope in np.arange(-.8,.81,1/radius,dtype=np.float32):
            samples = cv2.remap(ink,map_x,strip_y+slope*dx,cv2.INTER_LINEAR)
            strength = .35*samples[:,:22].mean(axis=1)+.65*samples.mean(axis=1)
            np.maximum(strongest,strength,out=strongest)
        side_scores.append(strongest)
    a,b = side_scores
    score = .35*np.maximum(a,b)+.65*np.minimum(a,b)
    local_max = cv2.dilate(score[:,None],np.ones((5,1),np.uint8)).ravel()
    peaks = np.flatnonzero((score==local_max)&(score>=score_threshold))
    # У однотонной толстой линии несколько соседних строк могут иметь один максимум.
    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1) if peaks.size else []
    result = []
    for group in groups:
        peak = int((group[0] + group[-1]) // 2)
        if peak<4 or peak>height-4 or (result and peak+y1-result[-1]<2):
            continue
        # При сходном контрасте с двух сторон измеряем центр штриха. Односторонняя
        # помеха каротажа может растянуть полосу поддержки, оставляем верхний край.
        target = .8*score[peak]
        k = peak
        while k>peak-3 and score[k-1]>=target:
            k-=1
        delta = (score[k]-target)/max(1e-6,float(score[k]-score[k-1]))
        position = k - np.clip(delta, 0, 1)
        if abs(a[peak] - b[peak]) <= .05:
            j = peak
            while j < peak+3 and score[j+1] >= target:
                j += 1
            lower = j + np.clip((score[j]-target)/max(1e-6, float(score[j]-score[j+1])), 0, 1)
            position = (position + lower)/2
        result.append(round(float(y1+position),1))
    return result


def label_candidates(image, known, glyph_gap=8):
    """Locate aligned text rows in the upper part of a selected profile."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    ink = cv2.inRange(gray[:max(1, round(height*.52))], 0, 170)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, glyph_gap), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    words = []
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if 5 <= h <= 55 and 1.05*h <= w <= 9*h and w >= 10:
            words.append((x+w/2,y+h/2,w,h, (x,y,w,h)))
    for x,y,w,h,lower in sorted(words, key=lambda a:a[1]):
        if w<1.8*h:
            continue
        if any(abs(x-k)<max(18,w*.5) for k in known):
            continue
        upper = [r for r in words if .7*h < y-r[1] < 3*h and abs(r[0]-x)<max(5,w*.22)]
        if upper:
            head = max(upper,key=lambda a:a[1])
            if glyph_gap>8:
                # У более крупных цифр пропуск вокруг десятичной точки шире.
                # Подчёркивание номера отличает пару от штрихов и отметок горизонтов.
                if h<glyph_gap or h>2.5*glyph_gap:
                    continue
                hx,hy,hw,hh=head[4]
                below=ink[hy+hh//2:hy+hh+max(4,hh//3),hx:hx+hw]
                if not below.size or np.max(np.count_nonzero(below,axis=1))<.70*hw:
                    continue
            yield (round(x),round(y),round(max(w,head[2])),round(y-head[1]+h),head[4],lower)


def read_header_line(engine,image,box,identifier):
    x,y,w,h=box
    gray=cv2.cvtColor(image[max(0,y-1):y+h+1, max(0,x-3):x+w+3],cv2.COLOR_BGR2GRAY)
    if identifier:
        # Номер напечатан над чертой, которая иногда сливается с цифрами при OCR.
        bars=np.flatnonzero((gray<165).sum(axis=1)>.72*w)
        bars=bars[bars>=len(gray)*.58]
        if len(bars):
            gray=gray[:bars[0]]
    if not gray.size:
        return None
    norm=cv2.resize(gray,(max(1,round(gray.shape[1]*25/len(gray))),25),interpolation=cv2.INTER_CUBIC)
    norm=cv2.copyMakeBorder(norm,2,2,6,6,cv2.BORDER_CONSTANT,value=255)
    result,_=engine(norm)
    pattern = r"\d{2,8}[A-Za-zА-Яа-яЁё]{0,5}" if identifier else r"-?\d{1,5}\.\d{1,3}"
    for _,text,score in result or ():
        value=NumericReading(text, "Строка над подчёркиванием" if identifier else "Отдельная десятичная строка")
        if float(score)>=.55 and re.fullmatch(pattern,value):
            return value
    return None


def trace_labeled_trunk(image,box):
    """Trace a faint neutral line below the printed elevation across gaps in its ink."""
    bx,by,bw,bh=box
    x=round(bx+bw/2)
    y=by+bh
    height,width=image.shape[:2]
    ys=np.arange(y+2,height,3)
    block=max(5,round(bh/2))
    count=len(ys)//block
    if count<5:
        return None
    ys=ys[:count*block]
    shifts=np.arange(-max(10,bw//3),max(10,bw//3)+1,2)
    margin=round(.16*(height-y))+int(shifts[-1])+6
    left,right=max(0,x-margin),min(width,x+margin+1)
    strip=image[y:,left:right]
    gray=strip.max(axis=2)
    strength=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((1,9),np.uint8))
    strength[np.ptp(strip,axis=2)>45]=0
    ink=cv2.dilate(np.uint8(strength>16),np.ones((1,5),np.uint8))
    best=None
    for slope in np.arange(-.15,.151,min(.008,2/len(strip))):
        centers=x-left+np.rint((ys-y)*slope).astype(int)
        xs=centers[:,None]+shifts
        samples=ink[ys[:,None]-y,np.clip(xs,0,right-left-1)]*((xs>=0)&(xs<right-left))
        density=samples.reshape(count,block,-1).mean(axis=1)
        active=density>.52
        for col in np.flatnonzero(active[:4].any(axis=0)):
            start=np.flatnonzero(active[:4,col])[0]
            gaps=np.flatnonzero(~active[start:-1,col]&~active[start+1:,col])
            end=int(start+gaps[0]) if len(gaps) else count
            while end>start and not active[end-1,col]:
                end-=1
            if end-start<4:
                continue
            segment=samples[start*block:end*block,col]
            rank=segment.sum()-abs(shifts[col])*.15
            if best is None or rank>best[0]:
                painted=np.flatnonzero(segment)+start*block
                first,last=painted[0],painted[-1]
                best=(rank,(int(xs[first,col]+left),int(ys[first]),int(xs[last,col]+left),int(ys[last])))
    if best is None or best[1][3]-best[1][1]<max(60,bh*5):
        return None
    return best[1]


def marked_header(image, engine, x, y, h):
    """Read two vertically ordered labels above one physical collar, even on crowded sections."""
    for half, rise in ((max(24, 3*h), max(49, 6*h)), (max(34, 4*h), max(65, 8*h))):
        readings = recognize_numbers(engine, image, (x-half, y-rise, x+half+1, y-max(8, h)),
                                     "gray", allow_suffix=True, min_scale=3)
        pairs = []
        for number, nx, ny, ns in readings:
            if not re.fullmatch(r"\d{2,8}[A-Za-zА-Яа-яЁё]{0,5}", number):
                continue
            for elevation, ex, ey, es in readings:
                gap = ey-ny
                if ("." not in elevation or not max(4, .45*h) <= gap <= max(18, 3*h)
                        or max(abs(nx-x), abs(ex-x)) > max(12, 1.4*h)
                        or abs(nx-ex) > max(5, .8*h)):
                    continue
                cost = (abs(nx-x) + abs(ex-x) + abs(nx-ex)) / max(1,h) + 2-ns-es
                pairs.append((cost, number, elevation, nx, ny, gap))
        if not pairs:
            continue
        cost, number, elevation, nx, ny, gap = min(pairs)
        if not number.isdigit():
            # Underlines often turn a final zero into a Q. Read the actual line a
            # second time, trimming its underline. Keep genuine alphanumeric IDs.
            hh = max(3, round(.36*gap))
            hw = max(12, round(1.12*gap*len(number)/4))
            second = read_header_line(engine,image,(round(nx)-hw,round(ny)-hh,2*hw+1,2*hh+1),True)
            if (second and second.isdigit() and len(second) == len(number)
                    and number[:-1] == second[:-1] and number[-1:].upper() in {"Q","O","О"}
                    and second[-1:] == "0"):
                number = second
        return cost, number, elevation
    return None


def recover_marked_wells(image, engine, wells):
    """Use triangular collars as independent anchors for aligned labels and sustained shafts."""
    claimed = set()
    for x, y, h in collar_markers(image, with_height=True):
        pair = marked_header(image,engine,x,y,h)
        if pair is None:
            continue
        _, number, elevation = pair
        # A second triangular hole immediately below a real collar may still
        # see the same header. A repeated number at another x or in another
        # drawing is allowed, as are two nearby wells of equal elevation.
        if any(wells[i]["number"] == number and abs(x-wells[i]["_confirmed_collar"][0]) <= max(12,h)
               and abs(y-wells[i]["_confirmed_collar"][1]) <= max(45,5*h) for i in claimed):
            continue
        existing = [(abs(wx-x)*3 + abs(wy-y), i) for i, well in enumerate(wells)
                    for wx,wy in [well["mouth_px"]]
                    if i not in claimed and abs(wx-x) <= max(12,h)
                    and abs(wy-y) <= max(65,6*h)]
        if existing:
            _, idx = min(existing)
            well = wells[idx]
            old = well["number"]
            if (old != number and number.isdigit() and old[:-1] == number[:-1]
                    and old[-1:].upper() in {"Q","O","О"} and number.endswith("0")
                    and float(elevation) == well["elevation_m"]):
                well["number"] = well["ocr_text"]["number"] = number
            if well["number"] != number and float(elevation) != well["elevation_m"]:
                continue
        else:
            # Seed the search on the marker, independently of the adjacent bore.
            trace = trace_labeled_trunk(image,(x-12,y-h,24,h-1))
            if trace is None or abs(trace[0]-x)>max(11,1.3*h):
                continue
            well = well_labels(engine,image,(x,y,trace[2],trace[3]),header_pair=pair)
            idx = len(wells)
            wells.append(well)
        well["_confirmed_collar"] = [x,y]
        if well["number"] == number and well["elevation_m"] == float(elevation):
            well["header_anchor"] = "Номер и отметка над треугольником устья и непрерывным стволом"
        claimed.add(idx)


def recover_by_label(image, engine, wells, lines):
    known=[v["mouth_px"][0] for v in wells]
    candidates=(pair for gap in (8,13,22) for pair in label_candidates(image,known,gap))
    for x,y,w,h,upper,lower in candidates:
        nearby=[]
        for line in lines:
            a,b,c,d=line
            projected=a+(y-b)*(c-a)/(d-b)
            if abs(projected-x)<max(14,w*.4) and d>y+h and b>=y-h and b<y+max(120,h*4):
                nearby.append(line)
        pair=None
        if nearby:
            box=(x-w,y-h*1.6,x+w,y+h*.55)
            header=recognize_numbers(engine,image,box,"gray",True,2)
            pair=choose_header(header,x,max(100,w*4))
        if pair is None:
            elevation=read_header_line(engine,image,lower,False)
            if elevation is None:
                continue
            number=read_header_line(engine,image,upper,True)
            if number is None:
                continue
            pair=(0.,number,elevation)
        if not nearby or max(d-b for a,b,c,d in nearby)<image.shape[0]*.35:
            trace=trace_labeled_trunk(image,lower)
            if trace:
                nearby.append(trace)
        if not nearby:
            continue
        a,b,c,d=max(nearby,key=lambda l:l[3]-l[1])
        # A long stroke can begin below the mouth; use the OCR label to restrict its top.
        top=min(b,round(y+h))
        well=well_labels(engine,image,(a,top,c,d),header_pair=pair)
        well["header_anchor"] = "Две совмещённые строки над осью ствола"
        wells.append(well)
        known.append(x)


def detect_profile(image, engine, bounds=None):
    """Return labels in original image coordinates for one explicitly selected profile."""
    height, width = image.shape[:2]
    left, top, right, bottom = bounds or (0, 0, width, height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Границы профиля должны находиться внутри растра.")
    crop = image[top:bottom, left:right]
    wells = []
    candidate_image = without_tables(crop)
    profile_image = Image.fromarray(cv2.cvtColor(candidate_image, cv2.COLOR_BGR2RGB))
    trunks = detect_trunks(profile_image, min_length_frac=0.10)
    lines = [(t.x, t.top, t.x_at(t.bottom), t.bottom) for t in trunks]
    lines.extend(inclined_candidates(candidate_image))
    checked = []
    for line in sorted(lines, key=lambda candidate: candidate[3] - candidate[1], reverse=True):
        if any(overlaps(line, previous) for previous in checked):
            continue
        checked.append(line)
        well = well_labels(engine, candidate_image, line)
        if well is None:
            continue
        if any((well["number"] == other["number"] or well["elevation_m"] == other["elevation_m"])
               and abs(line[0] - other["mouth_px"][0]) < 45
               and abs(line[1] - other["mouth_px"][1]) < 45
               for other in wells):
            continue
        wells.append(well)
    recover_by_label(candidate_image, engine, wells, lines)
    recover_marked_wells(candidate_image, engine, wells)
    for well in wells:
        initial_bottom = well["bottom_px"]
        refine_symbols(crop,engine,well)
        tick = well.get("bottom_tick_px") or terminal_tick(crop, well["mouth_px"], initial_bottom)
        if tick is None and well["bottom_px"] != initial_bottom:
            tick = terminal_tick(crop, well["mouth_px"], well["bottom_px"])
        if tick is not None:
            align_to_tick(crop, engine, well, tick)
    scales = [w["depth_m"]/(w["bottom_px"][1]-w["mouth_px"][1]) for w in wells if w["depth_m"]]
    scale = float(np.median(scales)) if scales else None
    supported_scale = scale is not None and sum(abs(s-scale) <= .05*scale for s in scales) >= 2
    for well in wells:
        vertical_span=well["bottom_px"][1]-well["mouth_px"][1]
        suspect=scale is not None and len(scales)>=3 and well["depth_m"] is not None and abs(well["depth_m"]-vertical_span*scale)>.20*vertical_span*scale
        if suspect and read_offset_footer(crop,engine,well,scale):
            suspect=False
        if well["depth_m"] is None or suspect:
            recover_depth(crop, engine, well, scale)
        if well["depth_m"] is None:
            # На тёмных засечках светлый ореол может объединить штрих с соседней подписью.
            recover_depth(crop, engine, well, scale, ink_threshold=170, try_grid=supported_scale)
        fallback = well.pop("_unlabeled_tick", None)
        tick = well.get("bottom_tick_px")
        if tick is None:
            tick = terminal_tick(crop, well["mouth_px"], well["bottom_px"])
        if tick is None and fallback is not None and well.get("depth_m") is None:
            # A plausible bar without a depth stays provisional. Calibration
            # can still search for a different endpoint using signed horizons.
            well["bottom_px"] = fallback
        if tick is not None and (list(tick) != well["bottom_px"] or "bottom_tick_px" not in well):
            align_to_tick(crop, engine, well, tick)
        recover_water(crop, engine, well)
        contacts=contact_candidates(crop,(*well["mouth_px"],*well["bottom_px"]))
        well["contact_candidates_px"] = [round(y + top, 1) for y in contacts]
        for field in ("mouth_px", "bottom_px", "surface_marker_px", "bottom_tick_px"):
            if field in well:
                x, y = well[field]
                well[field] = [x + left, y + top]
        if well["water_label_y"] is not None:
            well["water_label_y"] += top
        well["ocr_evidence"] = {
            key: {"raw_text": value.raw, "normalized": str(value), "method": value.method}
            for key, value in well["ocr_text"].items() if isinstance(value, NumericReading)
        }
        anchor = well.pop("header_anchor", "Подпись над найденным линейным стволом")
        for key in ("number", "elevation_m"):
            if key in well["ocr_evidence"]:
                well["ocr_evidence"][key]["geometry"] = anchor
        well["number"] = str(well["number"])
        well["ocr_text"] = {key: str(value) if value is not None else None for key, value in well["ocr_text"].items()}
    return sorted(wells, key=lambda well: well["mouth_px"][0])


def write_overlay(path, image, profiles):
    from section_ore import ORE_COLORS, iter_ore_intervals
    from section_water_level import resolve_water_level
    overlay = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 2200))
    for profile in profiles:
        if profile["bounds_px"]:
            x1, y1, x2, y2 = profile["bounds_px"]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (165, 100, 25), thickness)
        for well in profile["wells"]:
            x1, y1 = well["mouth_px"]
            x2, y2 = well["bottom_px"]
            cv2.line(overlay, (x1, y1), (x2, y2), (225, 125, 20), thickness)
            if well.get("bottom_tick_px") == well["bottom_px"] or well.get("geometry_reviewed"):
                cv2.line(overlay,(x2-4*thickness,y2),(x2+4*thickness,y2),(100,90,10),thickness)
            # После интерпретации показываем тот же набор подошв, что и в Excel.
            if well.get("interpretation") or well.get("contacts") or "bottom_interval" in well:
                markers = [row["y"] for row in well.get("contacts", [])]
            else:
                markers = well.get("contact_candidates_px", [])
            for y in markers:
                x = round(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
                cv2.circle(overlay, (x, round(y)), thickness * 3, (20, 140, 240), thickness)
            for ore in iter_ore_intervals(well, profile.get("vertical_m_per_px")):
                if ore.top_y_px is None or ore.bottom_y_px is None or y2 <= y1:
                    continue
                color = tuple(bytes.fromhex(ORE_COLORS[ore.category][1:])[::-1])
                points = [(round(x1+(y-y1)*(x2-x1)/(y2-y1))+4*thickness, round(y))
                          for y in (ore.top_y_px, ore.bottom_y_px)]
                cv2.line(overlay, *points, color, 2*thickness)
                for x, y in points:
                    cv2.line(overlay, (x-2*thickness,y), (x+2*thickness,y), color, thickness)
            water = resolve_water_level(well, profile.get("vertical_m_per_px"))
            if water.point_px:
                center = tuple(round(v) for v in water.point_px)
                cv2.circle(overlay, center, thickness * 3, (255,255,255), thickness+1)
                cv2.circle(overlay, center, thickness * 2, (150,95,0), thickness)
    success, data = cv2.imencode(".png", overlay)
    if not success:
        raise ValueError("Не удалось сформировать наложение.")
    Path(path).write_bytes(data.tobytes())
