"""Проверка пересечений ствола с протяжённым штрихом на геологическом разрезе."""

import cv2
import numpy as np


def _label_interiors(crop):
    # Цветные рамки подписей могут закрыть участок границы. Внутренний контур
    # рамки прямоугольный даже у подписи, соединённой выноской со стволом.
    colored = np.uint8(np.ptp(crop,axis=2) > 40)
    closed = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(colored.shape,np.uint8)
    for i,contour in enumerate(contours):
        x,y,w,h = cv2.boundingRect(contour)
        if (hierarchy[0,i,3] >= 0 and h >= 10 and .45*h < w < 15*h
                and cv2.contourArea(contour) >= .84*w*h):
            mask[max(0,y-3):y+h+3,max(0,x-3):x+w+3] = 1
    return mask


def _side_trace(strength, occluded, x, y, dx, offsets, slopes, gap):
    # Каждая строка remap — луч от одного возможного пересечения при одном наклоне.
    xs = x + dx[None, None, :]
    ys = y + offsets[:, None, None] + slopes[None, :, None] * dx
    xs = np.broadcast_to(xs, ys.shape).reshape(-1,len(dx)).astype(np.float32)
    ys = ys.reshape(xs.shape).astype(np.float32)
    values = cv2.remap(strength, xs, ys, cv2.INTER_LINEAR)
    support = np.uint8(values > .075)
    # Допускаем разрыв пера в несколько пикселей, как у пунктирной границы.
    # Регулярные длинные пробелы между знаками штриховки остаются.
    closed = cv2.morphologyEx(support, cv2.MORPH_CLOSE, np.ones((1,gap),np.uint8))
    half = len(dx)//2
    if occluded is None:
        visible_enough = np.ones(len(values), bool)
        extent = closed.mean(axis=1)
        balance = np.minimum(closed[:,:half].mean(axis=1), closed[:,half:].mean(axis=1))
        contrast = np.minimum(values, .85).mean(axis=1)
    else:
        visible = 1-cv2.remap(occluded, xs, ys, cv2.INTER_NEAREST)
        count = visible.sum(axis=1)
        visible_enough = count >= max(14, .30*len(dx))
        ink = visible*closed
        extent = ink.sum(axis=1) / np.maximum(1,count)
        extent[count < max(14,.22*len(dx))] = 0.
        n1, n2 = visible[:,:half].sum(axis=1), visible[:,half:].sum(axis=1)
        near = np.where(n1>=10, ink[:,:half].sum(axis=1)/np.maximum(1,n1), extent)
        far = np.where(n2>=10, ink[:,half:].sum(axis=1)/np.maximum(1,n2), extent)
        balance = np.minimum(near,far)
        contrast = (np.minimum(values,.85)*visible).sum(axis=1)/np.maximum(1,count)
    trace = .6*extent + .4*balance
    merit = (.81*trace + .19*contrast).reshape(len(offsets),len(slopes))
    best = merit.argmax(axis=1)
    rows = np.arange(len(offsets))
    return (trace.reshape(merit.shape)[rows,best], contrast.reshape(merit.shape)[rows,best],
            visible_enough.reshape(merit.shape)[rows,best])


def _datum_mask(well, left, top, shape):
    """Пиксели подписанных высотных горизонталей в координатах вырезки."""
    mask = np.zeros(shape, np.uint8)
    for anchor in well.get("height_references", []):
        x1, y1, x2, y2 = anchor["line_px"]
        if x1 >= x2:
            continue
        columns = np.arange(max(0, int(np.ceil(x1-left))), min(shape[1], int(x2-left)+1))
        y = y1 + (columns+left-x1)*(y2-y1)/(x2-x1)-top
        for offset in range(-2,3):
            rows = np.rint(y).astype(int) + offset
            valid = (rows >= 0) & (rows < shape[0]) & (np.abs(rows-y) <= 1.6)
            mask[rows[valid],columns[valid]] = 1
    return mask


def _crossing_signal(ink, x, y, offsets, reach, *, both_sides=False):
    # У искривлённой границы касательная на удалении смещается относительно ствола.
    # Уточняем центр пересечения по общему наклону на коротком отрезке вокруг оси.
    dx = np.arange(4, min(32, max(12, reach//5)), dtype=np.float32)
    if x < dx[-1] or x+dx[-1] >= ink.shape[1]:
        return np.zeros(len(offsets))
    dx = np.r_[-dx[::-1], dx]
    slopes = np.arange(-.85,.86,.04,dtype=np.float32)
    yy = y + offsets[:, None, None] + slopes[None,:,None]*dx
    xx = np.broadcast_to(x+dx,yy.shape).reshape(-1,len(dx)).astype(np.float32)
    values = cv2.remap(ink,xx,yy.reshape(xx.shape).astype(np.float32),cv2.INTER_LINEAR)
    left, right = np.split(np.minimum(values,.80),2,axis=1)
    a,b = left.mean(axis=1),right.mean(axis=1)
    if both_sides:
        return np.minimum(a,b).reshape(len(offsets),-1).max(axis=1)
    return (.65*np.minimum(a,b)+.35*np.maximum(a,b)).reshape(len(offsets),-1).max(axis=1)


def _short_boundary(ink, blocked, x, y, offsets, reach):
    """Проверить контакт у соседнего ствола или края, где дальняя трасса прерывается."""
    # Справа от оси бывает каротаж. Требуем сплошной штрих на одном фланге
    # и независимое продолжение на другом, оставляя небольшие разрывы пера.
    traces, weights = [], []
    for sign, fraction in ((-1, .37), (1, .26)):
        length = min(60, round(reach * fraction))
        if length < 20 or not 0 <= x + sign * length < ink.shape[1]:
            return None
        dx = sign * np.arange(4, length + 1, dtype=np.float32)
        slopes = np.arange(-.85, .86, 1/length, dtype=np.float32)
        trace, strength, visible = _side_trace(ink, blocked, x, y, dx, offsets, slopes, 2)
        traces.append(np.where(visible, trace, 0))
        weights.append(strength)
    strong, weak = np.max(traces, axis=0), np.min(traces, axis=0)
    valid = (strong >= .98) & (weak >= .80)
    if not valid.any():
        return None
    local = _crossing_signal(ink, x, y, offsets, reach, both_sides=True)
    return np.where(valid, (.4 + np.mean(weights, axis=0)) * (weak + local), 0.)


def traced_floors(image, well, candidates):
    """Вернуть пересечения, поддержанные линией за пределами ближайших знаков."""
    x1, top = well["mouth_px"]
    x2, bottom = well["bottom_px"]
    height, width = image.shape[:2]
    span = bottom-top
    if not candidates or span < 12:
        return []
    reach = round(np.clip(min(.40*span, .04*width), 34, 180))
    pad = reach + 100
    l, r = max(0, int(min(x1,x2))-pad), min(width, int(max(x1,x2))+pad+1)
    t, b = max(0, int(top)-pad), min(height, int(bottom)+pad+1)
    crop = image[t:b,l:r]
    occluded = _label_interiors(crop)
    light = crop.max(axis=2)
    contrast = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((11,1),np.uint8))
    ink = contrast.astype(np.float32) / 255.
    ink[(np.ptp(crop,axis=2) > 46) & (light > 115)] = 0.
    # Убираем только черту шкалы. Геологическая граница может пересекать её
    # у самого ствола и продолжаться под другим наклоном с обеих сторон.
    datum = _datum_mask(well, l, t, ink.shape)
    ink[datum != 0] = 0
    occluded |= datum
    if not occluded.any():
        occluded = None
    offsets = np.arange(-3.5, 3.51, .5, dtype=np.float32)
    slopes = np.arange(-.85, .86, 1.25/reach, dtype=np.float32)
    gap = max(4, round(.045*reach))
    accepted = []
    for candidate in sorted(set(candidates)):
        if not top+2 < candidate < bottom-2:
            continue
        x = x1 + (candidate-top)*(x2-x1)/span
        blocked = occluded
        band = int(.86*reach)+6
        row = round(candidate)-t
        if blocked is not None and not blocked[max(0,row-band):row+band+1].any():
            blocked = None
        sides, strengths, corroborated = [], [], []
        for sign, room in ((-1,x), (1,width-1-x)):
            length = min(reach, int(room))
            if length < 24:
                continue
            dx = sign*np.arange(5, length+1, dtype=np.float32)
            trace, weight, visible = _side_trace(ink, blocked, x-l, candidate-t, dx, offsets, slopes, gap)
            sides.append(trace)
            strengths.append(weight)
            # Кривая каротажа часто проходит целиком с одной стороны скважины.
            # Учитываем встречный штрих, когда он доступен за пределами подписи.
            corroborated.append(~visible | (trace >= 1/3))
        if not sides:
            continue
        strong, weak = np.max(sides,axis=0), np.min(sides,axis=0)
        support = .72*strong + .28*weak
        signal = np.max(strengths,axis=0)
        distant = (strong >= .83) & (support >= .71)
        valid = distant & np.logical_and.reduce(corroborated)
        if distant.any() and not valid.any() and len(sides)==2:
            # У выклинивающейся линзы или изгиба одна касательная короткая.
            # На малом отрезке штрих должен читаться по обе стороны оси.
            radius = min(32, max(12, reach//5), int(x), int(width-1-x))
            short = np.arange(4, radius+1, dtype=np.float32)
            near_slopes = np.arange(-.85,.86,1/radius,dtype=np.float32)
            local_support = []
            for sign in (-1,1):
                traced, strength, visible = _side_trace(ink, blocked, x-l, candidate-t, sign*short,
                                                        offsets, near_slopes, gap)
                local_support.append(visible & (traced >= 2/3) & (strength >= .12))
            valid = distant & np.logical_and.reduce(local_support)
        if valid.any():
            far_score = np.where(valid, support * (.35+signal), 0.)
        else:
            far_score = _short_boundary(ink, blocked, x-l, candidate-t, offsets, reach)
            if far_score is None:
                continue
        # Допускаем изгиб до трёх пикселей между дальним штрихом и осью.
        nearby = cv2.dilate(far_score[:,None],np.ones((13,1),np.uint8)).ravel()
        local = _crossing_signal(ink, x-l, candidate-t, offsets, reach)
        if local.max() >= .10:
            score = nearby*(.16+local) + .08*far_score
        else:
            score = far_score
        peak = int(score.argmax())
        # Центр соседних равноценных рядов у толстой линии, без смещения к кромке.
        first = last = peak
        while first and score[first-1] >= .91*score[peak]:
            first -= 1
        while last+1 < len(offsets) and score[last+1] >= .91*score[peak]:
            last += 1
        shift = np.average(offsets[first:last+1], weights=score[first:last+1])
        center = round(float(candidate+shift),1)
        if top+3 < center < bottom-2:
            accepted.append((center, float(score[peak])))
    result = []
    for center, value in sorted(accepted):
        if result and center-result[-1][0] <= 2.5:
            if value > result[-1][1]:
                result[-1] = (center,value)
        else:
            result.append((center,value))
    return [center for center,_ in result]


def _follow_line(contrast, x, y, stop):
    """Проследить границу от оси по последовательным коротким касательным."""
    direction = 1 if stop >= x else -1
    columns = np.arange(x, stop+direction, direction)
    centers = np.empty(len(columns), np.float32)
    slope = 0.
    for i in range(0,len(columns),24):
        xs = columns[i:i+24]
        dx = xs-xs[0]
        shifts = np.arange(-2,2.1,.5) if i else np.arange(-1,1.1,.5)
        slopes = np.linspace(-.9,.9,37)
        ys = y + shifts[:,None,None] + slopes[None,:,None]*dx
        yy = np.rint(ys).astype(int).clip(0,contrast.shape[0]-1)
        ink = contrast[yy,xs]
        merit = np.minimum(ink,.7).mean(axis=-1)
        merit -= .024*np.abs(slopes-slope) + .014*np.abs(shifts[:,None])
        a,b = np.unravel_index(merit.argmax(),merit.shape)
        if merit[a,b] > .055:
            y += shifts[a]
            slope = slopes[b]
        centers[i:i+len(xs)] = y+slope*dx
        y += len(xs)*direction*slope
    return columns, centers


def _colored_annotations(crop, light):
    """Маска цветных линий с учётом локальной окраски бумаги или пласта."""
    colorful = (np.ptp(crop,axis=2)>45) & (light>115)
    if not colorful.any():
        return colorful
    # Чёрная краска на светло-жёлтой заливке часто остаётся жёлтой в RGB.
    # Если все каналы затемнены относительно локального фона пропорционально,
    # штрих сохраняется. Синие, красные и зелёные линии меняют соотношение каналов.
    background = cv2.morphologyEx(crop,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
    toned = (np.ptp(background,axis=2)>28) & (background.min(axis=2)>145) & colorful
    if toned.any():
        proportion = crop[toned].astype(np.float32)/background[toned]
        colorful[toned] = np.ptp(proportion,axis=1)>=.13
    return colorful


def interval_ornament(image, well, start, end):
    """Выделить видимую штриховку между контурами по обе стороны ствола без растяжения знаков."""
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    x_at = lambda y: round(mx+(bx-mx)*(y-my)/(by-my))
    xa, xb = x_at(start), x_at(end)
    reach = round(np.clip(image.shape[1]*.065,80,330))
    # В мощном слое есть место для прямоугольника внутри пласта. Сохраняем
    # непрерывную сетку мелких знаков и выбираем сторону без каротажной кривой.
    if end-start >= .55*reach:
        x = x_at((start+end)/2)
        margin = .18*(end-start)
        t, b = max(0,round(start+margin)), min(image.shape[0],round(end-margin))
        patch_width = max(190,round(.72*reach))
        left, right = max(0,x-patch_width),max(0,x-6)
        if right-left < 30:
            left,right = min(image.shape[1],x+6),min(image.shape[1],x+patch_width)
        if right>left and b>t:
            return image[t:b,left:right], [left,t,right,b]
    l, r = max(0,min(xa,xb)-reach), min(image.shape[1],max(xa,xb)+reach+1)
    t, b = max(0,int(start)-reach), min(image.shape[0],int(end)+reach+2)
    crop = image[t:b,l:r]
    light = crop.max(axis=2)
    contrast = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((13,1),np.uint8)).astype(np.float32)/255
    bright_ink = _colored_annotations(crop,light)
    contrast[bright_ink] = 0
    bounds = []
    for y,x in ((start,xa-l),(end,xb-l)):
        line = np.empty(r-l,np.float32)
        for stop in (0,r-l-1):
            xs,centers = _follow_line(contrast,x,y-t,stop)
            line[xs] = centers
        bounds.append(line)
    upper, lower = bounds
    ys,xs = np.ogrid[:b-t,:r-l]
    margin = min(3.,.14*(end-start))
    interior = (ys > upper+margin) & (ys < lower-margin)
    axis = mx+(bx-mx)*(ys+t-my)/(by-my)-l
    # Справа около ствола обычно проходят каротажные кривые.
    interior &= (xs < axis-6) | (xs > axis+max(18,.17*reach))
    interior &= _label_interiors(crop)==0
    if not interior.any():
        return np.full((1,1,3),255,np.uint8), [l,t,l+1,t+1]
    # Выравнивание фона сохраняет нейтральные знаки на цветной заливке и исключает цветные контуры.
    gray = cv2.morphologyEx(light,cv2.MORPH_BLACKHAT,np.ones((13,13),np.uint8))
    gray[bright_ink] = 0
    # Длинный штрих, пересекающий край вырезки, принадлежит соседнему слою,
    # стволу или разметке. Сами маленькие обрезанные знаки остаются.
    gray[~interior] = 0
    count,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(gray>17))
    edge = interior & (cv2.erode(interior.astype(np.uint8),np.ones((3,3),np.uint8))==0)
    touching = np.unique(labels[edge])
    long = np.maximum(stats[:,cv2.CC_STAT_WIDTH],stats[:,cv2.CC_STAT_HEIGHT]) > max(34,.20*reach)
    drop = np.zeros(count,bool)
    drop[touching] = long[touching]
    gray[drop[labels]] = 0
    active_y = np.flatnonzero(interior.any(axis=1))
    first, last = active_y[0],active_y[-1]+1
    return cv2.cvtColor(255-gray[first:last],cv2.COLOR_GRAY2BGR), [l,int(t+first),r,int(t+last)]


def nearby_hatch_axes(image_width,wells):
    """Близкие стволы одного профиля, на которых соседние кривые попадают в окно породы."""
    limit=min(85,max(26,.017*image_width))
    for well in wells:
        neighbors=[]
        mx,my=well["mouth_px"]
        bx,by=well["bottom_px"]
        for other in wells:
            if other is well:
                continue
            x,y=other["mouth_px"]
            x2,y2=other["bottom_px"]
            t,b=max(my,y),min(by,y2)
            if b<=t:
                continue
            middle=(t+b)/2
            distance=x+(x2-x)*(middle-y)/(y2-y)-mx-(bx-mx)*(middle-my)/(by-my)
            if abs(distance)<=limit:
                neighbors.append([x,y,x2,y2])
        if neighbors:
            well["hatch_neighbor_axes_px"]=sorted(neighbors)
        else:
            well.pop("hatch_neighbor_axes_px",None)


def crowded_ornament(image,well,start,end):
    """Локальный левый фланг пары. Обе границы прослеживаются от её настоящего ствола."""
    mx,my=well["mouth_px"]
    bx,by=well["bottom_px"]
    def axis(y):
        return mx+(bx-mx)*(y-my)/(by-my)
    center=(start+end)/2
    own=round(axis(center))
    neighbors=[x+(x2-x)*(center-y)/(y2-y) for x,y,x2,y2 in well.get("hatch_neighbor_axes_px",())
               if y<=center<=y2 and y2>y]
    if not neighbors:
        return None
    reach=round(np.clip(.032*image.shape[1],68,160))
    # При нескольких соседях выходим за левую ось и её каротажную кривую.
    right=max(0,round(min(own,*neighbors)-7))
    left=max(0,right-reach)
    if right-left<20:
        return None
    xa,xb=round(axis(start)),round(axis(end))
    far=max(right,xa+1,xb+1)
    top=max(0,int(start)-reach//2)
    bottom=min(image.shape[0],int(end)+reach//2+2)
    crop=image[top:bottom,left:far]
    light=crop.max(axis=2)
    color=_colored_annotations(crop,light)
    contrast=cv2.morphologyEx(light,cv2.MORPH_BLACKHAT,np.ones((13,1),np.uint8)).astype(np.float32)/255
    contrast[color]=0
    edges=[]
    for x,y in ((xa,start),(xb,end)):
        xs,yy=_follow_line(contrast,x-left,y-top,0)
        edges.append(np.interp(np.arange(right-left),xs[::-1],yy[::-1]))
    upper,lower=edges
    ys=np.arange(bottom-top)[:,None]
    pad=min(3.,.14*(end-start))
    mask=(ys>upper+pad)&(ys<lower-pad)
    # Знаки у краёв допустимы только в пределах локального интервала.
    mask &= (ys>start-top-min(.55*(end-start),.18*reach)) & (ys<end-top+min(.55*(end-start),.18*reach))
    mask &= ~color[:,:right-left] & (_label_interiors(crop)[:,:right-left]==0)
    contrast=cv2.morphologyEx(light[:,:right-left],cv2.MORPH_BLACKHAT,np.ones((13,13),np.uint8))
    contrast[~mask]=0
    active=np.uint8(contrast>10)
    if not active.any():
        return np.full((1,1,3),255,np.uint8),[left,round(start),left+1,round(start)+1]
    x,y,w,h=cv2.boundingRect(active)
    x0,y0=max(0,x-3),max(0,y-3)
    x1,y1=min(right-left,x+w+3),min(bottom-top,y+h+3)
    patch=cv2.cvtColor(255-contrast[y0:y1,x0:x1],cv2.COLOR_GRAY2BGR)
    return patch,[left+x0,top+y0,left+x1,top+y1]


def bottom_ornaments(image, well, start, end, *, wide=False):
    """Два независимых участка внутри последнего интервала, выше физической засечки."""
    mx, my = well["mouth_px"]
    bx, by = well["bottom_px"]
    reach = round(np.clip(image.shape[1]*.065, 100, 330) if wide else np.clip(image.shape[1]*.034, 60, 170))
    # Около наклонного контакта дальний фланг может уже относиться к соседнему
    # слою. У самой засечки исключаем её толщину и подпись глубины под ней.
    padding = 1 if wide else min(3, max(1, round((end-start)*.08)))
    top = max(0, round(start+padding), round(end-.78*reach))
    bottom = min(image.shape[0], round(end-padding))
    if bottom-top < 5 or by <= my:
        return
    axis = mx+(bx-mx)*(np.arange(top,bottom)-my)/(by-my)
    for side in ("left","right"):
        if side == "left":
            left, right = max(0,round(axis.min()-reach)), min(image.shape[1],round(axis.max()-5))
        else:
            left, right = max(0,round(axis.min()+16)), min(image.shape[1],round(axis.max()+reach))
        if right-left < 12:
            continue
        crop = image[top:bottom,left:right]
        light = crop.max(axis=2)
        ink = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((13,13),np.uint8))
        ink[_colored_annotations(crop,light) | (_label_interiors(crop)>0)] = 0
        dx = np.arange(left,right)[None,:]-axis[:,None]
        ink[(dx>=-5) if side=="left" else (dx<=16)] = 0
        # Наклонный верхний контакт прослеживаем только там, где он виден
        # внутри окна. Засечка заканчивает ствол и не продолжается на флангах.
        if top <= start+padding and end-start < reach:
            margin = min(reach//2, max(12,round(end-start)))
            t = max(0,int(start)-margin)
            x = int(np.clip(round(mx+(bx-mx)*(start-my)/(by-my)),0,image.shape[1]-1))
            a,b = min(left,x), max(right,x+1)
            band = image[t:bottom,a:b]
            light = band.max(axis=2)
            contrast = cv2.morphologyEx(light,cv2.MORPH_BLACKHAT,np.ones((13,1),np.uint8)).astype(np.float32)/255
            contrast[_colored_annotations(band,light)] = 0
            xs,ys = _follow_line(contrast,x-a,start-t,0 if side=="left" else b-a-1)
            if side=="left":
                xs,ys=xs[::-1],ys[::-1]
            upper = np.interp(np.arange(left-a,right-a), xs,ys)+t
            ink[np.arange(top,bottom)[:,None] <= upper+padding] = 0
        yield side, cv2.cvtColor(255-ink,cv2.COLOR_GRAY2BGR), [left,top,right,bottom]
